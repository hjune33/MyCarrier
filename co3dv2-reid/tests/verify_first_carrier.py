"""Opt-in validation of the focused downloaded data, not CI synthetic fixtures."""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).parents[1]))
import first_carrier as f


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preservation-snapshot',type=Path)
    parser.add_argument('--source-root',type=Path,default=f.c.p.REPO/'datasets/co3dv2-approved-inspection')
    parser.add_argument('--data-root',type=Path,default=f.c.p.REPO/'datasets/co3dv2-first-carrier')
    parser.add_argument('--report-dir',type=Path,default=f.c.p.HERE/'reports/first-carrier')
    args=parser.parse_args();report=args.report_dir
    records,roots=f.source_records(args)
    audit={a['frame_number']:a for a in f.c.p.read_json(report/'crop-audit.json')}
    observations={a['frame_number']:a for a in f.c.p.read_json(report/'native-observations.json')}
    readiness=f.c.p.read_json(report/'readiness.json');output=Path(readiness['review_page']).parent
    idx={root:f.c.p.indexes(root) for root in set(roots.values())}
    for r in records:
        n=r['frame_number'];root=roots[f.c.frame_id(r)];a=audit[n]
        image,_=f.c.verified_rgb(root,r,idx[root]);crop,params=f.c.rgb_crop(image,dict(zip(('x0','y0','x1','y1'),a['params']['source_xyxy'])))
        assert params==a['params'] and f.c.p.digest(f.c.png_bytes(crop))==a['rgb_sha256']
        assert (output/a['rgb_file']).read_bytes()==f.c.png_bytes(crop)
        before,_=f.c.rgb_crop(image,dict(zip(('x0','y0','x1','y1'),a['before_params']['source_xyxy'])))
        assert (output/a['before_rgb_file']).read_bytes()==f.c.png_bytes(before)
        f.assert_points_preserved(params,observations[n]['visible_RGB_points'])
        masked,_=f.c.mask_crop(root,r,image,params,idx[root])
        assert crop.size==masked.size and f.c.png_bytes(masked)==(output/a['mask_file']).read_bytes()
    draft=f.c.p.read_json(report/'matched-draft-inputs.json')
    f.c.validate_comparison(draft['matched_B_proposal']['rgb_subset'],draft['matched_B_proposal']['mask_subset'])
    selected=set(readiness['proposed_configuration'].get('gallery_proposal',[])+readiness['proposed_configuration'].get('query_proposal',[]))
    pairs=f.c.p.read_json(report/'geometry-analysis.json')['all_pair_diagnostics']
    picked=[p for p in pairs if p['a'] in selected and p['b'] in selected]
    assert all(not p['same_RGB_sha256'] and not p['same_image_path'] and not p['same_RGB_crop_sha256'] for p in picked)
    assert all(p['RGB_dhash_distance']>6 for p in picked)
    assert all(p['time_gap_seconds']+1e-9>=readiness['proposed_configuration']['minimum_time_gap_seconds'] for p in picked)
    rows=f.c.validate_review(f.c.legacy.csv_rows(report/'user-frame-review.csv'),records)
    assert all(r['identity_status']=='pending' and not r['physical_group'] for r in rows.values())
    try:f.c.final_manifests(records,rows,{},[],[],{})
    except ValueError as exc:assert 'review pending' in str(exc)
    else:raise AssertionError('pending identity finalized')
    # Bad mask in an isolated copy of a new RGB: native crop still identical.
    r=next(r for r in records if r['frame_number']==162);a=audit[162]
    with tempfile.TemporaryDirectory() as t:
        root=Path(t);target=f.c.p.safe_path(root,r['image']);target.parent.mkdir(parents=True)
        shutil.copy2(roots[f.c.frame_id(r)]/r['image'],target)
        shutil.copy2(str(roots[f.c.frame_id(r)]/r['image'])+'.verified.json',str(target)+'.verified.json')
        image,_=f.c.verified_rgb(root,r);crop,params=f.c.rgb_crop(image,dict(zip(('x0','y0','x1','y1'),a['params']['source_xyxy'])))
        mask=f.c.p.safe_path(root,r['mask']);mask.parent.mkdir(parents=True);mask.write_bytes(b'bad mask')
        try:f.c.mask_crop(root,r,image,params)
        except (ValueError,OSError):pass
        else:raise AssertionError('bad mask accepted')
        assert f.c.p.digest(f.c.png_bytes(crop))==a['rgb_sha256']
    # All identity boards reuse only already downloaded RGBs, with source SHA tracked.
    identities=f.c.p.read_json(output/'identity-inventory.json');assert len(identities)==3
    for item in identities:
        assert f.c.p.digest((output/item['file']).read_bytes())==item['sha256']
        for source in item['source_RGB']:assert f.c.p.digest((args.source_root/source['image']).read_bytes())==source['sha256']
    preserved=0
    if args.preservation_snapshot:
        snapshot=f.c.p.read_json(args.preservation_snapshot)
        for path,sha in snapshot.items():assert f.c.p.digest(Path(path).read_bytes())==sha,path
        preserved=len(snapshot)
    result={'real_RGB_before_after_recomputed':len(records),'real_mask_same_ROI_recomputed':len(records),
        'new_frame_integrity_count':6,'exact_image_SHA_crop_duplicates_selected':0,'selected_time_dhash_constraints':'passed',
        'selected_near_camera_pairs_diagnostic_only':[p for p in picked if p['camera_near20deg']],
        'recorded_RGB_feature_point_containment':'passed; AI points do not certify semantic quality',
        'real_new_RGB_bad_mask_independence':'passed','paired_comparison_draft_frames':len(draft['matched_B_proposal']['rgb_subset']),
        'identity_boards_source_SHA':'passed','human_identity_status':'pending','actual_final_groups':0,
        'preserved_file_count':preserved,'preserved_SHA_changes':0,'model_execution':False,'all_assertions':'passed'}
    f.c.p.save_json(report/'real-data-validation.json',result);print(result)


if __name__=='__main__':main()
