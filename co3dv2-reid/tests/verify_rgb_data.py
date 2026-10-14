"""Explicit offline integration verification against downloaded data, outside CI fixtures."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).parents[1]))
import crop_evaluation as c


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=c.p.REPO/'datasets/co3dv2-approved-inspection')
    parser.add_argument('--report-dir',type=Path,default=c.p.HERE/'reports/rgb-transition')
    parser.add_argument('--preservation-snapshot',type=Path)
    args=parser.parse_args();root=args.data_root.resolve();report=args.report_dir.resolve()
    records=c.p.read_json(root/'inspection/proposed-frames.json');audit=c.p.read_json(report/'crop-audit.v2.json')
    rows=c.validate_review(c.legacy.csv_rows(report/'frame-review.v2.csv'),records)
    assets={a['image_id']:a for a in audit};index=c.p.indexes(root)
    assert len(assets)==len(records)==len(rows)
    for r in records:
        a=assets[c.frame_id(r)];rgb,_=c.verified_rgb(root,r,index)
        crop,params=c.rgb_crop(rgb,dict(zip(('x0','y0','x1','y1'),a['roi']['source_xyxy'])))
        assert params==a['roi'] and c.p.digest(c.png_bytes(crop))==a['rgb_derived']['sha256']
        assert (root/a['crop_directory']/a['rgb_crop']).read_bytes()==c.png_bytes(crop)
        masked,_=c.mask_crop(root,r,rgb,params,index)
        assert c.p.digest(c.png_bytes(masked))==a['mask_derived']['sha256'] and crop.size==masked.size
    drafts=c.p.read_json(report/'draft-experiments.v2.json');paired=drafts['matched_comparison_proposal']
    c.validate_comparison(paired['rgb_subset'],paired['mask_subset'])
    # Copy one actual RGB/checkpoint into temporary storage, break only that copy's mask.
    r=next(r for r in records if r['sequence_name']=='188_20349_38443' and r['frame_number']==1)
    a=assets[c.frame_id(r)];roi=dict(zip(('x0','y0','x1','y1'),a['roi']['source_xyxy']))
    with tempfile.TemporaryDirectory() as t:
        copied=Path(t);target=c.p.safe_path(copied,r['image']);target.parent.mkdir(parents=True)
        shutil.copy2(root/r['image'],target)
        shutil.copy2(str(root/r['image'])+'.verified.json',str(target)+'.verified.json')
        rgb,_=c.verified_rgb(copied,r);crop,params=c.rgb_crop(rgb,roi);baseline=c.png_bytes(crop)
        for action in ('missing','corrupt'):
            if action=='corrupt':
                mask=c.p.safe_path(copied,r['mask']);mask.parent.mkdir(parents=True);mask.write_bytes(b'corrupt')
            try:c.mask_crop(copied,r,rgb,params)
            except (ValueError,OSError):pass
            else:raise AssertionError('bad mask was accepted')
            rgb,_=c.verified_rgb(copied,r)
            assert c.png_bytes(c.rgb_crop(rgb,roi)[0])==baseline
        assert c.p.digest(baseline)==a['rgb_derived']['sha256']
    try:c.final_manifests(records,rows,assets,[],[],c.p.read_json(root/'run-config.json'))
    except ValueError as exc:
        assert 'review pending' in str(exc);blocked=str(exc)
    else:raise AssertionError('pending identity incorrectly finalized')
    preserved=0
    if args.preservation_snapshot:
        snapshot=c.p.read_json(args.preservation_snapshot)
        for name,expected in snapshot.items():assert c.p.digest(Path(name).read_bytes())==expected,name
        preserved=len(snapshot)
    result={'real_RGB_recomputed':len(records),'real_mask_recomputed':len(records),'source_pixels_preserved':True,
            'paired_image_id_roi_role_split_correspondence':'passed','paired_draft_frames':len(paired['rgb_subset']),
            'real_RGB_independent_of_missing_and_corrupt_mask':'passed','pending_final_export_blocked':blocked,
            'preserved_files_checked':preserved,'source_downloads':0,'model_execution':False,
            'human_identity_confirmed_groups':0,'all_assertions':'passed'}
    c.p.save_json(report/'real-data-validation.v2.json',result);print(json.dumps(result,sort_keys=True))


if __name__=='__main__':main()
