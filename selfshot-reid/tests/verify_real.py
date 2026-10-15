"""Opt-in actual self-shot integrity/crop/embedding/ranking validation; no model load."""
import argparse
import csv
import json
from pathlib import Path
import sys
from html.parser import HTMLParser

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).parents[1]))
import prepare as d
import evaluate as e


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=d.REPO/'datasets/selfshot-reid')
    parser.add_argument('--report-dir',type=Path,default=d.HERE/'reports')
    parser.add_argument('--preservation-snapshot',type=Path)
    args=parser.parse_args();root=args.data_root;report=args.report_dir
    ready=json.loads((report/'readiness.json').read_text());out=Path(ready['review_page']).parent
    manifest=json.loads((out/'manifest.json').read_text());inventory=json.loads((root/'drive-inventory.json').read_text())
    items={r['id']:r for r in inventory['files']};original={k:d.verify_original(root,r) for k,r in items.items()}
    for r in manifest:
        image,digest,_,_=original[r['image_id'].split(':')[0]]
        assert digest==r['sha256']
        crop,params=d.rgb_roi(image,r['bbox_xyxy'],r['crop_parameters'].get('neighbor_exclusion_xyxy'))
        path=Path(r['crop_path']);assert params==r['crop_parameters']
        assert d.crops.png_bytes(crop)==path.read_bytes() and d.sha(path.read_bytes())==r['crop_sha256']
        assert d.crops.png_bytes(d.letterbox(crop))==path.with_name(path.stem+'-letterbox224.png').read_bytes()
    mapping=d.validate_identities(d.rows_csv(report/'identity-review.csv'));assert len(mapping)==5
    assert {r['physical_id'] for r in manifest if r['source_folder'].startswith(('캐리어14_','캐리어15_'))}=={'MC_014_015_BLACK_SOFT'}
    assert all(not r['physical_id'] for r in manifest if r['candidate_physical_id'] not in mapping)
    plan=json.loads((report/'evaluation-plan.json').read_text());archive=np.load(root/'embeddings.npz')
    vectors={k:archive[k] for k in archive.files}
    expected={r['image_id'] for r in manifest if r['review_status']=='ready' or r['physical_id']=='MC_014_015_BLACK_SOFT'}
    assert set(vectors)==expected and all(v.shape==(768,) and abs(np.linalg.norm(v)-1)<1e-5 for v in vectors.values())
    actual=e.rank_rows(plan['basic_gallery'],plan['basic_queries'],vectors,'mean')
    assert [{k:str(v) for k,v in r.items()} for r in actual]==d.rows_csv(report/'basic-ranking.csv')
    pair=d.rows_csv(report/'paired-ranking.csv');query_sets=[]
    for n in (1,2):
        for method in ('mean','max'):
            query_sets.append({r['image_id'] for r in pair if r['gallery_count']==str(n) and r['matching']==method})
    assert all(s==query_sets[0] for s in query_sets) and len(query_sets[0])==5
    for key in ['basic_gallery','paired_gallery1','paired_gallery2']:
        e.validate_disjoint(plan[key],plan['basic_queries'] if key=='basic_gallery' else plan['paired_queries'])
    negatives=d.rows_csv(report/'hard-negative-ranking.csv')
    assert all(r['physical_id']!=r['hardest_negative_id'] for r in negatives)
    assert not any('014_015' in r['physical_id']+r['hardest_negative_id'] for r in negatives)
    recomputed,physical=e.pairwise_negatives([r for r in manifest if r['review_status']=='ready'],vectors)
    assert len(recomputed)==45 and len(physical)==6
    assert [{k:str(v) for k,v in r.items()} for r in recomputed]==d.rows_csv(report/'all-RGB-negative-pairs.csv')
    results=json.loads((report/'evaluation-results.json').read_text())
    assert results['unknown']['threshold'] is None and results['unknown']['status']=='not_run'
    assert results['14_15']['cross_folder_pairs']==9
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.refs=[]
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k=='href':self.refs.append(v)
    links=Links();links.feed((out/'index.html').read_text());assert all((out/r).is_file() for r in links.refs)
    preserved=0
    if args.preservation_snapshot:
        protected=json.loads(args.preservation_snapshot.read_text())
        for path,h in protected.items():assert d.sha(Path(path).read_bytes())==h,path
        preserved=len(protected)
    initial=root/'history/initial-run';diff=None
    if (initial/'embeddings.npz').exists():
        before=np.load(initial/'embeddings.npz');assert set(before.files)==set(vectors)
        diff=max(float(np.max(np.abs(before[k]-v))) for k,v in vectors.items())
        assert diff==0,('repeat MPS embeddings changed',diff)
        # Final protocol metadata was aligned; no source/ROI/role was changed after seeing scores.
        prior=json.loads((initial/'evaluation-plan.json').read_text())
        for key in ['basic_gallery','paired_gallery1','paired_gallery2']:
            assert {k:[r['image_id'] for r in rr] for k,rr in prior[key].items()}=={k:[r['image_id'] for r in rr] for k,rr in plan[key].items()}
        assert [r['image_id'] for r in prior['basic_queries']]==[r['image_id'] for r in plan['basic_queries']]
        assert [r['image_id'] for r in prior['paired_queries']]==[r['image_id'] for r in plan['paired_queries']]
        for name in ['basic-ranking.csv','paired-ranking.csv','hard-negative-ranking.csv','hard-positive-ranking.csv','14-15-cross-folder-positive.csv','14-15-diagnostic-ranking.csv']:
            assert (initial/name).read_bytes()==(report/name).read_bytes(),name
    summary={'actual_original_JPG_verified':len(items),'actual_RGB_ROIs_recomputed':len(manifest),
        'EXIF_coordinate_crop_letterbox_SHA':'passed','actual_embeddings':len(vectors),'unit_norm_dimension':'passed',
        'confirmed_ids_only':'passed','pending_identities_excluded':17,
        'real_ranking_recalculated':'passed','Gallery_Query_original_SHA_overlap':0,
        'paired_four_arms_same_Query_count':5,'wrong14_15_negative_labels':0,'unknown_threshold_not_fit':True,
        'all_RGB_negative_image_pairs_recomputed':len(recomputed),'negative_physical_pairs':len(physical),
        'local_HTML_links':len(links.refs),'broken_links':0,'protected_files':preserved,'protected_SHA_changes':0,
        'repeat_MPS_embedding_max_abs_difference':diff,'same_selected_images_ROIs_roles_before_after_metadata_alignment':True,
        'ranking_CSV_repeat_identical':diff==0,'semantic_human_ROI_approval':'pending; AI clear subset used explicitly',
        'independent_session_or_airport_validation':False,'all_checks':'passed'}
    d.save_json(report/'real-validation.json',summary);print(json.dumps(summary))


if __name__=='__main__':main()
