"""Verify real artifacts and byte-repeat analysis without downloading or training."""
from __future__ import annotations
import argparse
from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import numpy as np
from PIL import Image
import study as s


def run(args):
    r=args.result_dir;f=s.read(r/'plan.json');views=s.d.rows_csv(r/'input-views.csv')
    sig=s.read(args.data_root/'features-input.json');features=dict(np.load(args.data_root/'features.npz'))
    if sig['plan_sha256']!=s.digest(r/'plan.json'):raise ValueError('changed frozen plan')
    if sig['views']!=[[v['key'],v['sha256']] for v in views]:raise ValueError('changed input signature')
    if len(views)!=322 or len(features)!=322:raise ValueError('missing planned views')
    for v in views:
        p=Path(v['path'])
        if s.digest(p)!=v['sha256']:raise ValueError('changed input pixels')
        with Image.open(p) as im:
            im.load()
            if im.size!=(224,224):raise ValueError('wrong tensor geometry')
        x=features[v['key']]
        if x.shape!=(768,) or not np.isfinite(x).all() or abs(np.linalg.norm(x)-1)>1e-5:raise ValueError('invalid frozen embedding')
    s.assert_watch_split(f['watch_cal_gallery'],f['watch_cal_queries'],f['watch_transfer_gallery'],f['watch_transfer_queries'])
    for design in ('g1','g2same','g2diverse'):s.e.validate_disjoint(f[design],f['paired_queries'])
    if len({x['image_id'] for x in f['paired_queries']})!=5:raise ValueError('paired Query count')
    rank=s.d.rows_csv(r/'closed-set-ranking.csv')
    for arm in {v['arm'] for v in rank}:
        expected={x['image_id'] for x in f['paired_queries']}
        for design in ('g1','g2same','g2diverse','matched4'):
            methods=('mean',) if design=='matched4' else ('mean','max')
            for method in methods:
                rr=[v for v in rank if (v['arm'],v['design'],v['matching'])==(arm,design,method)]
                if {v['image_id'] for v in rr}!=expected or len(rr)!=5:raise ValueError('paired population changed')
    original={x['drive_file_id']:x for x in s.d.rows_csv(s.CODE/'selfshot-reid/reports/source-inventory.csv')}
    for key,row in original.items():
        p=args.asset_root/'datasets/selfshot-reid/originals'/(key+'.jpg')
        if s.digest(p)!=row['sha256']:raise ValueError('original source changed')
    if s.digest(s.CODE/'dinov2-carrier-baseline/main.py')!=f['baseline_code_sha256']:raise ValueError('baseline changed')
    if s.digest(s.CODE/'selfshot-reid/reports/identity-review.csv')!=f['source_identity_review_sha256']:raise ValueError('identity table changed')
    weight=args.asset_root/'datasets/selfshot-reid/model-cache/hub/models--facebook--dinov2-base/snapshots'/f['config']['revision']/'model.safetensors'
    if s.digest(weight)!=f['config']['weights_sha256']:raise ValueError('model weights changed')
    metadata_root=args.asset_root/'datasets/co3dv2-pilot'
    metadata=s.read(metadata_root/'metadata-audit.json')
    zip_path=metadata_root/'cache/suitcase_000.zip'
    if s.digest(zip_path)!=metadata['metadata_zip_sha256'] or metadata['metadata_zip_sha256']!=metadata['phase1_expected_zip_sha256']:raise ValueError('CO3D metadata archive mismatch')
    s.save(r/'CO3D-metadata-verification.json',{'release':metadata['release'],'archive_sha256':s.digest(zip_path),
        'bytes':zip_path.stat().st_size,'sequences':metadata['sequences'],'frames':metadata['frames'],
        'cached_central_directories':len(list((metadata_root/'cache').glob('*.directory.json'))),
        'new_server_downloads':0,'scope':'existing restored metadata reverified, not new HTTP access test'})
    for a in f['archival']:
        if s.digest(Path(a['path']))!=a['sha256']:raise ValueError('archival source changed')
    if len({a['sha256'] for a in f['archival']})!=35:raise ValueError('archival source duplicates')
    scores=s.d.rows_csv(r/'watch-query-scores.csv');reported=s.d.rows_csv(r/'open-set-transfer.csv')
    for w in reported:
        rr=[x for x in scores if x['arm']==w['arm'] and x['Gallery_count']==w['Gallery_count']]
        cal=[x for x in rr if x['split']=='calibration'];transfer=[x for x in rr if x['split']=='transfer']
        chosen,_,_=s.fit_threshold([x['known']=='True' for x in cal],[float(x['score']) for x in cal])
        if chosen['threshold']!=float(w['chosen_threshold']):raise ValueError('threshold did not come from calibration')
        m=s.binary_metrics([x['known']=='True' for x in transfer],[float(x['score']) for x in transfer],chosen['threshold'])
        for k in m:
            if abs(float(w[k])-m[k])>1e-12:raise ValueError('transfer metrics inconsistent')
    if len(s.d.rows_csv(r/'legacy-label-changes.csv'))!=8:raise ValueError('historical relabel mismatch')
    counts={'closed-set-metrics.csv':88,'open-set-transfer.csv':22,'real-hard-negatives.csv':495,
        'positive-pairs.csv':396,'gallery-sensitivity.csv':66,'CO3D-background-sensitivity.csv':9,
        'archival-cross-recording.csv':10,'paired-changes.csv':99,'watch-query-scores.csv':264}
    for name,n in counts.items():
        if len(s.d.rows_csv(r/name))!=n:raise ValueError('wrong row count '+name)
    generated=['closed-set-metrics.csv','closed-set-ranking.csv','gallery-sensitivity.csv','open-set-transfer.csv',
        'calibration-curves.csv','real-hard-negatives.csv','positive-pairs.csv','CO3D-background-sensitivity.csv','archival-cross-recording.csv','training-gate.json']
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)
        for name in ('plan.json','asset-audit.json','input-views.csv'):shutil.copyfile(r/name,dest/name)
        with contextlib.redirect_stdout(io.StringIO()):s.analyze(SimpleNamespace(result_dir=dest,data_root=args.data_root))
        for name in generated:
            if (r/name).read_bytes()!=(dest/name).read_bytes():raise ValueError('non-reproducible artifact '+name)
    names=['DATASET_AUDIT.md','EVALUATION_PROTOCOL.md','BASELINE_RESULTS.md','HARD_NEGATIVE_ANALYSIS.md',
        'ERROR_ANALYSIS.md','FINETUNING_ASSESSMENT.md','FINAL_DECISION.md']
    if any(not (s.HERE/n).is_file() for n in names):raise ValueError('missing requested report')
    gate=s.read(r/'training-gate.json');execution=s.read(r/'execution.json')
    if gate['fine_tuning_gate_passed'] or execution['optimizer_steps']!=0:raise ValueError('unexpected training')
    verification={'status':'passed','real_source_SHA_verified':len(original),'derived_inputs_verified':len(views),
        'archival_sources_verified':35,'feature_vectors_verified':len(features),'source_physical_embargo':'passed',
        'same_Query_paired_comparisons':'passed','calibration_only_threshold_recalculation':len(reported),
        'byte_identical_recomputed_artifacts':generated,'historical_corrected_labels':8,
        'baseline_and_identity_review_unchanged':True,'weights_unchanged':True,'training_steps':0,
        'row_counts':counts,'requested_reports':names,'human_ROI_acceptance':'not performed','airport_validation':'not performed'}
    s.save(r/'verification.json',verification);print(json.dumps(verification))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--result-dir',type=Path,default=s.HERE/'results');p.add_argument('--data-root',type=Path,default=s.CODE/'datasets/finetuning-study');p.add_argument('--asset-root',type=Path,default=s.CODE);run(p.parse_args())
