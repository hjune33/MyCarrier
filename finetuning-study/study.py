"""Bounded, preregistered development diagnostics for DINOv2; no training."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import io
import itertools
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
from PIL import Image,ImageDraw,ImageEnhance,ImageOps

HERE=Path(__file__).resolve().parent
CODE=HERE.parent
sys.path.insert(0,str(CODE/'selfshot-reid'))
import prepare as d
import evaluate as e


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):d.save_json(path,value)
def table(path,rows):
    if rows:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def canonical_legacy(identity):
    return 'USER_CONFIRMED_TEST4_TEST5' if identity in ('test4','test5') else identity


def binary_metrics(labels,scores,threshold):
    if not labels or len(labels)!=len(scores) or not all(np.isfinite(scores)):raise ValueError('invalid knownness scores')
    tp=fp=fn=tn=0
    for truth,score in zip(labels,scores):
        accept=score>=threshold
        if truth and accept:tp+=1
        elif truth:fn+=1
        elif accept:fp+=1
        else:tn+=1
    precision=tp/(tp+fp) if tp+fp else 0.
    recall=tp/(tp+fn) if tp+fn else 0.
    return {'TP':tp,'FP':fp,'FN':fn,'TN':tn,'precision':precision,'recall':recall,
        'F1':2*precision*recall/(precision+recall) if precision+recall else 0.,
        'FMR':fp/(fp+tn) if fp+tn else None,'FNMR':fn/(fn+tp) if fn+tp else None,
        'unknown_rejection_rate':tn/(tn+fp) if tn+fp else None}


def fit_threshold(labels,scores):
    if not any(labels) or all(labels):raise ValueError('calibration needs known AND unknown')
    candidates=sorted({-1.,1.,*map(float,scores),*(float(np.nextafter(s,np.inf)) for s in scores)})
    curves=[{'threshold':t,**binary_metrics(labels,scores,t)} for t in candidates]
    chosen=max(curves,key=lambda r:(r['F1'],r['threshold']))
    tied=[r['threshold'] for r in curves if r['F1']==chosen['F1']]
    return chosen,curves,{'equally_optimal_candidate_count':len(tied),'minimum':min(tied),'maximum':max(tied)}


def assert_watch_split(cal_g,cal_q,transfer_g,transfer_q):
    ca=cal_g+cal_q;te=transfer_g+transfer_q
    if {r['physical_id'] for r in ca}&{r['physical_id'] for r in te}:raise ValueError('physical ID calibration-transfer leakage')
    if {r['sha256'] for r in ca}&{r['sha256'] for r in te}:raise ValueError('source calibration-transfer leakage')
    for gg,qq in ((cal_g,cal_q),(transfer_g,transfer_q)):
        if {r['sha256'] for r in gg}&{r['sha256'] for r in qq}:raise ValueError('source Gallery-Query leakage')


def historical_audit(asset_root,result):
    folder=asset_root/'dinov2-carrier-baseline/outputs/video_baseline'
    rows=d.rows_csv(folder/'similarity_results.csv');ranking=d.rows_csv(folder/'ranking_results.csv')
    old=[r['is_same']=='True' for r in rows]
    corrected=[canonical_legacy(r['true_bag_id'])==canonical_legacy(r['reference_bag_id']) for r in rows]
    scores=[float(r['similarity']) for r in rows]
    changed=[{**r,'corrected_is_same':new,'evidence':'user14/15 + exact SHA upload mapping to historical reference/test4/test5'}
             for r,before,new in zip(rows,old,corrected) if before!=new]
    table(result/'legacy-label-changes.csv',changed)
    result_={'source_csv_sha256':digest(folder/'similarity_results.csv'),'old_rows':len(rows),
        'unchanged_numeric_scores':True,'changed_pair_labels':len(changed),'positive_old':sum(old),
        'positive_relabelled':sum(corrected),'negative_relabelled':len(rows)-sum(corrected),
        'old_reference_0_79':binary_metrics(old,scores,.79),
        'relabelled_reference_0_79':binary_metrics(corrected,scores,.79),
        'nominal_Top1':sum(r['correct']=='True' for r in ranking)/len(ranking),
        'physical_projection_Top1':sum(canonical_legacy(r['true_bag_id'])==canonical_legacy(r['top1_predicted_bag_id']) for r in ranking)/len(ranking),
        'limitations':'Original scores retained (two nominal gallery prototypes of the same physical ID). No threshold refit or new historic embedding. Remaining eight video identity groups unconfirmed. NOT open-set performance.'}
    save(result/'legacy-audit.json',result_);return result_


def asset_audit(asset_root,result,cfg):
    inv=read(asset_root/'datasets/selfshot-reid/drive-inventory.json')['files']
    original_checks={r['drive_file_id']:r for r in d.rows_csv(CODE/'selfshot-reid/reports/source-inventory.csv')}
    verified=[]
    for r in inv:
        path=asset_root/'datasets/selfshot-reid/originals'/(r['id']+'.jpg')
        if digest(path)!=original_checks[r['id']]['sha256'] or path.stat().st_size!=int(r['size']):raise ValueError('selfshot original changed')
        with Image.open(path) as im:im.load();size=im.size
        verified.append({'file_id':r['id'],'sha256':digest(path),'bytes':path.stat().st_size,'size_wh':size})
    table(result/'source-verification.csv',[{**r,'size_wh':json.dumps(r['size_wh'])} for r in verified])
    # The original uploader's plan proves which historical files became Drive photos.
    upload=HERE/'evidence/upload-plan.json'
    links=[];byname={r['title']:r for r in inv}
    if upload.exists():
        for r in read(upload)['rows']:
            f=byname.get(r.get('newName'))
            if f:
                actual=original_checks[f['id']]['sha256']
                if actual!=r['sha256']:raise ValueError('upload bridge SHA mismatch')
                links.append({'legacy_relative':r['relative'],'Drive_file_id':f['id'],'Drive_folder':f['source_folder'],
                    'sha256':actual,'exact_upload_SHA_match':True})
    if sum('/test4/' in r['legacy_relative'] or '/test5/' in r['legacy_relative'] for r in links)!=6:raise ValueError('cannot prove old4/5 identity bridge')
    table(result/'legacy-drive-bridge.csv',links)
    cloud=Path('/Users/junu/Library/Mobile Documents/com~apple~CloudDocs/Mycarrier/dinov2-carrier-baseline')
    cloud_stats={}
    for name in ('videos','video_baseline_data/reference','video_baseline_data/crops'):
        files=[p for p in (cloud/name).rglob('*') if p.is_file()]
        cloud_stats[name]={'files':len(files),'declared_bytes':sum(p.stat().st_size for p in files),
            'dataless_placeholders':sum(bool(getattr(p.stat(),'st_flags',0)&0x40000000) for p in files),
            'decode_in_this_study':'not used; exact recovered gallery photos and historical CSV available'}
    rows=d.rows_csv(CODE/'selfshot-reid/reports/identity-review.csv')
    audit={'selfshot_sources_verified':len(verified),'selfshot_object_rows':84,
        'confirmed_physical_IDs':sum(r['status']=='confirmed' for r in rows),'pending_candidates':sum(r['status']=='pending' for r in rows),
        'source_sessions_verified_independent':0,'archived_different_recording_positive_IDs':1,
        'archived_relation_evidence':'evidence/archival-cross-recording-report.md; does not resolve 17 pending folder relations',
        'upload_bridge_rows':len(links),'legacy_identity_merge_proven':True,
        'legacy_nominal_recording_labels':10,'legacy_confirmed_distinct_physical_count':None,
        'legacy_nominal_groups_after_proven_merge':9,'cloud_assets':cloud_stats,
        'CO3D_approved_inspection_sequences':14,'CO3D_approved_inspection_RGB_mask_pairs':182,
        'CO3D_focus_additional_pairs':6,'CO3D_human_confirmed_physical_IDs':0,
        'CO3D_same_ROI_mask_diagnostic_pairs':9,
        'synthetic_zip':cfg['synthetic_zip'],'synthetic_zip_exists':Path(cfg['synthetic_zip']).is_file(),
        'synthetic_requested_candidates':4,'synthetic_loaded_candidates':0,
        'synthetic_scope':'No replacement generation. Missing bytes/mapping cannot establish real identities or measured synthetic similarity.',
        'marketplace_usable_images':0,'marketplace_reason':'existing rights audit blocks collection; no new marketplace fetching',
        'network':'git fetch succeeded; inference uses local cached weights; no new dataset/model download',
        'disk_free_bytes':shutil.disk_usage(HERE).free,'minimum_free_bytes':cfg['minimum_free_bytes'],
        'raw_data_modified':False}
    if audit['disk_free_bytes']<cfg['minimum_free_bytes']:raise ValueError('disk reserve insufficient')
    save(result/'asset-audit.json',audit);return audit


def plan(args):
    result=args.result_dir;result.mkdir(parents=True,exist_ok=True);cfg=read(HERE/'config.json')
    if cfg['service_success_criterion'] is not None:raise ValueError('unapproved service target')
    asset_audit(args.asset_root,result,cfg)
    historical_audit(args.asset_root,result)
    readiness=read(args.asset_root/'selfshot-reid/reports/readiness.json')
    allrows=read(Path(readiness['review_page']).parent/'manifest.json')
    rows=[r for r in allrows if r['review_status']=='ready' or r['physical_id']=='MC_014_015_BLACK_SOFT']
    primary=[r for r in rows if r['review_status']=='ready'];diag=[r for r in rows if r not in primary]
    if len(primary)!=12 or len(diag)!=6:raise ValueError('frozen development cohort changed')
    observations=read(CODE/'selfshot-reid/reports/roi-observations.json')
    indexes={(o['file_id'],o['size_variant']):o['source_index'] for o in observations}
    by={(indexes[(r['image_id'].split(':')[0],r['size_variant'])],r['size_variant']):r for r in rows}
    g_basic,q_basic=e.protocol(primary,1)
    g2same={k:rr for k,rr in e.protocol(primary,2)[0].items()}
    qpaired=e.protocol(primary,2)[1]
    small='MC_005_NAVY_SMALL';large='MC_005_NAVY_LARGE'
    g1={small:[by[(22,'small')]],large:[by[(19,'large')]]}
    g2diverse={small:[by[(22,'small')],by[(20,'small')]],large:[by[(19,'large')],by[(20,'large')]]}
    for g in (g1,g2same,g2diverse):e.validate_disjoint(g,qpaired)
    # A watch-one-bag task, source AND physical-ID embargo across calibration/transfer.
    cal_g=[by[(54,'single')],by[(55,'single')]]
    cal_q=[by[(n,'single')] for n in (56,57,58,59)]+[by[(15,'small')]]
    test_g=[by[(22,'small')],by[(20,'small')]]
    test_q=[by[(n,'small')] for n in (16,18,19,21)]+[by[(n,'large')] for n in (17,18,19)]
    assert_watch_split(cal_g,cal_q,test_g,test_q)
    # Existing CO3D mask proposals remain pending: sensitivity, never physical-ID accuracy.
    matched=read(CODE/'co3dv2-reid/reports/first-carrier/matched-draft-inputs.json')['matched_B_proposal']['rgb_subset']
    crop_audit={r['frame_number']:r for r in read(CODE/'co3dv2-reid/reports/first-carrier/crop-audit.json')}
    co=[]
    for r in matched:
        n=int(r['image_id'].split(':')[1]);a=crop_audit[n]
        base=args.asset_root/'datasets/co3dv2-first-carrier'/r['crop_directory']
        co.append({'id':r['image_id'],'role':r['role'],'rgb_path':str(base/r['rgb_crop']),
            'mask_path':str(base/r['mask_crop']),'rgb_sha256':a['rgb_sha256'],'mask_sha256':a['mask_derived']['sha256'],
            'identity_status':'pending','human_mask_status':'pending'})
    # Archived recording comparison: nominal groups only, never promote pending identities.
    bridge=d.rows_csv(result/'legacy-drive-bridge.csv')
    archive=[]
    for b in bridge:
        if not b['legacy_relative'].startswith('video_baseline_data/reference/'):continue
        test=b['legacy_relative'].split('/')[2]
        archive.append({'image_id':b['legacy_relative'],'nominal_id':canonical_legacy(test),'role':'Gallery',
            'path':str(args.asset_root/'datasets/selfshot-reid/originals'/(b['Drive_file_id']+'.jpg')),'sha256':b['sha256']})
    for b in read(HERE/'evidence/archival-query.json'):
        archive.append({'image_id':b['filename'],'nominal_id':'test6','role':'Query',
            'path':str(args.data_root/'archival'/b['filename']),'sha256':b['sha256']})
    if len(archive)!=35:raise ValueError('archival cohort incomplete')
    if {r['sha256'] for r in archive if r['role']=='Gallery'} & {r['sha256'] for r in archive if r['role']=='Query'}:raise ValueError('archival source leakage')
    freeze={'config':cfg,'protocol_sha256':digest(HERE/'EVALUATION_PROTOCOL.md'),
        'source_identity_review_sha256':digest(CODE/'selfshot-reid/reports/identity-review.csv'),
        'baseline_code_sha256':digest(CODE/'dinov2-carrier-baseline/main.py'),
        'rows':rows,'primary_ids':[r['image_id'] for r in primary],
        'basic_gallery':g_basic,'basic_queries':q_basic,'paired_queries':qpaired,
        'g1':g1,'g2same':g2same,'g2diverse':g2diverse,
        'watch_cal_gallery':cal_g,'watch_cal_queries':cal_q,'watch_transfer_gallery':test_g,'watch_transfer_queries':test_q,
        'CO3D':co,'archival':archive,'maximum_planned_view_count':len(rows)*13+len(co)*2+len(archive)*2,
        'analysis_role':'development only; no untouched final Test','model_selection_from_transfer_forbidden':True}
    path=result/'plan.json'
    if path.exists() and read(path)!=freeze:raise ValueError('frozen plan changed; use new result/data version')
    if freeze['maximum_planned_view_count']>cfg['maximum_forward_images']:raise ValueError('view budget exceeded')
    save(path,freeze)
    print(json.dumps({'plan':'frozen','selfshot_images':len(rows),'CO3D_pairs':len(co),'maximum_views':freeze['maximum_planned_view_count']}))
    return freeze


def restore_archival(args):
    """Copy only these five verified files; no hydration/download is implied."""
    out=args.data_root/'archival';out.mkdir(parents=True,exist_ok=True);copied=reused=0
    for row in read(HERE/'evidence/archival-query.json'):
        dest=out/row['filename']
        if dest.exists() and digest(dest)==row['sha256']:reused+=1;continue
        source=Path(row['source_path'])
        if not source.is_file() or digest(source)!=row['sha256']:raise ValueError('restore source unavailable or changed: '+row['filename'])
        payload=source.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=row['sha256']:raise ValueError('source changed during copy')
        with Image.open(io.BytesIO(payload)) as im:im.load()
        dest.write_bytes(payload);copied+=1
    print(json.dumps({'verified_files':copied+reused,'copied':copied,'reused':reused,'external_downloads':0}))


def original_crop(row,roi):
    if digest(Path(row['source_path']))!=row['sha256']:raise ValueError('original source changed')
    if roi=='padded':
        if digest(Path(row['crop_path']))!=row['crop_sha256']:raise ValueError('old Crop changed')
        with Image.open(row['crop_path']) as im:return im.convert('RGB')
    with Image.open(row['source_path']) as raw:
        im=ImageOps.exif_transpose(raw).convert('RGB')
        d.crops.bbox(dict(zip(('x0','y0','x1','y1'),row['bbox_xyxy'])),im.size)
        return im.crop(row['bbox_xyxy'])


def center224(im):
    w,h=im.size;s=256/min(w,h)
    resized=im.resize((round(w*s),round(h*s)),Image.Resampling.BICUBIC)
    x=(resized.width-224)//2;y=(resized.height-224)//2
    return resized.crop((x,y,x+224,y+224))


def target_retention(row,roi,im):
    w,h=im.size
    box=[0,0,w,h] if roi=='tight' else [row['bbox_xyxy'][0]-row['crop_parameters']['padded_xyxy'][0],
        row['bbox_xyxy'][1]-row['crop_parameters']['padded_xyxy'][1],
        row['bbox_xyxy'][2]-row['crop_parameters']['padded_xyxy'][0],
        row['bbox_xyxy'][3]-row['crop_parameters']['padded_xyxy'][1]]
    rw,rh=round(w*256/min(w,h)),round(h*256/min(w,h));sx,sy=rw/w,rh/h
    a,b,c_,f=box;a*=sx;c_*=sx;b*=sy;f*=sy;x=(rw-224)//2;y=(rh-224)//2
    retained=max(0,min(c_,x+224)-max(a,x))*max(0,min(f,y+224)-max(b,y))
    return retained/((c_-a)*(f-b))


def build_views(plan_,data):
    views=[];data.mkdir(parents=True,exist_ok=True)
    def add(name,image,source_id,kind,retention=None):
        key=hashlib.sha256(name.encode()).hexdigest()[:24];path=data/'inputs'/f'{key}.png'
        info=d.crops.save_png(path,image)
        views.append({'key':key,'name':name,'image_id':source_id,'kind':kind,'path':str(path),
                      'sha256':info['sha256'],'target_rect_retained':retention})
    for row in plan_['rows']:
        for roi in ('padded','tight'):
            im=original_crop(row,roi);name=row['image_id']+'|'+roi
            add(name+'|center',center224(im),row['image_id'],'center',target_retention(row,roi,im))
            for degree in (0,90,180,270):
                add(name+f'|r{degree}',d.letterbox(im.rotate(degree,expand=True)),row['image_id'],'letterbox',1.)
        im=original_crop(row,'padded');name=row['image_id']+'|stress'
        tiny=ImageOps.contain(im,(56,56),Image.Resampling.BICUBIC)
        add(name+'|low_resolution56',d.letterbox(tiny),row['image_id'],'controlled_low_resolution',1.)
        add(name+'|brightness065',d.letterbox(ImageEnhance.Brightness(im).enhance(.65)),row['image_id'],'controlled_brightness',1.)
        covered=im.copy();draw=ImageDraw.Draw(covered);draw.rectangle((0,int(.45*im.height),im.width,int(.55*im.height)),fill=(128,128,128))
        add(name+'|occlusion10',d.letterbox(covered),row['image_id'],'controlled_occlusion',1.)
    for row in plan_['CO3D']:
        for mode in ('rgb','mask'):
            p=Path(row[mode+'_path'])
            if digest(p)!=row[mode+'_sha256']:raise ValueError('CO3D derived source changed')
            with Image.open(p) as im:image=d.letterbox(im.convert('RGB'))
            add(row['id']+'|CO3D|'+mode,image,row['id'],'provisional_CO3D_'+mode,1.)
    for row in plan_['archival']:
        if digest(Path(row['path']))!=row['sha256']:raise ValueError('archival source changed')
        with Image.open(row['path']) as raw:im=raw.convert('RGB')
        for mode,image in (('center',center224(im)),('letterbox',d.letterbox(im))):
            add(row['image_id']+'|archival|'+mode,image,row['image_id'],'archival_'+mode)
    if len({v['key'] for v in views})!=len(views):raise ValueError('view ID collision')
    return views


def extract(args):
    result=args.result_dir;frozen=read(result/'plan.json');cfg=frozen['config']
    if digest(HERE/'EVALUATION_PROTOCOL.md')!=frozen['protocol_sha256'] or read(HERE/'config.json')!=cfg:raise ValueError('protocol changed')
    if digest(CODE/'dinov2-carrier-baseline/main.py')!=frozen['baseline_code_sha256']:raise ValueError('baseline changed')
    views=build_views(frozen,args.data_root)
    table(result/'input-views.csv',views)
    cache=args.data_root/'features.npz';cache_meta=args.data_root/'features-input.json'
    signature={'plan_sha256':digest(result/'plan.json'),'views':[(v['key'],v['sha256']) for v in views]}
    signature=json.loads(json.dumps(signature))
    if cache_meta.exists() and read(cache_meta)!=signature:raise ValueError('feature cache signature changed')
    save(cache_meta,signature)
    vectors=dict(np.load(cache)) if cache.exists() else {}
    missing=[v for v in views if v['key'] not in vectors]
    weights=list((args.asset_root/'datasets/selfshot-reid/model-cache').glob('hub/models--facebook--dinov2-base/snapshots/'+cfg['revision']+'/model.safetensors'))
    if len(weights)!=1 or digest(weights[0])!=cfg['weights_sha256']:raise ValueError('immutable model weights missing/changed')
    os.environ['MPLCONFIGDIR']=str(args.data_root/'mpl-cache');os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from transformers import AutoModel
    spec=importlib.util.spec_from_file_location('study_baseline',CODE/'dinov2-carrier-baseline/main.py')
    baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
    mean=np.array([.485,.456,.406],dtype=np.float32);std=np.array([.229,.224,.225],dtype=np.float32)
    class Processor:
        def __call__(self,images,return_tensors):
            if return_tensors!='pt' or any(im.size!=(224,224) for im in images):raise ValueError('frozen224 input required')
            return {'pixel_values':torch.stack([torch.from_numpy((np.asarray(im,dtype=np.float32)/255-mean)/std).permute(2,0,1) for im in images])}
    # Exact tensor equivalence to the inherited unchanged center-crop processor.
    processor_checks=0
    for row in frozen['rows']:
        for roi in ('padded','tight'):
            im=original_crop(row,roi)
            if not torch.equal(Processor()(images=[center224(im)],return_tensors='pt')['pixel_values'],baseline.Dinov2ImageProcessor()(images=[im],return_tensors='pt')['pixel_values']):raise ValueError('original processor mismatch')
            processor_checks+=1
    torch.manual_seed(cfg['seed']);torch.use_deterministic_algorithms(True)
    device=baseline.choose_device();start=time.monotonic();forward_flags=[]
    if missing:
        model=AutoModel.from_pretrained(str(weights[0].parent),local_files_only=True,attn_implementation='eager').to(device).eval()
        model.requires_grad_(False)
        if model.training or any(p.requires_grad for p in model.parameters()):raise ValueError('model not frozen')
        def hook(module,inputs):
            forward_flags.append((torch.is_grad_enabled(),torch.is_inference_mode_enabled()))
            if forward_flags[-1]!=(False,True):raise ValueError('forward not in frozen inference mode')
        model.register_forward_pre_hook(hook)
        for start_i in range(0,len(missing),cfg['batch_size']):
            if time.monotonic()-start>cfg['maximum_forward_seconds']:raise RuntimeError('time cap reached; checkpoint retained')
            batch=missing[start_i:start_i+cfg['batch_size']]
            out=baseline.embed_paths([Path(v['path']) for v in batch],Processor(),model,device,cfg['batch_size'])
            if len(out)!=len(batch):raise ValueError('required image skipped')
            vectors.update({v['key']:out[Path(v['path'])].numpy() for v in batch});np.savez(cache,**vectors)
            if start_i%40==0:print(json.dumps({'embedded':len(vectors),'total':len(views)}),flush=True)
    if set(vectors)!={v['key'] for v in views} or any(v.shape!=(768,) for v in vectors.values()):raise ValueError('incomplete features')
    if digest(weights[0])!=cfg['weights_sha256']:raise ValueError('weights changed')
    old=dict(np.load(args.asset_root/'datasets/selfshot-reid/embeddings.npz'))
    named={v['name']:vectors[v['key']] for v in views}
    difference=max(float(np.max(np.abs(named[r['image_id']+'|padded|r0']-old[r['image_id']]))) for r in frozen['rows'])
    execution_name='execution.json' if missing else 'execution-cache-reuse.json'
    save(result/execution_name,{'model':cfg['model'],'revision':cfg['revision'],'weights_sha256':digest(weights[0]),
        'baseline_processor_tensor_exact_match':True,'baseline_processor_tensor_checks':processor_checks,
        'device':str(device),'MPS_available':torch.backends.mps.is_available(),
        'model_views':len(views),'newly_embedded_this_run':len(missing),'reused_features':len(views)-len(missing),
        'frozen_inference_hook_verified':all(v==(False,True) for v in forward_flags),'optimizer_steps':0,
        'torch':torch.__version__,'python':platform.python_version(),'numpy':np.__version__,
        'transformers':__import__('transformers').__version__,'Pillow':__import__('PIL').__version__,
        'elapsed_seconds':time.monotonic()-start,'previous_selfshot_letterbox_max_abs_difference':difference,
        'new_raw_downloads':0,'fine_tuning':False})
    print(json.dumps({'complete_views':len(vectors),'device':str(device),'prior_letterbox_max_difference':difference}))


def arm_embeddings(frozen,views,vectors):
    named={v['name']:vectors[v['key']] for v in views};arms={}
    for roi in ('padded','tight'):
        for processor in ('center224','letterbox224','long_axis_CW','C4_mean'):
            embeddings={}
            for row in frozen['rows']:
                prefix=row['image_id']+'|'+roi
                if processor=='center224':v=named[prefix+'|center']
                elif processor=='letterbox224':v=named[prefix+'|r0']
                elif processor=='C4_mean':v=e.unit(np.stack([named[prefix+f'|r{r}'] for r in (0,90,180,270)]).mean(axis=0))
                else:
                    image=original_crop(row,roi);r=270 if image.width>image.height else 0;v=named[prefix+f'|r{r}']
                embeddings[row['image_id']]=e.unit(v)
            arms[roi+'__'+processor]=embeddings
    for condition in frozen['config']['stress_conditions']:
        arms['stress__'+condition]={r['image_id']:e.unit(named[r['image_id']+'|stress|'+condition]) for r in frozen['rows']}
    return arms,named


def analyze(args):
    frozen=read(args.result_dir/'plan.json');views=d.rows_csv(args.result_dir/'input-views.csv')
    vectors=dict(np.load(args.data_root/'features.npz'));arms,named=arm_embeddings(frozen,views,vectors)
    primary=[r for r in frozen['rows'] if r['image_id'] in frozen['primary_ids']]
    outputs=[];ranking=[];negative=[];positive=[];watch=[];curves=[];gallery_sweep=[]
    for arm,emb in arms.items():
        cases=[('basic4',frozen['basic_gallery'],frozen['basic_queries'],'mean'),
               ('matched4',frozen['basic_gallery'],frozen['paired_queries'],'mean')]
        for design in ('g1','g2same','g2diverse'):
            for method in ('mean','max'):cases.append((design,frozen[design],frozen['paired_queries'],method))
        for label,g,q,method in cases:
            rr=e.rank_rows(g,q,emb,method);m=e.metrics(rr,len(g))
            outputs.append({'arm':arm,'design':label,'method':method,'Gallery_IDs':len(g),'Query':len(rr),
                'Query_IDs':len({r['physical_id'] for r in q}),'top1':m['top1'],'top3':m['top3'],
                'mean_margin':float(np.mean([r['positive_minus_negative_margin'] for r in rr])),
                'per_ID_accuracy':json.dumps(m['per_identity'],sort_keys=True),
                'per_view_accuracy':json.dumps(m['per_view'],sort_keys=True)})
            ranking.extend([{'arm':arm,'design':label,**r} for r in rr])
        for s,l in itertools.product([frozen['g1']['MC_005_NAVY_SMALL'][0],frozen['g2same']['MC_005_NAVY_SMALL'][1],frozen['g2diverse']['MC_005_NAVY_SMALL'][1]],
                                     frozen['g2same']['MC_005_NAVY_LARGE']):
            gg={'MC_005_NAVY_SMALL':[s],'MC_005_NAVY_LARGE':[l]}
            rr=e.rank_rows(gg,frozen['paired_queries'],emb,'mean')
            gallery_sweep.append({'arm':arm,'small_Gallery':s['image_id'],'large_Gallery':l['image_id'],
                'fixed_Query_count':len(rr),'correct':sum(r['correct'] for r in rr),'accuracy':sum(r['correct'] for r in rr)/len(rr),
                'scope':'development gallery sensitivity, all6 configurations; no best-selection final Test'})
        for n in (1,2):
            cg=frozen['watch_cal_gallery'][:n];t_g=frozen['watch_transfer_gallery'][:n]
            caltruth=cg[0]['physical_id'];truth=t_g[0]['physical_id']
            def score(qq,gg):return [float(e.unit(emb[q['image_id']])@e.unit(np.stack([emb[r['image_id']] for r in gg]).mean(axis=0))) for q in qq]
            cs=score(frozen['watch_cal_queries'],cg);cl=[r['physical_id']==caltruth for r in frozen['watch_cal_queries']]
            selected,cc,plateau=fit_threshold(cl,cs)
            ts=score(frozen['watch_transfer_queries'],t_g);tl=[r['physical_id']==truth for r in frozen['watch_transfer_queries']]
            tm=binary_metrics(tl,ts,selected['threshold'])
            watch.append({'arm':arm,'Gallery_count':n,'chosen_threshold':selected['threshold'],'calibration_F1':selected['F1'],
                'calibration_known_queries':sum(cl),'calibration_unknown_queries':len(cl)-sum(cl),
                **tm,'known_Query':sum(tl),'unknown_Query':len(tl)-sum(tl),
                'known_physical_IDs':1,'unknown_physical_IDs':1,'calibration_tie_range':json.dumps(plateau),
                'scope':'exploratory cross-ID transfer; NOT untouched final Test or operational validation'})
            curves.extend([{'arm':arm,'Gallery_count':n,**r} for r in cc])
            if n==1:theta=selected['threshold']
        pairs,_=e.pairwise_negatives(primary,emb)
        negative.extend([{'arm':arm,**r,'calibration_reference_exceeded':r['cosine']>=theta,
            'reference_threshold':theta,'threshold_scope':'calibration watch-G1 reference, not operational pairwise ground truth'} for r in pairs])
        for a,b in itertools.combinations(frozen['rows'],2):
            if a['physical_id']!=b['physical_id']:continue
            positive.append({'arm':arm,'a':a['image_id'],'b':b['image_id'],'physical_id':a['physical_id'],
                'cosine':float(e.unit(emb[a['image_id']])@e.unit(emb[b['image_id']])),
                'partial_diagnostic':a['physical_id']=='MC_014_015_BLACK_SOFT'})
    table(args.result_dir/'closed-set-metrics.csv',outputs);table(args.result_dir/'closed-set-ranking.csv',ranking)
    table(args.result_dir/'gallery-sensitivity.csv',gallery_sweep);table(args.result_dir/'open-set-transfer.csv',watch)
    table(args.result_dir/'calibration-curves.csv',curves);table(args.result_dir/'real-hard-negatives.csv',negative)
    table(args.result_dir/'positive-pairs.csv',positive)
    co=[];gal=[r for r in frozen['CO3D'] if r['role']=='Gallery']
    geometry=read(CODE/'co3dv2-reid/reports/first-carrier/geometry-analysis.json')['frames']
    angles={r['frame_number']:r['min_gallery_angle_deg'] for r in geometry}
    for row in frozen['CO3D']:
        rgb=e.unit(named[row['id']+'|CO3D|rgb']);mask=e.unit(named[row['id']+'|CO3D|mask'])
        p={mode:e.unit(np.stack([named[g['id']+'|CO3D|'+mode] for g in gal]).mean(axis=0)) for mode in ('rgb','mask')}
        co.append({'frame':row['id'],'role':row['role'],'pose_proxy_degrees':angles[int(row['id'].split(':')[1])],
            'same_frame_RGB_mask_cosine':float(rgb@mask),'RGB_gallery_cosine':float(rgb@p['rgb']),
            'mask_gallery_cosine':float(mask@p['mask']),'scope':'pending physical/mask identity; positive-only sensitivity, NO retrieval accuracy'})
    table(args.result_dir/'CO3D-background-sensitivity.csv',co)
    archival=[]
    for processor in ('center','letterbox'):
        gg={}
        for r in frozen['archival']:
            if r['role']=='Gallery':gg.setdefault(r['nominal_id'],[]).append(named[r['image_id']+'|archival|'+processor])
        proto={k:e.unit(np.stack(v).mean(axis=0)) for k,v in gg.items()}
        for q in frozen['archival']:
            if q['role']!='Query':continue
            v=e.unit(named[q['image_id']+'|archival|'+processor]);scores={k:float(v@p) for k,p in proto.items()}
            order=sorted(scores,key=lambda k:(-scores[k],k));wrong=max(s for k,s in scores.items() if k!='test6')
            archival.append({'processor':processor,'query':q['image_id'],'positive_cosine':scores['test6'],
                'highest_other_nominal_cosine':wrong,'nominal_margin':scores['test6']-wrong,
                'nominal_rank':order.index('test6')+1,'nominal_top1':order[0],
                'historical_0_79_exceeded':scores['test6']>=.79,
                'scope':'archived same-object relation; other nominal group distinctness pending; 1 Query recording'})
    table(args.result_dir/'archival-cross-recording.csv',archival)
    audit=read(args.result_dir/'asset-audit.json')
    used={r['physical_id'] for r in frozen['rows']}
    watch_used={r['physical_id'] for key in ('watch_cal_gallery','watch_cal_queries','watch_transfer_gallery','watch_transfer_queries') for r in frozen[key]}
    unallocated=[r for r in primary if r['physical_id'] not in watch_used]
    calsha={r['sha256'] for key in ('watch_cal_gallery','watch_cal_queries') for r in frozen[key]}
    train_candidates=[r for r in unallocated if r['sha256'] not in calsha]
    gate={'confirmed_selfshot_IDs':audit['confirmed_physical_IDs'],'development_used_IDs':len(used),'untouched_final_Test_IDs':0,
        'independent_train_IDs_with_multiview':sum(n>=2 for n in Counter(r['physical_id'] for r in train_candidates).values()),
        'unallocated_gray_large_images':len(unallocated),
        'gray_large_source_overlap_with_calibration':any(r['sha256'] in calsha for r in unallocated),
        'CO3D_human_confirmed_IDs':audit['CO3D_human_confirmed_physical_IDs'],
        'service_targets_approved':False,'fine_tuning_gate_passed':False,'training_steps':0,
        'decision':'C: insufficient independent evidence; frozen failure modes diagnosed, fine-tuning necessity not established',
        'unavailable_synthetic_experiment':'missing original/4synthetic bytes and authoritative mapping'}
    save(args.result_dir/'training-gate.json',gate)
    print(json.dumps({'arms':len(arms),'closed_set_comparisons':len(outputs),'watch_transfer_comparisons':len(watch),
                      'real_negative_scores':len(negative),'CO3D_pairs':len(co),'training_gate':False}))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['restore-archival','plan','extract','analyze'])
    parser.add_argument('--asset-root',type=Path,default=CODE)
    parser.add_argument('--result-dir',type=Path,default=HERE/'results')
    parser.add_argument('--data-root',type=Path,default=CODE/'datasets/finetuning-study')
    args=parser.parse_args();args.asset_root=args.asset_root.resolve();args.data_root=args.data_root.resolve()
    try:{'restore-archival':restore_archival,'plan':plan,'extract':extract,'analyze':analyze}[args.command](args)
    except (ValueError,OSError,RuntimeError,KeyError) as exc:print('ERROR:',str(exc),file=sys.stderr);return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
