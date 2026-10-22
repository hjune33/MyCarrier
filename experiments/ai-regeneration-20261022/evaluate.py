"""Frozen DINOv2 source-correspondence evaluation, not physical-ID accuracy."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
DATA=ROOT/'datasets/ai-regeneration-20261022'
OUT=HERE/'results'
REVISION='f9e44c814b77203eaa57a6bdbbd535f21ede1415'
WEIGHTS=Path('/Users/junu/Documents/ChatGPT/MyCarrier/datasets/selfshot-reid/model-cache/hub/models--facebook--dinov2-base/snapshots')/REVISION/'model.safetensors'
WEIGHTS_SHA='d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('MPLCONFIGDIR',str(DATA/'mpl-cache'))
import numpy as np
from PIL import Image, ImageOps, ImageDraw

def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def baseline():
    spec=importlib.util.spec_from_file_location('fixed_baseline',ROOT/'dinov2-carrier-baseline/main.py')
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def csv_bytes(rows):
    out=io.StringIO(newline=''); w=csv.DictWriter(out,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return out.getvalue().encode()
def prepare():
    assert not (OUT/'execution.json').exists(),'Inference already recorded; use verify.'
    selection=read(HERE/'selection.json')['records']
    receipts=read(HERE/'generation-receipts.json')
    reviews=read(HERE/'visual-review.json')
    assert len(selection)==15 and len(receipts)==45 and len(reviews)==45
    assert {r['id'] for r in receipts}=={f"S{i:02d}-{c}" for i in range(1,16) for c in 'ABC'}
    roi={x['id']:x for x in reviews}; assert len(roi)==45
    records=[]
    for r in selection:
        params=json.loads(r['crop_parameters']); outer=params['padded_xyxy']; box=params['source_xyxy']
        with Image.open(DATA/'references'/(r['selection_id']+'.png')) as im: w,h=im.size
        bounds=[(box[0]-outer[0])/w,(box[1]-outer[1])/h,(box[2]-outer[0])/w,(box[3]-outer[1])/h]
        assert sha(DATA/'references'/(r['selection_id']+'.png'))==r['crop_sha256']
        records.append({'id':r['selection_id'],'role':'gallery','source_id':r['selection_id'],
                        'condition':'original','path':str((DATA/'references'/(r['selection_id']+'.png')).relative_to(ROOT)),
                        'roi_norm':bounds,'group_id':r['group_id'],
                        'physical_identity_confirmed':r['physical_identity_confirmed']})
    for r in receipts:
        assert sha(ROOT/r['path'])==r['sha256']
        records.append({'id':r['id'],'role':'query','source_id':r['source_id'],
                        'condition':r['condition'],'path':r['path'],'roi_norm':roi[r['id']]['roi_norm']})
    processor=baseline().Dinov2ImageProcessor()
    OUT.mkdir(exist_ok=True)
    for r in records:
        with Image.open(ROOT/r['path']) as im: im=ImageOps.exif_transpose(im).convert('RGB')
        a,b,c,d=r['roi_norm']; assert 0<=a<c<=1 and 0<=b<d<=1,r
        box=[round(a*im.width),round(b*im.height),round(c*im.width),round(d*im.height)]
        crop=im.crop(box); side=math.ceil(max(crop.size)/.8)
        padded=Image.new('RGB',(side,side),(128,128,128))
        padded.paste(crop,((side-crop.width)//2,(side-crop.height)//2))
        prepared=DATA/'prepared'/(r['id']+'.png'); padded.save(prepared)
        exact=padded.resize((256,256),Image.Resampling.BICUBIC).crop((16,16,240,240))
        actual=(processor([padded],'pt')['pixel_values'][0]).numpy()
        expected=((np.asarray(exact,np.float32)/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1)
        assert np.array_equal(actual,expected),'224 pixel/tensor mismatch'
        final=DATA/'prepared'/(r['id']+'-224.png'); exact.save(final)
        r.update({'sha256':sha(ROOT/r['path']),'oriented_size':list(im.size),'roi_xyxy':box,
                  'prepared_path':str(prepared.relative_to(ROOT)),'prepared_sha256':sha(prepared),
                  'input224_path':str(final.relative_to(ROOT)),'input224_sha256':sha(final)})
    frozen={'records':records,'model':'facebook/dinov2-base','revision':REVISION,'weights_sha256':WEIGHTS_SHA,
            'processor':'Legacy BICUBIC short-edge256/center224/ImageNet; object ROI then 80% gray128 square',
            'operating_threshold':None,'threshold_fitting':False,'training':False,
            'input224_tensor_checks':60,'selection_fixed_before_generation':True,
            'visual_review_fixed_before_inference':True,
            'files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in
                [Path(__file__),ROOT/'dinov2-carrier-baseline/main.py',HERE/'selection.json',HERE/'generation-plan.json',HERE/'generation-receipts.json',HERE/'visual-review.json']}}
    dump(OUT/'input-freeze.json',frozen)
    print(json.dumps({'prepared':len(records),'gallery':15,'query':45,'tensor_checks':60,'inference':False}),flush=True)
def validate():
    frozen=read(OUT/'input-freeze.json')
    assert len(frozen['records'])==60
    for name,digest in frozen['files_sha256'].items(): assert sha(ROOT/name)==digest,name
    for r in frozen['records']:
        for key,digest_key in [('path','sha256'),('prepared_path','prepared_sha256'),('input224_path','input224_sha256')]:
            assert sha(ROOT/r[key])==r[digest_key],r['id']
    return frozen
def extract():
    import torch
    from transformers import AutoModel
    frozen=validate()
    assert not (OUT/'execution.json').exists(),'Refuse to overwrite recorded inference.'
    assert sha(WEIGHTS)==WEIGHTS_SHA,'Model weights mismatch'
    torch.manual_seed(20261022); np.random.seed(20261022); torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    b=baseline(); device=b.choose_device(); processor=b.Dinov2ImageProcessor()
    model=AutoModel.from_pretrained(str(WEIGHTS.parent),local_files_only=True,attn_implementation='eager').to(device).eval()
    model.requires_grad_(False); flags=[]
    def guard(module,args):
        flags.append([torch.is_grad_enabled(),torch.is_inference_mode_enabled()])
        assert flags[-1]==[False,True]
    model.register_forward_pre_hook(guard)
    records=frozen['records']; start=time.monotonic(); vectors={}
    for i in range(0,len(records),4):
        batch=records[i:i+4]
        values=b.embed_paths([ROOT/r['prepared_path'] for r in batch],processor,model,device,4)
        assert len(values)==len(batch)
        for r in batch: vectors[r['id']]=values[ROOT/r['prepared_path']].numpy()
        print(f"Inferred {min(i+4,len(records))}/{len(records)}",flush=True)
    np.savez(DATA/'embeddings.npz',**vectors)
    execution={'device':str(device),'torch':torch.__version__,'transformers':__import__('transformers').__version__,
               'numpy':np.__version__,'python':platform.python_version(),'platform':platform.platform(),
               'model':frozen['model'],'revision':REVISION,'weights_sha256':WEIGHTS_SHA,
               'unique_inferred_images':60,'gallery_images':15,'query_images':45,'embedding_dimension':768,
               'forward_batches':len(flags),'frozen_inference_flags_valid':all(x==[False,True] for x in flags),
               'eval_mode':not model.training,'all_parameters_frozen':not any(p.requires_grad for p in model.parameters()),
               'optimizer_steps':0,'threshold_fitting':False,'operating_threshold':None,'same_identity_acceptance':None,
               'model_seconds':time.monotonic()-start,'embedding_file_sha256':sha(DATA/'embeddings.npz')}
    dump(OUT/'execution.json',execution)
    print(json.dumps(execution),flush=True)
    analyze(False)
def calculate(frozen,vectors):
    gs=sorted(r['id'] for r in frozen['records'] if r['role']=='gallery')
    qs=sorted((r for r in frozen['records'] if r['role']=='query'),key=lambda r:r['id'])
    assert set(vectors)=={r['id'] for r in frozen['records']}
    normalized={}
    for k,v in vectors.items():
        assert v.shape==(768,) and np.isfinite(v).all() and abs(np.linalg.norm(v)-1)<1e-5
        x=v.astype(np.float64); normalized[k]=x/np.linalg.norm(x)
    ranking=[]; all_scores=[]
    for q in qs:
        scores={g:float(normalized[q['id']]@normalized[g]) for g in gs}
        order=sorted(gs,key=lambda g:(-scores[g],g)); parent=q['source_id']
        best_other=max(v for g,v in scores.items() if g!=parent)
        ranking.append({'query_id':q['id'],'condition':q['condition'],'source_id':parent,
                        'source_cosine':scores[parent],'source_rank':order.index(parent)+1,
                        'source_top1':order[0]==parent,'source_top3':parent in order[:3],
                        'top1_id':order[0],'top1_cosine':scores[order[0]],'top2_id':order[1],
                        'top2_cosine':scores[order[1]],'top1_top2_margin':scores[order[0]]-scores[order[1]],
                        'source_minus_best_other':scores[parent]-best_other,'operating_threshold':'','same_identity_accepted':''})
        all_scores.extend({'query_id':q['id'],'condition':q['condition'],'gallery_id':g,
                           'cosine':scores[g],'is_intended_source':g==parent} for g in gs)
    matrix=np.stack([normalized[q['id']] for q in qs])@np.stack([normalized[g] for g in gs]).T
    loop=np.array([x['cosine'] for x in all_scores]).reshape(45,15)
    error=float(np.max(np.abs(matrix-loop))); assert error<1e-12
    return ranking,all_scores,error
def analyze(verify):
    frozen=validate(); execution=read(OUT/'execution.json')
    assert sha(DATA/'embeddings.npz')==execution['embedding_file_sha256']
    with np.load(DATA/'embeddings.npz') as archive: vectors={k:archive[k] for k in archive.files}
    rows,scores,error=calculate(frozen,vectors)
    for name,items in [('retrieval-results.csv',rows),('all-scores.csv',scores)]:
        raw=csv_bytes(items)
        if verify: assert (OUT/name).read_bytes()==raw,name
        else: (OUT/name).write_bytes(raw)
    summary={}
    for c in ['A','B','C','ALL']:
        rs=[r for r in rows if c=='ALL' or r['condition']==c]
        values=np.array([r['source_cosine'] for r in rs])
        summary[c]={'n':len(rs),'source_top1_count':sum(r['source_top1'] for r in rs),
                    'source_top1_rate':float(np.mean([r['source_top1'] for r in rs])),
                    'source_top3_count':sum(r['source_top3'] for r in rs),
                    'source_cosine_mean':float(values.mean()),'source_cosine_min':float(values.min()),
                    'source_cosine_max':float(values.max()),'source_margin_mean':float(np.mean([r['source_minus_best_other'] for r in rs]))}
    validation={'independent_matrix_score_check_count':675,'max_absolute_error':error,
                'csv_recomputed_identically':verify,'frozen_input_hash_checks':180,
                'all_45_generation_results_included':True,'inference_repeated':False,
                'physical_identity_accuracy_measured':False,'operating_threshold_validated':False}
    if verify:
        assert read(OUT/'summary.json')==summary
        dump(OUT/'verification.json',validation)
    else: dump(OUT/'summary.json',summary); dump(OUT/'validation.json',validation)
    print(json.dumps({'summary':summary,'validation':validation}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['prepare','extract','verify']); args=p.parse_args()
    if args.command=='prepare': prepare()
    elif args.command=='extract': extract()
    else: analyze(True)
