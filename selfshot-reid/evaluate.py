"""Frozen DINOv2 on explicitly confirmed IDs only. Never trains or fits on Test."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import importlib.util
import itertools
import html
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

import prepare as d


def unit(x):
    x=np.asarray(x,dtype=np.float64);norm=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or (norm<=1e-12).any():raise ValueError('invalid embedding')
    return x/norm


def gallery_key(row):
    v=row['view_label'];view=0 if v=='정면' else (1 if '정면' in v else (2 if '측면' in v else (3 if '후면' in v else 4)))
    source={'registration_photo':0,'photo_original':1,'video_crop':2}[row['source_type']]
    return source,view,row['object_count']-1,row['source_filename'],row['image_id']


def protocol(rows,n_gallery):
    groups=defaultdict(list)
    for r in rows:
        if not r['physical_id']:raise ValueError('pending identity cannot enter protocol')
        groups[r['physical_id']].append(r)
    gallery={};reserved=[]
    for k,rr in sorted(groups.items()):
        seen=set();chosen=[]
        for r in sorted(rr,key=gallery_key):
            if r['sha256'] not in seen:chosen.append(r);seen.add(r['sha256'])
            if len(chosen)==n_gallery:break
        if len(chosen)==n_gallery:gallery[k]=chosen;reserved+=chosen
    gsha={r['sha256'] for r in reserved}
    queries=sorted([r for r in rows if r['physical_id'] in gallery and r['sha256'] not in gsha],key=lambda r:r['image_id'])
    validate_disjoint(gallery,queries)
    return gallery,queries


def validate_disjoint(gallery,queries):
    if len({r['image_id'] for r in queries})!=len(queries):raise ValueError('duplicate Query')
    gg=[r for rr in gallery.values() for r in rr]
    if len({r['image_id'] for r in gg})!=len(gg):raise ValueError('duplicate Gallery')
    if {r['image_id'] for r in gg}&{r['image_id'] for r in queries}:raise ValueError('Gallery Query image leakage')
    if {r['sha256'] for r in gg}&{r['sha256'] for r in queries}:raise ValueError('Gallery Query source SHA leakage, including multi-object photographs')
    for k,rr in gallery.items():
        if any(r['physical_id']!=k for r in rr):raise ValueError('Gallery identity mismatch')


def scores_for(query,gallery,embeddings,matching):
    q=unit(embeddings[query['image_id']]);scores={}
    for k,rr in sorted(gallery.items()):
        v=unit(np.stack([embeddings[r['image_id']] for r in rr]))
        if matching=='mean':value=float(q@unit(v.mean(axis=0)))
        elif matching=='max':value=float(np.max(v@q))
        else:raise ValueError('unknown matching method')
        scores[k]=value
    return scores


def rank_rows(gallery,queries,embeddings,matching):
    validate_disjoint(gallery,queries);result=[]
    for q in queries:
        s=scores_for(q,gallery,embeddings,matching);ordered=sorted(s,key=lambda k:(-s[k],k));truth=q['physical_id']
        wrong=[k for k in ordered if k!=truth]
        if truth not in s or not wrong:raise ValueError('need true Gallery and different confirmed identity')
        imp=wrong[0]
        result.append({'image_id':q['image_id'],'physical_id':truth,'prediction':ordered[0],
            'top1_similarity':s[ordered[0]],'true_similarity':s[truth],
            'hardest_negative_id':imp,'hardest_negative_similarity':s[imp],
            'positive_minus_negative_margin':s[truth]-s[imp],'true_rank':ordered.index(truth)+1,
            'correct':ordered[0]==truth,'view_label':q['view_label'],'source_type':q['source_type'],
            'matching':matching,'gallery_ids':';'.join(ordered),'scores_json':json.dumps(s,sort_keys=True),
            'source_session':'unverified, correlated photos are not independent trials'})
    return result


def metrics(rows,n_ids):
    if not rows:return {'status':'insufficient_queries','queries':0,'gallery_physical_ids':n_ids}
    byid=defaultdict(list);byview=defaultdict(list);confusion=Counter()
    for r in rows:
        byid[r['physical_id']].append(r['correct']);byview[r['view_label']].append(r['correct'])
        confusion[(r['physical_id'],r['prediction'])]+=1
    return {'status':'same-session exploratory, confirmed subset; not airport/independent-session performance',
        'queries':len(rows),'gallery_physical_ids':n_ids,'query_physical_ids':len(byid),
        'top1':sum(r['correct'] for r in rows)/len(rows),
        'top3':sum(r['true_rank']<=3 for r in rows)/len(rows),
        'recall_at_k':{str(k):{'effective_k':min(k,n_ids),'value':sum(r['true_rank']<=min(k,n_ids) for r in rows)/len(rows)} for k in (1,3,5)},
        'per_identity':{k:{'n':len(v),'accuracy':sum(v)/len(v)} for k,v in byid.items()},
        'per_view':{k:{'n':len(v),'accuracy':sum(v)/len(v)} for k,v in byview.items()},
        'confusion':[{'truth':a,'predicted':b,'n':n} for (a,b),n in sorted(confusion.items())],
        'independent_confidence_interval':'not reported; physical IDs/sessions few and queries correlated'}


def validate_negative(a,b):
    if not a['physical_id'] or not b['physical_id'] or a['physical_id']==b['physical_id']:raise ValueError('Hard Negative must have confirmed DIFFERENT physical IDs')


def pairwise_negatives(rows,embeddings):
    """Full primary-RGB mining, including Gallery-only IDs; separate from retrieval."""
    pairs=[]
    for a,b in itertools.combinations(sorted(rows,key=lambda r:r['image_id']),2):
        if a['physical_id']==b['physical_id']:continue
        validate_negative(a,b)
        same_family=a['model_family']==b['model_family'] and a['model_family']!='unverified'
        condition=('same design/color, different size' if a['color']==b['color'] else 'same design, different color') if same_family else 'design relation unverified'
        pairs.append({'a':a['image_id'],'b':b['image_id'],'physical_a':a['physical_id'],'physical_b':b['physical_id'],
            'cosine':float(unit(embeddings[a['image_id']])@unit(embeddings[b['image_id']])),
            'condition':condition,'same_original_photo':a['sha256']==b['sha256'],
            'scope':'all primary RGB pairs; post-hoc mining, NOT a retrieval accuracy estimate'})
    pairs.sort(key=lambda r:(-r['cosine'],r['a'],r['b']))
    physical={}
    for r in pairs:
        key=tuple(sorted((r['physical_a'],r['physical_b'])))
        if key not in physical:physical[key]={**r,'image_pair_count':0}
        physical[key]['image_pair_count']+=1
    return pairs,list(physical.values())


def mining(rows,gallery,ranking,embeddings,diagnostics):
    by={r['image_id']:r for r in rows+diagnostics};negative=[]
    for r in ranking:
        q=by[r['image_id']];rr=gallery[r['hardest_negative_id']]
        other=max(rr,key=lambda a:float(unit(embeddings[q['image_id']])@unit(embeddings[a['image_id']])))
        validate_negative(q,other)
        same_family=q['model_family']==other['model_family'] and q['model_family']!='unverified'
        condition=('same design, different color' if q['color']!=other['color'] else 'same design/color, different size') if same_family else 'different physical IDs; design relation unverified'
        negative.append({**r,'other_image_id':other['image_id'],'analysis_scope':'nearest impostor among BASIC Gallery IDs; post-hoc mining',
            'design_condition':condition,'same_design_evidence':'user confirmed05 family' if same_family else 'not confirmed'})
    negative.sort(key=lambda r:(-r['hardest_negative_similarity'],r['image_id']))
    positive=[]
    for a,b in itertools.combinations(sorted(by.values(),key=lambda r:r['image_id']),2):
        if a['physical_id']!=b['physical_id'] or not a['physical_id'] or a['sha256']==b['sha256']:continue
        sim=float(unit(embeddings[a['image_id']])@unit(embeddings[b['image_id']]))
        positive.append({'a':a['image_id'],'b':b['image_id'],'physical_id':a['physical_id'],'cosine':sim,
            'cross_folder':a['source_folder']!=b['source_folder'],
            'quality_scope':'partial-object diagnostic only' if a in diagnostics or b in diagnostics else 'primary RGB subset',
            'view_a':a['view_label'],'view_b':b['view_label']})
    positive.sort(key=lambda r:(r['cosine'],r['a'],r['b']))
    return negative,positive


def extract(rows,root,report,revision,device_name):
    # Reuse baseline CLS extraction/device selection; leave the original module untouched.
    os.environ['HF_HOME']=str(root/'model-cache');os.environ['MPLCONFIGDIR']=str(root/'matplotlib-cache')
    import torch
    from transformers import AutoModel
    spec=importlib.util.spec_from_file_location('mycarrier_baseline',d.REPO/'dinov2-carrier-baseline/main.py')
    baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
    class Processor:
        def __call__(self,images,return_tensors):
            if return_tensors!='pt':raise ValueError('only PyTorch input')
            tensors=[];cfg=d.PROTOCOL['primary_preprocessing']
            for im in images:
                pixels=(np.asarray(d.letterbox(im),dtype=np.float32)/255-np.asarray(cfg['normalization_mean'],dtype=np.float32))/np.asarray(cfg['normalization_std'],dtype=np.float32)
                tensors.append(torch.from_numpy(pixels).permute(2,0,1))
            return {'pixel_values':torch.stack(tensors)}
    torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    device=baseline.choose_device() if device_name=='auto' else torch.device(device_name)
    model=AutoModel.from_pretrained(d.PROTOCOL['model'],revision=revision,attn_implementation='eager').to(device).eval()
    model.requires_grad_(False)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    paths=[Path(r['crop_path']) for r in rows]
    # Refuse silent skips: the old helper returns only readable paths.
    vectors=baseline.embed_paths(paths,Processor(),model,device,batch_size=2)
    if set(vectors)!=set(paths):raise ValueError('embedding helper skipped a required image')
    embedded={r['image_id']:vectors[Path(r['crop_path'])].numpy() for r in rows}
    np.savez(root/'embeddings.npz',**{k:v for k,v in embedded.items()})
    weights=sorted((root/'model-cache').rglob('*.safetensors'))
    environment={'model':d.PROTOCOL['model'],'revision':revision,'torch':torch.__version__,
        'transformers':__import__('transformers').__version__,'numpy':np.__version__,
        'pillow':__import__('PIL').__version__,'pandas':__import__('pandas').__version__,
        'matplotlib':__import__('matplotlib').__version__,'python':platform.python_version(),'platform':platform.platform(),
        'device':str(device),'MPS_available':torch.backends.mps.is_available(),
        'parameters':sum(p.numel() for p in model.parameters()),'all_parameters_frozen':True,
        'eval_mode':True,'gradients_enabled_during_extraction':False,'attention':'eager','seed':42,
        'embedding_count':len(rows),'embedding_dimension':len(next(iter(embedded.values()))),
        'weights':[{'filename':p.name,'sha256':d.sha(p.read_bytes())} for p in weights],
        'preprocessing':d.PROTOCOL['primary_preprocessing'],'baseline_code_sha256':d.sha((d.REPO/'dinov2-carrier-baseline/main.py').read_bytes()),
        'optimizer_steps':0,'fine_tuning':False}
    d.save_json(report/'environment.json',environment);return embedded


def boards(dest,name,pairs,by):
    for start in range(0,len(pairs),5):
        subset=pairs[start:start+5];canvas=Image.new('RGB',(1100,510*len(subset)),'white');draw=ImageDraw.Draw(canvas)
        for i,(a,b,caption) in enumerate(subset):
            y=i*510;draw.text((8,y+5),caption,fill='black')
            for j,k in enumerate((a,b)):
                r=by[k]
                with Image.open(r['crop_path']) as im:canvas.paste(ImageOps.contain(im,(510,430)),(j*550+8,y+30))
                draw.text((j*550+8,y+463),r['physical_id'],fill='black')
                draw.text((j*550+8,y+483),k,fill='black')
        canvas.save(dest/f'{name}-{start//5+1}.jpg',quality=94)


def analysis_index(out,report):
    groups=[('all-RGB-hard-negative','기본 RGB12개 전체45개 다른 실물 이미지 쌍의 Top10 · 사후 분석'),
            ('hard-negative','기본 Query7개의 최고 오답·margin'),
            ('hard-positive','같은 실물 낮은 cosine Top10 · 부분 관찰 진단 포함'),
            ('14-15','14·15 동일 실물9쌍 · 부분 관찰 진단만')]
    parts=['<!doctype html><meta charset="utf-8"><title>MyCarrier Frozen DINOv2 오류 분석</title>',
           '<style>body{font:17px system-ui;margin:24px;max-width:1100px}img{max-width:100%}</style>',
           '<h1>확정 실물 부분집합 · Frozen DINOv2</h1>',
           '<p>기본: Gallery4개 ID / Query7장, 같은 세션의 예비 평가. 나머지17개 후보는 제외. Hard subset은 사후 분석이며 전체 성능을 대표하지 않습니다. unknown threshold는 미실행입니다.</p>']
    inventory=[]
    for prefix,label in groups:
        parts.append('<h2>'+html.escape(label)+'</h2>')
        for path in sorted(out.glob(prefix+'-*.jpg')):
            parts.append(f'<p><a href="{path.name}">{path.name}</a></p>')
            inventory.append({'file':path.name,'sha256':d.sha(path.read_bytes())})
    parts.append('<h2>실제 결과 CSV</h2>')
    for name in ['basic-ranking.csv','paired-ranking.csv','all-RGB-negative-pairs.csv','negative-physical-pairs.csv','hard-negative-ranking.csv','hard-positive-ranking.csv','14-15-diagnostic-ranking.csv']:
        link=os.path.relpath(report/name,out);parts.append(f'<p><a href="{html.escape(link)}">{name}</a></p>')
    (out/'index.html').write_text('\n'.join(parts),encoding='utf-8');d.save_json(report/'contact-sheet-inventory.json',inventory)


def run(args):
    root=args.data_root.resolve();report=args.report_dir.resolve()
    readiness=json.loads((report/'readiness.json').read_text());manifest=json.loads((Path(readiness['review_page']).parent/'manifest.json').read_text())
    identities=d.rows_csv(report/'identity-review.csv')
    frozen=json.loads((report/'input-freeze.json').read_text())
    if frozen['identity_review_sha256']!=d.sha((report/'identity-review.csv').read_bytes()) or frozen['rgb_review_sha256']!=d.sha((report/'rgb-review.csv').read_bytes()):raise ValueError('review inputs changed; prepare a new reviewed crop version first')
    ready=d.check_ready(manifest,identities,require_all=not args.confirmed_only)
    mapping=d.validate_identities(identities)
    if any(r['physical_id']!=mapping.get(r['candidate_physical_id']) for r in ready):raise ValueError('manifest identity mapping stale')
    # Diagnostics are never silently added to primary metrics. Only user-confirmed14/15.
    diag=[r for r in manifest if r['physical_id']=='MC_014_015_BLACK_SOFT' and r['review_status']=='pending']
    all_rows=ready+diag
    for r in all_rows:
        if d.sha(Path(r['source_path']).read_bytes())!=r['sha256'] or d.sha(Path(r['crop_path']).read_bytes())!=r['crop_sha256']:raise ValueError('source/crop changed')
    # Freeze all memberships BEFORE loading a model or seeing any cosine.
    gallery,queries=protocol(ready,1);g2,qpaired=protocol(ready,2)
    g1paired={k:[rr[0]] for k,rr in g2.items()};validate_disjoint(g1paired,qpaired)
    diag_plans=[]
    for source,target in [(14,15),(15,14)]:
        refs=sorted([r for r in diag if r['source_folder'].startswith(f'캐리어{source}_')],key=gallery_key)
        qq=sorted([r for r in diag if r['source_folder'].startswith(f'캐리어{target}_')],key=gallery_key)
        if refs and qq:
            gg={**gallery,'MC_014_015_BLACK_SOFT':[refs[0]]};validate_disjoint(gg,qq)
            diag_plans.append({'from_folder':source,'to_folder':target,'gallery':gg,'queries':qq})
    definition={'basic_gallery':gallery,'basic_queries':queries,'paired_gallery1':g1paired,
                'paired_gallery2':g2,'paired_queries':qpaired,'excluded_pending_identities':readiness['identity_pending'],
                'diagnostic_partial14_15':[r['image_id'] for r in diag],
                '14_15_diagnostic_plans':diag_plans,
                'identity_review_sha256':d.sha((report/'identity-review.csv').read_bytes()),
                'crop_manifest_sha256':d.sha((Path(readiness['review_page']).parent/'manifest.json').read_bytes()),
                'model_revision':args.revision,'protocol':d.PROTOCOL}
    planfile=report/'evaluation-plan.json'
    if planfile.exists() and json.loads(planfile.read_text())!=definition:raise ValueError('evaluation inputs changed; use new report version')
    d.save_json(planfile,definition)
    if len(gallery)<2 or not queries:raise ValueError('insufficient confirmed RGB Gallery/Query without source SHA leakage')
    embeddings=extract(all_rows,root,report,args.revision,args.device)
    ranking=rank_rows(gallery,queries,embeddings,'mean');d.csv_out(report/'basic-ranking.csv',list(ranking[0]),ranking)
    results={'basic':metrics(ranking,len(gallery)),'pending_identity_excluded':readiness['identity_pending'],
             'primary_RGB_instances':len(ready),'primary_gallery_only_ids':[k for k in gallery if not any(q['physical_id']==k for q in queries)]}
    paired={};paired_rows=[]
    if len(g2)>=2 and qpaired:
        for n,g in [(1,g1paired),(2,g2)]:
            for matching in ['mean','max']:
                rr=rank_rows(g,qpaired,embeddings,matching);paired[(n,matching)]=rr
                for r in rr:paired_rows.append({**r,'gallery_count':n})
                results[f'paired_G{n}_{matching}']=metrics(rr,len(g))
        results['paired_deltas']={m:{'same_query_ids':True,'queries':len(qpaired),
            'G2_minus_G1_top1':results[f'paired_G2_{m}']['top1']-results[f'paired_G1_{m}']['top1'],
            'became_correct':sum(not a['correct'] and b['correct'] for a,b in zip(paired[(1,m)],paired[(2,m)])),
            'became_wrong':sum(a['correct'] and not b['correct'] for a,b in zip(paired[(1,m)],paired[(2,m)]))} for m in ['mean','max']}
        d.csv_out(report/'paired-ranking.csv',list(paired_rows[0]),paired_rows)
    else:results['paired_status']='insufficient confirmed IDs/photos; no forced comparison'
    neg,pos=mining(ready,gallery,ranking,embeddings,diag)
    all_neg,physical_neg=pairwise_negatives(ready,embeddings)
    if all_neg:d.csv_out(report/'all-RGB-negative-pairs.csv',list(all_neg[0]),all_neg)
    if physical_neg:d.csv_out(report/'negative-physical-pairs.csv',list(physical_neg[0]),physical_neg)
    if neg:d.csv_out(report/'hard-negative-ranking.csv',list(neg[0]),neg)
    if pos:d.csv_out(report/'hard-positive-ranking.csv',list(pos[0]),pos)
    cross=[r for r in pos if r['physical_id']=='MC_014_015_BLACK_SOFT' and r['cross_folder']]
    if cross:d.csv_out(report/'14-15-cross-folder-positive.csv',list(cross[0]),cross)
    results['14_15']={'cross_folder_pairs':len(cross),'minimum_cosine':min((r['cosine'] for r in cross),default=None),
        'maximum_cosine':max((r['cosine'] for r in cross),default=None),
        'quality_scope':'partial-object diagnostics; excluded from primary retrieval and independent-session claims',
        'true_ID_retrieval_rank':'separate partial-object cross-folder diagnostic only'}
    diagnostic_ranking=[]
    for plan in diag_plans:
        rr=rank_rows(plan['gallery'],plan['queries'],embeddings,'mean')
        diagnostic_ranking.extend([{**r,'from_folder':plan['from_folder'],'to_folder':plan['to_folder'],
            'analysis_scope':'partial-object diagnostic, NOT primary metrics or independent-session evaluation'} for r in rr])
    if diagnostic_ranking:
        d.csv_out(report/'14-15-diagnostic-ranking.csv',list(diagnostic_ranking[0]),diagnostic_ranking)
        results['14_15']['diagnostic_queries']=len(diagnostic_ranking)
        results['14_15']['diagnostic_correct']=sum(r['correct'] for r in diagnostic_ranking)
    # Four usable IDs/five confirmed IDs cannot yield meaningful disjoint val/test
    # known/unknown cohorts. Never optimize a threshold on this test/mined subset.
    results['unknown']={'status':'not_run','reason':'no approved identity-disjoint Validation/Test known+unknown split; current confirmed/usable identity counts are insufficient for a useful independent evaluation',
        'confirmed_identities':len(mapping),'usable_Gallery_identities':len(gallery),'threshold':None,
        'FP':None,'FN':None,'precision':None,'recall':None,'F1':None,'unknown_rejection_rate':None,
        'FAR_FPR_definition':'unknown accepted / all unknown queries',
        'FNIR_definition':'known queries rejected OR assigned wrong ID / all known queries',
        'old_threshold_0_79_used':False}
    results['hard_negative_top10_available']=min(10,len(all_neg))
    results['retrieval_nearest_impostor_queries']=len(neg)
    results['all_RGB_negative_image_pairs']=len(all_neg)
    results['all_RGB_negative_physical_pairs']=len(physical_neg)
    results['hard_positive_top10_available']=min(10,len(pos))
    results['model_executed']=True
    results['fine_tuning_performed']=False;results['final_dataset_complete']=False
    d.save_json(report/'evaluation-results.json',results)
    out=root/'error-analysis';out.mkdir(exist_ok=True);by={r['image_id']:r for r in all_rows}
    boards(out,'hard-negative',[(r['image_id'],r['other_image_id'],f"negative cos={r['hardest_negative_similarity']:.6f} margin={r['positive_minus_negative_margin']:.6f}") for r in neg[:10]],by)
    boards(out,'all-RGB-hard-negative',[(r['a'],r['b'],f"all-RGB post-hoc negative cos={r['cosine']:.6f}; same source={r['same_original_photo']}") for r in all_neg[:10]],by)
    boards(out,'hard-positive',[(r['a'],r['b'],f"positive cos={r['cosine']:.6f}; {r['quality_scope']}") for r in pos[:10]],by)
    boards(out,'14-15',[(r['a'],r['b'],f"same USER-confirmed ID, partial-object diagnostic cos={r['cosine']:.6f}") for r in cross[:10]],by)
    analysis_index(out,report)
    print(json.dumps(results,ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=d.REPO/'datasets/selfshot-reid')
    parser.add_argument('--report-dir',type=Path,default=d.HERE/'reports')
    parser.add_argument('--revision',required=True,help='Full immutable model commit SHA')
    parser.add_argument('--confirmed-only',action='store_true')
    parser.add_argument('--device',choices=['auto','cpu','mps'],default='auto')
    args=parser.parse_args()
    if len(args.revision)!=40 or any(c not in '0123456789abcdef' for c in args.revision):parser.error('immutable 40-hex model revision required')
    try:run(args)
    except (ValueError,OSError,KeyError,RuntimeError) as exc:print('ERROR:',str(exc),file=sys.stderr);return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
