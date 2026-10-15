"""Frozen ABO product-level pilot. Requires a reviewed, frozen local plan."""
import argparse,csv,hashlib,importlib.util,itertools,json,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvout(p,rows):
    with Path(p).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def validate_plan(rows):
    if not rows or len(rows)>40:raise ValueError('pilot limit is 1..40 images')
    if len({r['sha256'] for r in rows})!=len(rows):raise ValueError('duplicate image hash in pilot')
    for r in rows:
        if r['role'] not in ('Gallery','Query'):raise ValueError('invalid image role')
        if sha(r['path'])!=r['sha256']:raise ValueError('changed source')
        if r['physical_id_verified'] is not False:raise ValueError('product IDs cannot prove physical IDs')
    groups={r['item_id'] for r in rows}
    if any(sum(r['item_id']==p and r['role']=='Gallery' for r in rows)!=1 or sum(r['item_id']==p and r['role']=='Query' for r in rows)<1 for p in groups):raise ValueError('one gallery plus query required per product')
    return groups
def main(args):
    repo=args.repo;out=args.out;out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(repo/'selfshot-reid'));import prepare as d
    sys.path.insert(0,str(repo/'finetuning-study'));import presentation_build as metrics
    cfg=json.loads((repo/'finetuning-study/config.json').read_text());plan=json.loads(args.plan.read_text());rows=plan['rows']
    if args.source_root:
        rows=[dict(r,path=str(args.source_root/'images'/r['path'].split('/images/')[-1])) for r in rows]
    groups=validate_plan(rows)
    if not plan.get('review_complete_before_inference') or plan['role']!='product-level exploration':raise ValueError('reviewed product-only plan required')
    (out/'plan.json').write_bytes(args.plan.read_bytes())
    asset=Path('/Users/junu/Documents/ChatGPT/MyCarrier');weights=asset/'datasets/selfshot-reid/model-cache/hub/models--facebook--dinov2-base/snapshots'/cfg['revision']/'model.safetensors'
    if sha(weights)!=cfg['weights_sha256']:raise ValueError('changed model')
    os.environ['HF_HUB_OFFLINE']='1';os.environ['MPLCONFIGDIR']='/private/tmp/mycarrier-presentation-mpl'
    import torch
    from transformers import AutoModel
    spec=importlib.util.spec_from_file_location('abo_baseline',repo/'dinov2-carrier-baseline/main.py');baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
    class Processor:
        def __call__(self,images,return_tensors):
            if return_tensors!='pt':raise ValueError('PyTorch tensors required')
            cfg_=d.PROTOCOL['primary_preprocessing'];mean=np.asarray(cfg_['normalization_mean'],np.float32);std=np.asarray(cfg_['normalization_std'],np.float32)
            tensors=[]
            for im in images:
                im=d.letterbox(im.convert('RGB'))
                tensors.append(torch.from_numpy((np.asarray(im,np.float32)/255-mean)/std).permute(2,0,1))
            return {'pixel_values':torch.stack(tensors)}
    torch.manual_seed(42);torch.use_deterministic_algorithms(True);device=baseline.choose_device();start=time.monotonic()
    model=AutoModel.from_pretrained(str(weights.parent),local_files_only=True,attn_implementation='eager').to(device).eval();model.requires_grad_(False)
    if model.training or any(p.requires_grad for p in model.parameters()):raise ValueError('model not frozen')
    flags=[]
    def hook(module,inputs):
        flags.append((torch.is_grad_enabled(),torch.is_inference_mode_enabled()))
        if flags[-1]!=(False,True):raise ValueError('unsafe inference mode')
        if time.monotonic()-start>900:raise RuntimeError('15 minute inference cap')
    model.register_forward_pre_hook(hook)
    vecs=baseline.embed_paths([Path(r['path']) for r in rows],Processor(),model,device,2)
    if set(vecs)!={Path(r['path']) for r in rows}:raise ValueError('missing required vectors')
    v={r['image_id']:vecs[Path(r['path'])].numpy() for r in rows}
    if any(x.shape!=(768,) or abs(np.linalg.norm(x)-1)>1e-5 for x in v.values()):raise ValueError('invalid normalized vectors')
    np.savez(args.plan.parent/'abo-features.npz',**v)
    gallery={r['item_id']:r for r in rows if r['role']=='Gallery'};queries=[r for r in rows if r['role']=='Query'];ranks=[]
    for q in queries:
        ranked=sorted(((k,float(v[q['image_id']]@v[r['image_id']])) for k,r in gallery.items()),key=lambda x:(-x[1],x[0]))
        ranks.append({'query':q['image_id'],'item_id':q['item_id'],'prediction':ranked[0][0],'top1_cosine':ranked[0][1],'correct':ranked[0][0]==q['item_id'],'rank':next(i+1 for i,(k,_) in enumerate(ranked) if k==q['item_id']),'positive_cosine':dict(ranked)[q['item_id']]})
    pairs=[{'a':a['image_id'],'b':b['image_id'],'item_a':a['item_id'],'item_b':b['item_id'],'same_product':a['item_id']==b['item_id'],'cosine':float(v[a['image_id']]@v[b['image_id']])} for a,b in itertools.combinations(rows,2)]
    pos=[x['cosine'] for x in pairs if x['same_product']];neg=[x['cosine'] for x in pairs if not x['same_product']]
    summary={'date':'2026-10-15','evidence_class':'B_new_actual_inference','scope':'ABO product-level exploration; NOT physical instance Re-ID','products':len(groups),'downloaded_image_references':len(plan['rows'])+len(plan.get('rejected_rows',[])),'downloaded_unique_image_files':len({r['sha256'] for r in plan['rows']+plan.get('rejected_rows',[])}),'review_accepted_images':len(rows),'gallery_images':len(gallery),'query_images':len(queries),'correct':sum(r['correct'] for r in ranks),'top1':sum(r['correct'] for r in ranks)/len(queries),'positive_image_pairs':len(pos),'negative_image_pairs':len(neg),'negative_product_relations':len({tuple(sorted([x['item_a'],x['item_b']])) for x in pairs if not x['same_product']}),'positive_median':float(np.median(pos)),'negative_median':float(np.median(neg)),'pairwise_auc':metrics.auc(pos,neg),'physical_id_verified_count':0,'independent_final_test':False,'model':cfg['model'],'revision':cfg['revision'],'weights_sha256_before_after_equal':sha(weights)==cfg['weights_sha256'],'device':str(device),'new_model_inputs':len(vecs),'frozen':True,'optimizer_steps':0,'inference_flags_verified':bool(flags) and all(x==(False,True) for x in flags),'batch_forward_calls':len(flags),'elapsed_seconds':time.monotonic()-start,'preprocessing':d.PROTOCOL['primary_preprocessing'],'plan_sha256':sha(args.plan),'catalog_photo_vs_render':'unknown','human_review':'AI visual review only; no human final acceptance'}
    dump(out/'summary.json',summary);csvout(out/'ranking.csv',ranks);csvout(out/'pairs.csv',pairs);csvout(out/'image-manifest.csv',rows)
    print(json.dumps(summary,ensure_ascii=False))
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5));bins=np.linspace(0,1,21)
    axes[0].hist(pos,bins=bins,alpha=.55,label=f'동일 상품 {len(pos)}쌍');axes[0].hist(neg,bins=bins,alpha=.55,label=f'다른 상품 {len(neg)}쌍');axes[0].legend();axes[0].set(xlabel='Cosine',ylabel='이미지쌍 수',title='ABO 상품 수준 탐색: 상관 쌍')
    x,y=metrics.roc(pos,neg);axes[1].plot(x,y,label=f'AUC {summary["pairwise_auc"]:.4f}');axes[1].plot([0,1],[0,1],'--',color='gray');axes[1].legend();axes[1].set(xlabel='FPR',ylabel='TPR',title='개별 실물 Re-ID / 독립 Test 아님')
    fig.tight_layout();metrics.savefig(fig,out/'product_similarity_roc.png')
    by={r['image_id']:r for r in rows};cases=[max((r for r in pairs if not r['same_product']),key=lambda r:r['cosine']),min((r for r in pairs if r['same_product']),key=lambda r:r['cosine'])]
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for i,case in enumerate(cases):
        for j,key in enumerate(['a','b']):
            r=by[case[key]]
            with Image.open(r['path']) as im:axes[i,j].imshow(im.convert('RGB'))
            axes[i,j].set_title(f'{r["item_id"]} · {r["image_id"]}',fontsize=11);axes[i,j].axis('off')
        axes[i,0].text(0,-.08,f'{"다른 상품 최고" if i==0 else "동일 상품 최저"} cosine {case["cosine"]:.6f}',transform=axes[i,0].transAxes)
    fig.suptitle('ABO Product-level 후보 사례 · 물리 실물 관계 미확인');fig.tight_layout(rect=(0,.045,1,.96));fig.text(.5,.01,'Images: © Amazon.com / ABO · CC BY 4.0 · 축소·배치 / 실사·렌더링 미확정',ha='center');metrics.savefig(fig,out/'product_pair_examples.png');dump(out/'example-pairs.json',cases)
    failures=[r for r in ranks if not r['correct']]
    if failures:
        fig,axes=plt.subplots(len(failures),2,figsize=(12,4*len(failures)),squeeze=False)
        for i,r in enumerate(failures):
            source=[by[r['query']],gallery[r['prediction']]]
            for j,row in enumerate(source):
                with Image.open(row['path']) as im:axes[i,j].imshow(im.convert('RGB'))
                axes[i,j].set_title(('Query 정답 ' if j==0 else '예측 Gallery ')+row['item_id']);axes[i,j].axis('off')
        fig.suptitle('ABO 실제 Top-1 실패 사례 · 상품 수준');fig.tight_layout(rect=(0,.03,1,.96));fig.text(.5,.005,'Images © Amazon.com / ABO · CC BY 4.0 · 축소·배치',ha='center');metrics.savefig(fig,out/'product_retrieval_failures.png')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--source-root',type=Path,help='Relocated cache root, hashes still mandatory');main(p.parse_args())
