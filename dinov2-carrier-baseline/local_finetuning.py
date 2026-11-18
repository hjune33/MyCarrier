"""Phase 7 local-only runner. Test is available to integrity checks only.

All learning and calibration use explicit Train/Validation allowlists. Outputs
are new directories; locked loaders, media, and old experiments stay unchanged.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import resource
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F
from dinov2_features import Dinov2ImageProcessor, load_frozen_model, model_artifact_metadata
from head_training import ProjectionHead, supervised_contrastive_loss, validate_relations
from retrieval_metrics import rank_embeddings, select_validation_threshold, open_set_metrics
from v2_data import load_v2_dataset, sha256_file

ROOT = Path(__file__).resolve().parents[1]
LOCK = '519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3'
REVISION = 'f9e44c814b77203eaa57a6bdbbd535f21ede1415'
WEIGHTS = 'd73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841'
RESOURCE_LIMITS = None


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def write_csv(path, rows):
    with Path(path).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def allowed_rows(dataset, partition):
    if partition not in {'train', 'validation'}:
        raise ValueError('Test/physical evaluation access forbidden in Phase 7 runner')
    rows = dataset.rows_for(partition)
    if any(r['partition'] != partition for r in rows):
        raise ValueError('Split leakage')
    return rows


def cover_batches(rows, epoch, seed, p=4):
    """P x 2, distinct pinned view groups, every Train image each epoch.

    Fill the final incomplete identity batch from other Train identities. Such
    padding repeats are explicit; every underlying image is visited at least once.
    """
    if p < 2 or any(r['partition'] != 'train' or r['role'] != 'train' for r in rows):
        raise ValueError('Only Train may enter sampler')
    rng = random.Random(seed + epoch * 100003)
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row['source_label'], []).append(i)
    if len(groups) < p:
        raise ValueError('Insufficient identities')
    queues = {}
    for label, indices in groups.items():
        if len({rows[i]['view_group'] for i in indices}) < 2:
            raise ValueError('Positive requires distinct source views')
        indices = indices.copy()
        rng.shuffle(indices)
        pairs = []
        while indices:
            a = indices.pop()
            candidates = [i for i in indices if rows[i]['view_group'] != rows[a]['view_group']]
            if candidates:
                b = rng.choice(candidates)
                indices.remove(b)
            else:
                b = rng.choice([i for i in groups[label] if rows[i]['view_group'] != rows[a]['view_group']])
            pairs.append([a, b])
        queues[label] = pairs
    batches = []
    while queues:
        labels = list(queues)
        rng.shuffle(labels)
        labels = labels[:p]
        if len(labels) < p:
            labels += rng.sample([x for x in groups if x not in labels], p-len(labels))
        batch = []
        for label in labels:
            if label in queues:
                batch += queues[label].pop()
                if not queues[label]:
                    del queues[label]
            else:
                a = rng.choice(groups[label])
                b = rng.choice([i for i in groups[label] if rows[i]['view_group'] != rows[a]['view_group']])
                batch += [a, b]
        batches.append(batch)
    assert {i for b in batches for i in b} == set(range(len(rows)))
    return batches


def relation_inputs(dataset, rows):
    if any(r['partition'] != 'train' for r in rows):
        raise ValueError('Non-Train loss input')
    labels = sorted({r['source_label'] for r in rows})
    n = len(labels)
    eye = torch.eye(n, dtype=torch.bool)
    # The locked loader already validated these pairs. Read its immutable
    # protocol once; relation() reparses the entire protocol on every call.
    protocol=getattr(dataset,'protocol',None)
    if protocol is not None:
        pairs={tuple(sorted(pair)) for pair in protocol['uncertain_id_pairs']}
        uncertain=torch.tensor([[tuple(sorted((a,b))) in pairs for b in labels] for a in labels])
    else:
        uncertain=torch.tensor([[dataset.relation(a,b)=='masked' for b in labels] for a in labels])
    rel = dict(same_target=eye, positive_candidate=eye.clone(), uncertain=uncertain,
               negative_allowed=~(eye | uncertain), hard_negative=torch.zeros_like(eye))
    return [labels.index(r['source_label']) for r in rows], validate_relations(rel), labels


def pixels(dataset, rows):
    if not rows or any(r['partition'] not in {'train','validation'} for r in rows):
        raise ValueError('Protected image inference forbidden')
    images = []
    try:
        for row in rows:
            images.append(dataset.read(row))
        return Dinov2ImageProcessor()(images, return_tensors='pt')['pixel_values']
    finally:
        for image in images:
            image.close()


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()


def memory(device):
    value = {'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    if device == 'mps':
        sync(device)
        value.update(mps_current_bytes=torch.mps.current_allocated_memory(),
                     mps_driver_bytes=torch.mps.driver_allocated_memory(),
                     mps_recommended_bytes=torch.mps.recommended_max_memory())
    return value


def swap_bytes():
    text = subprocess.check_output(['/usr/sbin/sysctl','-n','vm.swapusage'], text=True)
    import re
    m = re.search(r'used = ([\d.]+)([MG])', text)
    return int(float(m[1]) * (1024**2 if m[2] == 'M' else 1024**3)) if m else None


def check_resources(device):
    if RESOURCE_LIMITS is None:
        return
    maximum_driver, maximum_swap_growth, initial_swap = RESOURCE_LIMITS
    current = memory(device)
    if (current.get('mps_driver_bytes', 0) > maximum_driver or
            swap_bytes() - initial_swap > maximum_swap_growth):
        raise RuntimeError('Measured extraction resource limit exceeded')


def extract(dataset, rows, model, device, batch=8, cls=False):
    outputs = []
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(rows), batch):
            x = pixels(dataset, rows[offset:offset+batch]).to(device)
            y = model(x) if not cls else model(pixel_values=x).last_hidden_state[:,0]
            outputs.append(F.normalize(y,dim=1).cpu().numpy())
            check_resources(device)
            if offset % 128 == 0:
                print(json.dumps({'event':'extract','offset':offset,'total':len(rows)}), flush=True)
    return np.concatenate(outputs)


def read_cache(directory, train, val, pins):
    binding=json.loads((directory/'cache-binding.json').read_text())
    keys=('lock_sha256','model','versions','preprocessing','code_sha256')
    if (binding['rows'] != train+val or any(binding['pins'][key] != pins[key] for key in keys)
            or sha256_file(directory/'embeddings.npz') != binding['npz_sha256']):
        raise ValueError('Cache provenance mismatch')
    with np.load(directory/'embeddings.npz',allow_pickle=False) as arrays:
        if set(arrays.files) != {'train','validation'}:
            raise ValueError('Unexpected cache arrays')
        result=[]
        for key,rows in [('train',train),('validation',val)]:
            x=arrays[key]
            if (x.shape != (len(rows),768) or x.dtype != np.float32 or not np.isfinite(x).all()
                    or not np.allclose(np.linalg.norm(x,axis=1),1,rtol=1e-4,atol=1e-5)):
                raise ValueError('Invalid normalized CLS cache')
            result.append(torch.from_numpy(x.copy()))
    return tuple(result)


def evaluate(rows, vectors):
    if any(r['partition'] != 'validation' for r in rows):
        raise ValueError('Calibration requires Validation')
    gi = [i for i,r in enumerate(rows) if r['role']=='gallery']
    qi = [i for i,r in enumerate(rows) if r['role'] in {'query_known','query_unknown'}]
    ranking = rank_embeddings(vectors[gi],[rows[i]['source_label'] for i in gi],
                              vectors[qi],[rows[i]['source_label'] for i in qi])
    ranking['split'] = 'validation'
    selection = select_validation_threshold(ranking)
    metrics = dict(top1=ranking['top1_accuracy'], mAP=ranking['mAP'], **selection['selected_metrics'])
    predictions = [dict(relative_path=rows[i]['relative_path'],true_id=rows[i]['source_label'],
                        predicted_id=ranking['top1_ids'][j],score=float(ranking['top1_scores'][j]),
                        known=bool(ranking['is_known'][j]),correct=bool(ranking['top1_correct'][j]))
                   for j,i in enumerate(qi)]
    return metrics, selection['sweep_rows'], predictions


def save_evaluation(directory, rows, vectors):
    directory.mkdir(parents=True, exist_ok=False)
    metrics, sweep, predictions = evaluate(rows,vectors)
    write_json(directory/'metrics.json', metrics)
    write_csv(directory/'threshold_sweep.csv', sweep)
    write_csv(directory/'predictions.csv', predictions)
    return metrics


def runtime_pins(args, dataset, artifact):
    return {'lock_sha256':dataset.lock_sha256,'model':artifact,'preprocessing':Dinov2ImageProcessor().configuration,
            'versions':{p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','Pillow','pillow-heif']},
            'seed':args.seed,'p':args.p,'k':2,'loss':'supcon','temperature':0.07,
            'learning_rate':args.lr,'weight_decay':1e-4,'epochs':args.epochs,
            'mode':args.mode,'initial_head_sha256':sha256_file(args.initial_head) if args.initial_head else None,
            'selection':'validation_mAP_then_top1_then_f1_then_lower_fpir_then_earlier_epoch',
            'augmentation':False,'test_inference':False,'physical_evaluation_inference':False,
            'train_images':1254,'train_ids':254,'validation_images':282,'validation_known_queries':158,'validation_unknown_queries':60,
            'code_sha256':{p.name:sha256_file(p) for p in [Path(__file__),ROOT/'dinov2-carrier-baseline/image_training.py',ROOT/'dinov2-carrier-baseline/head_training.py',ROOT/'dinov2-carrier-baseline/retrieval_metrics.py']}}


def initialize_head(path, head, current_pins):
    from image_training import load_checkpoint
    payload=torch.load(path,map_location='cpu',weights_only=True)
    parent=payload['pins']
    keys=('lock_sha256','model','preprocessing','versions','seed')
    if parent.get('mode')!='head_only' or any(parent.get(key)!=current_pins[key] for key in keys):
        raise ValueError('Initial Head provenance mismatch')
    load_checkpoint(path,head,expected_pins=parent)
    return sha256_file(path)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['cache','head_only','lora','last2','probe'],required=True)
    parser.add_argument('--device',choices=['mps','cpu'],default='mps')
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--initial-head',type=Path)
    parser.add_argument('--probe-target',choices=['lora','last2'],default='lora')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--p',type=int,default=4)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--max-driver-gib',type=float,default=10)
    parser.add_argument('--max-swap-growth-gib',type=float,default=1)
    args=parser.parse_args(argv)
    if args.mode in {'lora','last2'} and args.initial_head is None:
        parser.error('Image adaptation requires the selected v2 Head checkpoint')
    if (args.epochs < 1 or args.p < 2 or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.max_driver_gib) or args.max_driver_gib <= 0
            or not math.isfinite(args.max_swap_growth_gib) or args.max_swap_growth_gib <= 0):
        parser.error('Invalid training budget')
    if args.device=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable: run authorized local command outside sandbox; no silent CPU fallback')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    dataset=load_v2_dataset(ROOT/'audits/2026-11-18/v2-finalization',args.source_root,
                            expected_lock_sha256=LOCK, repository_root=ROOT,verify_images=False)
    train=allowed_rows(dataset,'train'); val=allowed_rows(dataset,'validation')
    if len(train)!=1254 or len(val)!=282:
        raise ValueError('Unexpected v2 membership')
    # All used media readbacks are required even when no model is yet loaded.
    for row in train+val:
        with dataset.read(row): pass
    artifact=model_artifact_metadata(args.model_dir,REVISION)
    if artifact['weights_sha256']!=WEIGHTS:
        raise ValueError('Untrusted pretrained weights')
    from image_training import ImageTrainingModel, assert_gradients, frozen_digest, assert_frozen_unchanged, save_checkpoint, load_checkpoint
    args.output.mkdir(parents=True,exist_ok=False)
    pins=runtime_pins(args,dataset,artifact)
    write_json(args.output/'config.json',pins)
    indices, relations, labels=relation_inputs(dataset,train)
    started=time.monotonic(); start_swap=swap_bytes()
    global RESOURCE_LIMITS
    RESOURCE_LIMITS = (args.max_driver_gib*1024**3,args.max_swap_growth_gib*1024**3,start_swap)
    if args.mode=='cache':
        base=load_frozen_model(args.model_dir,args.device,revision=REVISION,local_files_only=True)
        x=extract(dataset,train+val,base,args.device,cls=True)
        np.savez(args.output/'embeddings.npz',train=x[:len(train)],validation=x[len(train):])
        write_json(args.output/'cache-binding.json',{'pins':pins,'rows':train+val,
                    'npz_sha256':sha256_file(args.output/'embeddings.npz')})
        metrics=save_evaluation(args.output/'frozen-validation',val,x[len(train):])
        write_json(args.output/'completed.json',{'metrics':metrics,'elapsed_seconds':time.monotonic()-started,'memory':memory(args.device)})
        return
    if args.mode=='head_only':
        if not args.cache: raise ValueError('Verified v2 cache required')
        features,validation=read_cache(args.cache,train,val,pins)
        features=features.to(args.device); validation=validation.to(args.device)
        model=ProjectionHead().to(args.device)
        def val_vectors():
            with torch.no_grad(): return model(validation).cpu().numpy()
    else:
        base=load_frozen_model(args.model_dir,'cpu',revision=REVISION,local_files_only=True)
        model=ImageTrainingModel(base,mode=args.probe_target if args.mode=='probe' else args.mode)
        if args.initial_head:
            initialize_head(args.initial_head,model.head,pins)
        model=model.to(args.device)
        def val_vectors(): return extract(dataset,val,model,args.device)
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=args.lr,weight_decay=1e-4)
    initial=frozen_digest(model)
    write_json(args.output/'trainable.json',{'parameters':sum(p.numel() for p in parameters),'names':[n for n,p in model.named_parameters() if p.requires_grad]})
    history=[]; best=None; best_path=None; seen=set(); updates=0; sampled_driver=0
    epochs=1 if args.mode=='probe' else args.epochs
    for epoch in range(1,epochs+1):
        model.train(); epoch_start=time.monotonic(); losses=[]; covered=set()
        batches=cover_batches(train,epoch,args.seed,args.p)
        if args.mode=='probe': batches=batches[:3]
        for step,batch in enumerate(batches):
            optimizer.zero_grad(set_to_none=True)
            x=features[batch] if args.mode=='head_only' else pixels(dataset,[train[i] for i in batch]).to(args.device)
            z=model(x)
            loss,counters=supervised_contrastive_loss(z,[indices[i] for i in batch],relations,
                                                      sample_ids=[train[i]['view_group'] for i in batch])
            if loss is None: continue
            if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
            loss.backward(); gradient=assert_gradients(model)
            torch.nn.utils.clip_grad_norm_(parameters,1.0,error_if_nonfinite=True)
            optimizer.step(); updates+=1; covered.update(batch); seen.update(batch); losses.append(float(loss.detach().cpu()))
            if step%10==0 or step==len(batches)-1:
                mem=memory(args.device); sampled_driver=max(sampled_driver,mem.get('mps_driver_bytes',0))
                current_swap=swap_bytes()
                if (sampled_driver>args.max_driver_gib*1024**3 or current_swap-start_swap>args.max_swap_growth_gib*1024**3):
                    save_checkpoint(args.output/f'resource-stop-{epoch}-{step}.pt',model,optimizer,epoch,pins=pins,extra={'step':step})
                    write_json(args.output/'resource-stop.json',{'epoch':epoch,'step':step,'memory':mem,'swap_start':start_swap,'swap_current':current_swap,'reason':'measured memory guard'})
                    return
                print(json.dumps({'event':'train','mode':args.mode,'epoch':epoch,'step':step,'steps':len(batches),'loss':losses[-1],'elapsed':time.monotonic()-epoch_start,'memory':mem}),flush=True)
        assert_frozen_unchanged(model,initial)
        if args.mode=='probe':
            write_json(args.output/'completed.json',{'probe_only':True,'updates':updates,'seconds':time.monotonic()-started,
                        'training_seconds':time.monotonic()-epoch_start,'batch':args.p*2,'gradient':gradient,
                        'memory':memory(args.device),'sampled_peak_mps_driver_bytes':sampled_driver,'full_epoch_steps':len(cover_batches(train,1,args.seed,args.p)),
                        'swap_start_bytes':start_swap,'swap_end_bytes':swap_bytes(),'frozen_unchanged':True})
            return
        if covered!=set(range(len(train))): raise RuntimeError('Epoch did not cover full Train')
        optimizer.zero_grad(set_to_none=True); model.eval()
        epoch_training_seconds=time.monotonic()-epoch_start
        metrics=save_evaluation(args.output/f'epoch-{epoch:03d}-validation',val,val_vectors())
        score=(metrics['mAP'],metrics['top1'],metrics['f1'],-metrics['fpir'],-epoch)
        path=args.output/f'epoch-{epoch:03d}.pt'
        save_checkpoint(path,model,optimizer,epoch,pins=pins,extra={'validation':metrics})
        history.append({'epoch':epoch,'loss':float(np.mean(losses)),'training_seconds':epoch_training_seconds,
                        'metrics':metrics,'unique_train_images':len(covered)})
        if best is None or score>best:
            best,best_path=score,path
    before=val_vectors()
    # Reload the final checkpoint into the live graph: exact output restoration.
    load_checkpoint(path,model,optimizer,expected_pins=pins)
    after=val_vectors()
    if not np.array_equal(before,after): raise RuntimeError('Checkpoint output restoration differs')
    load_checkpoint(best_path,model,expected_pins=pins)
    final=save_evaluation(args.output/'selected-validation',val,val_vectors())
    write_json(args.output/'history.json',history)
    write_json(args.output/'completed.json',{'metrics':final,'best_checkpoint':best_path.name,'best_checkpoint_sha256':sha256_file(best_path),
                'epochs':epochs,'optimizer_updates':updates,'unique_train_images_seen':len(seen),
                'elapsed_seconds':time.monotonic()-started,'memory':memory(args.device),'sampled_peak_mps_driver_bytes':sampled_driver,
                'swap_start_bytes':start_swap,'swap_end_bytes':swap_bytes(),'frozen_unchanged':True,'checkpoint_output_equal':True,
                'test_inference':False,'physical_evaluation_inference':False})

if __name__=='__main__':
    main()
