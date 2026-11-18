"""Summarize saved Phase 7 Validation results, without models or media I/O."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'dinov2-carrier-baseline'))
from local_finetuning import LOCK, write_json, write_csv
from v2_data import load_v2_dataset


def independent_counts(scores, correct, known, threshold):
    """Recompute identification events without the training metric function."""
    scores=np.asarray(scores,dtype=np.float64)
    known=np.asarray(known,dtype=bool)
    correct=np.asarray(correct,dtype=bool)
    if (scores.ndim!=1 or scores.shape!=known.shape or scores.shape!=correct.shape
            or not np.isfinite(scores).all() or not np.isfinite(threshold)
            or np.any(correct & ~known)):
        raise ValueError('Invalid independent metric inputs')
    accepted=scores>=threshold
    tp=int(np.count_nonzero(known & correct & accepted))
    wrong=int(np.count_nonzero(known & ~correct & accepted))
    unknown_accepted=int(np.count_nonzero(~known & accepted))
    fn=int(np.count_nonzero(known & ~accepted))+wrong
    fp=wrong+unknown_accepted
    tn=int(np.count_nonzero(~known & ~accepted))
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,
                fpir=unknown_accepted/int(known.size-known.sum()) if (~known).any() else None,
                fnir=fn/int(known.sum()) if known.any() else None)


def verify_validation_vectors(expected, fullrows, vectors, predictions, metrics):
    """Bind saved vectors/predictions to exact locked Validation membership."""
    if fullrows!=expected or any(r['partition']!='validation' for r in fullrows):
        raise ValueError('Saved vectors differ from canonical locked Validation rows')
    vectors=np.asarray(vectors,dtype=np.float64)
    if vectors.ndim!=2 or len(vectors)!=len(fullrows) or not np.isfinite(vectors).all():
        raise ValueError('Invalid full Validation vectors')
    norms=np.linalg.norm(vectors,axis=1,keepdims=True)
    if np.any(norms==0): raise ValueError('Zero full Validation vector')
    vectors=vectors/norms
    galleries=[i for i,r in enumerate(fullrows) if r['role']=='gallery']
    queries=[i for i,r in enumerate(fullrows) if r['role'] in {'query_known','query_unknown'}]
    enrolled=[fullrows[i]['source_label'] for i in galleries]
    if len(enrolled)!=len(set(enrolled)) or len(predictions)!=len(queries):
        raise ValueError('Gallery prototypes or query population differ')
    sims=vectors[queries]@vectors[galleries].T
    ap=[]; known=[]; correct=[]; saved_scores=[]
    for row,scores,prediction in zip([fullrows[i] for i in queries],sims,predictions):
        order=sorted(range(len(enrolled)),key=lambda j:(-scores[j],enrolled[j]))
        predicted=enrolled[order[0]]
        is_known=row['source_label'] in enrolled
        is_correct=is_known and predicted==row['source_label']
        if (prediction['relative_path']!=row['relative_path']
                or prediction['true_id']!=row['source_label']
                or prediction['predicted_id']!=predicted
                or str(prediction['known'])!=str(is_known)
                or str(prediction['correct'])!=str(is_correct)):
            raise ValueError('Saved predictions differ from full Validation vectors')
        score=float(prediction['score'])
        if not np.isfinite(score) or abs(score-float(scores[order[0]]))>2e-5:
            raise ValueError('Saved score differs from full Validation vectors')
        if is_known: ap.append(1.0/(1+[enrolled[j] for j in order].index(row['source_label'])))
        known.append(is_known);correct.append(is_correct);saved_scores.append(score)
    known=np.asarray(known,dtype=bool);correct=np.asarray(correct,dtype=bool)
    if not known.any() or not (~known).any(): raise ValueError('Missing known/unknown Validation population')
    if abs(float(correct[known].mean())-metrics['top1'])>1e-12:
        raise ValueError('Independent Top1 mismatch')
    if abs(float(np.mean(ap))-metrics['mAP'])>1e-12:
        raise ValueError('Independent mAP mismatch')
    # Use preserved scores after proving agreement with full vectors. This keeps
    # exact >= behavior at the selected threshold despite tiny backend rounding.
    check=independent_counts(saved_scores,correct,known,metrics['threshold'])
    for name,value in check.items():
        if abs(value-metrics[name])>1e-12: raise ValueError('Independent saved metric mismatch')
    return np.asarray(saved_scores),correct,known


def summarize(runs, output):
    dataset=load_v2_dataset(ROOT/'audits/2026-11-18/v2-finalization',ROOT/'datasets/phase7-v2-source',expected_lock_sha256=LOCK,repository_root=ROOT,verify_images=False)
    canonical=dataset.rows_for('validation')
    if len(canonical)!=282 or sum(r['role']=='gallery' for r in canonical)!=64:
        raise ValueError('Wrong locked Validation population')
    output.mkdir(parents=True,exist_ok=False)
    comparison=[]; curves=[]; fixed=[]; query_order=None
    for mode, folder, evaluation in [('frozen','cache-v1','frozen-validation'),('head_only','head-v1','selected-validation'),('lora','lora-v1','selected-validation'),('last2','last2-v1','selected-validation')]:
        run=runs/folder
        if not (run/'completed.json').is_file():
            continue
        completion=json.loads((run/'completed.json').read_text())
        metrics=json.loads((run/evaluation/'metrics.json').read_text())
        with (run/evaluation/'predictions.csv').open() as stream:
            predictions=list(csv.DictReader(stream))
        order=[r['relative_path'] for r in predictions]
        if query_order is None: query_order=order
        if order!=query_order or len(order)!=218: raise ValueError('Models used different Validation queries')
        scores=np.array([float(r['score']) for r in predictions])
        known=np.array([r['known']=='True' for r in predictions])
        correct=np.array([r['predicted_id']==r['true_id'] and k for r,k in zip(predictions,known)])
        if known.sum()!=158 or (~known).sum()!=60: raise ValueError('Wrong Validation population')
        # Independent reciprocal-rank mAP from preserved full Validation vectors.
        if mode == 'frozen':
            with np.load(run/'embeddings.npz', allow_pickle=False) as values:
                vectors=values['validation'].astype(np.float64)
            with (run/'cache-binding.json').open() as stream:
                fullrows=[r for r in json.load(stream)['rows'] if r['partition']=='validation']
        else:
            with np.load(run/'restored-validation.npz', allow_pickle=False) as values:
                vectors=values['validation'].astype(np.float64)
                fullrows=json.loads(str(values['rows_json']))
        scores,correct,known=verify_validation_vectors(canonical,fullrows,vectors,predictions,metrics)
        params=json.loads((run/'trainable.json').read_text())['parameters'] if (run/'trainable.json').is_file() else 0
        history=json.loads((run/'history.json').read_text()) if (run/'history.json').is_file() else []
        comparison.append(dict(model=mode,top1=metrics['top1'],mAP=metrics['mAP'],f1=metrics['f1'],fpir=metrics['fpir'],fnir=metrics['fnir'],threshold=metrics['threshold'],epochs=completion.get('epochs',0),trainable_parameters=params,training_seconds=sum(r['training_seconds'] for r in history),run_seconds=completion['elapsed_seconds'],process_peak_rss_bytes=completion['memory']['process_peak_rss_bytes'],sampled_peak_mps_driver_bytes=completion.get('sampled_peak_mps_driver_bytes',completion['memory'].get('mps_driver_bytes',0)),best_checkpoint=completion.get('best_checkpoint','none')))
        with (run/evaluation/'threshold_sweep.csv').open() as stream:
            sweep=list(csv.DictReader(stream))
        for r in sweep:
            checked=independent_counts(scores,correct,known,float(r['threshold']))
            for name,value in checked.items():
                if abs(value-float(r[name]))>1e-12: raise ValueError('Independent threshold sweep mismatch')
            curves.append(dict(model=mode,**r))
        for limit in (0.0,0.05,0.10,0.20):
            allowed=[r for r in sweep if float(r['fpir'])<=limit]
            best=min(allowed,key=lambda r:(float(r['fnir']),-float(r['threshold'])))
            fixed.append(dict(model=mode,fpir_limit=limit,actual_fpir=float(best['fpir']),fnir=float(best['fnir']),threshold=float(best['threshold'])))
    write_csv(output/'comparison.csv',comparison)
    write_csv(output/'threshold-sweeps.csv',curves)
    write_csv(output/'fnir-at-fpir.csv',fixed)
    write_json(output/'verification.json',{'dataset_lock_sha256':LOCK,'canonical_validation_images':282,'gallery_images':64,'validation_queries_per_model':218,'known':158,'unknown':60,'identical_query_order':True,'full_vector_rows_match_locked_validation':True,'saved_top1_ids_and_scores_verified_from_full_vectors':True,'score_absolute_tolerance':2e-5,'top1_f1_fpir_fnir_independently_recomputed':True,'threshold_sweeps_independently_recomputed':True,'mAP_independently_recomputed_from_preserved_full_validation_vectors':True,'test_inference':False,'models':len(comparison)})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    for mode in [r['model'] for r in comparison]:
        rows=[r for r in curves if r['model']==mode]
        fpir=np.array([float(r['fpir']) for r in rows]); fnir=np.array([float(r['fnir']) for r in rows]); threshold=np.array([float(r['threshold']) for r in rows])
        axes[0].plot(fpir,fnir,label=mode)
        axes[1].plot(threshold,fpir,label=f'{mode} FPIR')
        axes[1].plot(threshold,fnir,'--',label=f'{mode} FNIR')
    axes[0].set(xlabel='FPIR (unknown false acceptance)',ylabel='FNIR (known identification failure)',title='v2 Validation operating trade-off',xlim=(-.01,1.01),ylim=(-.01,1.01))
    axes[1].set(xlabel='Cosine threshold',ylabel='Rate',title='Threshold-dependent FPIR / FNIR',xlim=(-.05,1.01),ylim=(-.01,1.01))
    for ax in axes:
        ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.savefig(output/'validation-tradeoff.svg')
    svg=output/'validation-tradeoff.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    fig.savefig(output/'validation-tradeoff.png',dpi=160)
    plt.close(fig)
    print(json.dumps(comparison,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); summarize(a.runs,a.output)
