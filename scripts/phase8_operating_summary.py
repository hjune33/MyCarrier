"""Summarize complete Phase 8 operating points; saved analysis outputs only.

A shared calibration FPIR cap does not imply equal observed OOF FPIR. All
Gallery gains use the identical reduced Query cohort and paired seed deltas.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from phase8_open_set import LOCK, allowed_unknown_count

FAMILIES=('head_only','lora','last2')
SEEDS=(42,43,44)
MODES=('locked_single','reduced_single','reduced_mean2')
METHODS=('score_only','score_and_margin')
LIMITS=(.05,.1)
POPULATIONS=('development','query_oof')
SOURCE_FILES=('analysis-input-manifest.json','analysis-context.json','gallery-overlays.json',
              'model-comparison.csv','constrained-operating-points.csv','oof-operating-points.csv')


def _json(path):
    with Path(path).open(encoding='utf-8') as stream:return json.load(stream)


def _csv(path):
    with Path(path).open(encoding='utf-8',newline='') as stream:
        reader=csv.DictReader(stream)
        if not reader.fieldnames or len(reader.fieldnames)!=len(set(reader.fieldnames)):
            raise ValueError('Missing or duplicate analysis CSV columns')
        rows=list(reader)
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError('Empty or malformed analysis CSV')
    return rows


def _integer(value):
    if isinstance(value,bool):raise ValueError('Boolean is not an event count')
    result=int(value)
    if str(result)!=str(value) or result<0:raise ValueError('Noncanonical nonnegative integer count')
    return result


def _rate(value):
    result=float(value)
    if not math.isfinite(result) or not 0<=result<=1:raise ValueError('Invalid finite rate')
    return result


def _counts(row,known):
    keys=('tp','fp','fn','tn','known_correct_accepted','known_misidentified','known_rejected',
          'unknown_accepted','unknown_rejected','known_query_count','unknown_query_count','query_count')
    counts={k:_integer(row[k]) for k in keys}
    if (counts['known_query_count'],counts['unknown_query_count'],counts['query_count'])!=(known,60,known+60):
        raise ValueError('Operating point query cohort differs from locked overlay')
    tp=counts['known_correct_accepted'];wrong=counts['known_misidentified'];ua=counts['unknown_accepted']
    if (tp+wrong+counts['known_rejected']!=known or ua+counts['unknown_rejected']!=60
            or (counts['tp'],counts['fp'],counts['fn'],counts['tn'])!=(tp,wrong+ua,known-tp,60-ua)):
        raise ValueError('Identification event counts are inconsistent')
    fp=wrong+ua;fn=known-tp;denom=2*tp+fp+fn
    expected={'fpir':ua/60,'fnir':fn/known,'f1':2*tp/denom if denom else 0.,
              'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/known}
    rates={k:_rate(row[k]) for k in expected}
    if any(abs(rates[k]-v)>1e-12 for k,v in expected.items()):
        raise ValueError('Stored rate differs from independent event-count formula')
    return {**counts,**rates}


def validate_sources(analysis):
    """Require nine models and exact fixed/full versus matched/reduced cohorts."""
    analysis=Path(analysis)
    manifest=_json(analysis/'analysis-input-manifest.json')
    context=_json(analysis/'analysis-context.json')
    overlays=_json(analysis/'gallery-overlays.json')
    if (manifest.get('dataset_lock_sha256')!=LOCK or context.get('dataset_lock_sha256')!=LOCK
            or context.get('test_used') is not False or context.get('original_media_reads')!=0
            or context.get('model_inference_calls')!=0):
        raise ValueError('Analysis does not preserve the immutable dataset/evaluation restrictions')
    entries=manifest.get('manifest',{}).get('models')
    if not isinstance(entries,list) or len(entries)!=9:
        raise ValueError('Final operating summary requires all nine model/seed runs')
    by_name={r['name']:(r['family'],r['seed']) for r in entries}
    expected={(f,s) for f in FAMILIES for s in SEEDS}
    if len(by_name)!=9 or set(by_name.values())!=expected or any(type(r['seed']) is not int for r in entries):
        raise ValueError('Missing, repeated or unauthorized model/seed')
    if set(overlays)!=set(MODES):raise ValueError('Missing Gallery overlay')
    for mode in MODES:
        overlay=overlays[mode];known=158 if mode=='locked_single' else 94
        counts=overlay['counts']
        gallery_images=128 if mode=='reduced_mean2' else 64
        if (overlay.get('mode')!=mode or overlay.get('locked_roles_modified') is not False
                or overlay.get('enrollment_selection_uses_scores') is not False
                or counts['gallery_identities']!=64 or counts['gallery_images']!=gallery_images
                or counts['known_queries']!=known or counts['unknown_queries']!=60 or counts['queries']!=known+60):
            raise ValueError('Unexpected Gallery/Query overlay population')
        galleries=overlay['gallery_indices'];queries=overlay['query_indices']
        if (len(galleries)!=gallery_images or len(set(galleries))!=len(galleries)
                or len(queries)!=known+60 or len(set(queries))!=len(queries)
                or set(galleries)&set(queries)
                or any(type(i) is not int or not 0<=i<282 for i in galleries+queries)):
            raise ValueError('Gallery/Query index leakage or invalid population')
    reduced=overlays['reduced_single'];multi=overlays['reduced_mean2']
    if (reduced['cohort_id']!=multi['cohort_id'] or reduced['query_indices']!=multi['query_indices']
            or reduced['cohort_id']==overlays['locked_single']['cohort_id']
            or reduced['gallery_indices']!=overlays['locked_single']['gallery_indices']):
        raise ValueError('Multi-view comparison does not use the exact matched reduced cohort')
    model_rows=_csv(analysis/'model-comparison.csv');seen=set()
    for row in model_rows:
        name=row['model'];mode=row['gallery_protocol']
        if name not in by_name or mode not in MODES or (name,mode) in seen:
            raise ValueError('Missing/duplicate/unknown model ranking row')
        seen.add((name,mode));family,seed=by_name[name];known=158 if mode=='locked_single' else 94
        if (row['family']!=family or _integer(row['seed'])!=seed
                or row['cohort_id']!=overlays[mode]['cohort_id']
                or _integer(row['known_query_count'])!=known or _integer(row['unknown_query_count'])!=60
                or _integer(row['gallery_identity_count'])!=64):
            raise ValueError('Model ranking uses a different identity/query cohort')
        if _rate(row['mAP'])+1e-12<_rate(row['top1']):raise ValueError('Inconsistent single-prototype retrieval metrics')
    if seen!={(n,m) for n in by_name for m in MODES}:raise ValueError('Incomplete nine-model ranking comparison')
    all_rows={}
    for population,filename,limit_key in [('development','constrained-operating-points.csv','fpir_limit'),('query_oof','oof-operating-points.csv','calibration_fpir_limit')]:
        indexed={}
        for row in _csv(analysis/filename):
            name=row['model'];mode=row['gallery_protocol'];method=row['method'];limit=_rate(row[limit_key])
            if name not in by_name or mode not in MODES or method not in METHODS or limit not in LIMITS:
                raise ValueError('Unauthorized operating point key')
            family,seed=by_name[name];known=158 if mode=='locked_single' else 94
            if row['family']!=family or _integer(row['seed'])!=seed or row['cohort_id']!=overlays[mode]['cohort_id']:
                raise ValueError('Operating point model or query-cohort binding differs')
            counts=_counts(row,known)
            if population=='development':
                if (counts['unknown_accepted']>allowed_unknown_count(limit,60)
                        or _integer(row['maximum_unknown_accept_count'])!=allowed_unknown_count(limit,60)):
                    raise ValueError('Development operating point exceeds its exact FPIR upper bound')
            elif row.get('deployment_single_threshold')!='False':
                raise ValueError('OOF thresholds must not be represented as one deployment threshold')
            key=(family,seed,mode,method,limit)
            if key in indexed:raise ValueError('Duplicated operating point')
            indexed[key]={**counts,'population':population,'family':family,'seed':seed,'gallery_protocol':mode,
                          'method':method,'fpir_limit':limit,'cohort_id':row['cohort_id'],
                          'constraint_met':counts['unknown_accepted']<=allowed_unknown_count(limit,60)}
        expected_keys=set(itertools.product(FAMILIES,SEEDS,MODES,METHODS,LIMITS))
        if set(indexed)!=expected_keys:raise ValueError('Incomplete all-nine-model operating point table')
        all_rows[population]=indexed
    return all_rows,overlays


def describe(values):
    values=[float(v) for v in values]
    if len(values)!=3 or not all(math.isfinite(v) for v in values):
        raise ValueError('Summary requires exactly three finite seed measurements')
    return {'mean':statistics.mean(values),'sample_sd':statistics.stdev(values),'min':min(values),'max':max(values)}


def summarize_rows(rows):
    grouped=[];margin_delta=[];gallery_delta=[]
    for population,family,mode,method,limit in itertools.product(POPULATIONS,FAMILIES,MODES,METHODS,LIMITS):
        points=[rows[population][family,seed,mode,method,limit] for seed in SEEDS]
        row={'population':population,'family':family,'gallery_protocol':mode,'method':method,'fpir_limit':limit,
             'n_seeds':3,'known_queries':points[0]['known_query_count'],'unknown_queries':60,
             'constraint_met_seeds':sum(p['constraint_met'] for p in points)}
        for metric in ('fpir','fnir','f1'):
            row.update({metric+'_'+k:v for k,v in describe(p[metric] for p in points).items()})
        grouped.append(row)
    for population,family,mode,limit in itertools.product(POPULATIONS,FAMILIES,MODES,LIMITS):
        scores=[rows[population][family,seed,mode,'score_only',limit] for seed in SEEDS]
        margins=[rows[population][family,seed,mode,'score_and_margin',limit] for seed in SEEDS]
        row={'population':population,'family':family,'gallery_protocol':mode,'fpir_limit':limit,'n_seeds':3,
             'score_constraint_met_seeds':sum(p['constraint_met'] for p in scores),
             'margin_constraint_met_seeds':sum(p['constraint_met'] for p in margins),
             'margin_fnir_improved_seeds':sum(b['fnir']<a['fnir'] for a,b in zip(scores,margins)),
             'margin_actual_fpir_no_higher_seeds':sum(b['fpir']<=a['fpir'] for a,b in zip(scores,margins))}
        for metric in ('fpir','fnir','f1'):
            row.update({'delta_'+metric+'_margin_minus_score_'+k:v for k,v in describe(b[metric]-a[metric] for a,b in zip(scores,margins)).items()})
        margin_delta.append(row)
    for population,family,method,limit in itertools.product(POPULATIONS,FAMILIES,METHODS,LIMITS):
        single=[rows[population][family,seed,'reduced_single',method,limit] for seed in SEEDS]
        multi=[rows[population][family,seed,'reduced_mean2',method,limit] for seed in SEEDS]
        if any(a['cohort_id']!=b['cohort_id'] or a['known_query_count']!=94 or b['known_query_count']!=94 for a,b in zip(single,multi)):
            raise ValueError('Gallery delta attempted across different Query cohorts')
        row={'population':population,'family':family,'method':method,'fpir_limit':limit,'n_seeds':3,
             'known_queries':94,'unknown_queries':60,'identical_reduced_query_cohort':True,
             'single_constraint_met_seeds':sum(p['constraint_met'] for p in single),
             'mean2_constraint_met_seeds':sum(p['constraint_met'] for p in multi),
             'fnir_improved_seeds':sum(b['fnir']<a['fnir'] for a,b in zip(single,multi)),
             'actual_fpir_no_higher_seeds':sum(b['fpir']<=a['fpir'] for a,b in zip(single,multi))}
        for metric in ('fpir','fnir','f1'):
            row.update({'single_'+metric+'_mean':statistics.mean(p[metric] for p in single),
                        'mean2_'+metric+'_mean':statistics.mean(p[metric] for p in multi)})
            row.update({'delta_'+metric+'_mean2_minus_single_'+k:v for k,v in describe(b[metric]-a[metric] for a,b in zip(single,multi)).items()})
        gallery_delta.append(row)
    return grouped,margin_delta,gallery_delta


def _write_csv(path,rows):
    with Path(path).open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)


def _save_figure(fig,stem):
    fig.savefig(stem.with_suffix('.svg'))
    path=stem.with_suffix('.svg');path.write_text('\n'.join(x.rstrip() for x in path.read_text().splitlines())+'\n')
    fig.savefig(stem.with_suffix('.png'),dpi=170)


def figures(grouped,gallery_delta,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter,FuncFormatter
    import numpy as np
    families=list(FAMILIES);labels=['Head-only','LoRA','Last2'];x=np.arange(3)
    series=[('development','score_only','Dev score','#2878B5','o'),
            ('development','score_and_margin','Dev score+margin','#E78A18','o'),
            ('query_oof','score_only','Query OOF score','#2878B5','s'),
            ('query_oof','score_and_margin','Query OOF score+margin','#E78A18','s')]
    fig,axes=plt.subplots(2,2,figsize=(11,7.2));handles=[]
    for row,limit in enumerate(LIMITS):
        for column,metric in enumerate(('fpir','fnir')):
            ax=axes[row,column]
            for offset,(population,method,label,color,marker) in zip((-.27,-.09,.09,.27),series):
                points=[next(r for r in grouped if r['population']==population and r['family']==family and r['gallery_protocol']=='locked_single' and r['method']==method and r['fpir_limit']==limit) for family in families]
                h=ax.errorbar(x+offset,[p[metric+'_mean'] for p in points],yerr=[p[metric+'_sample_sd'] for p in points],fmt=marker,color=color,markerfacecolor=color if population=='development' else 'white',capsize=3,markersize=5,label=label)
                if row==0 and column==0:handles.append(h)
            if metric=='fpir':ax.axhline(limit,color='0.45',linestyle='--',linewidth=1)
            ax.set_xticks(x,labels);ax.set_title(f'Calibration cap {limit:.0%}: observed {metric.upper()}')
            ax.set_ylabel(metric.upper());ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.grid(axis='y',alpha=.25)
            if metric=='fnir':ax.set_ylim(0,1)
            else:ax.set_ylim(bottom=0)
    fig.suptitle('Main cohort: Known158 / Unknown60; mean ± seed sample SD (n=3)\nSame calibration FPIR cap; Query OOF FPIR may exceed it',fontsize=12,y=.995)
    fig.legend(handles,[s[2] for s in series],loc='upper center',bbox_to_anchor=(.5,.93),ncol=4,fontsize=9)
    fig.subplots_adjust(top=.83,bottom=.07,left=.08,right=.98,hspace=.35,wspace=.24)
    _save_figure(fig,output/'main-margin-dev-vs-oof');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7.2));handles=[]
    for row,limit in enumerate(LIMITS):
        for column,metric in enumerate(('fnir','fpir')):
            ax=axes[row,column]
            for offset,(population,method,label,color,marker) in zip((-.27,-.09,.09,.27),series):
                points=[next(r for r in gallery_delta if r['population']==population and r['family']==family and r['method']==method and r['fpir_limit']==limit) for family in families]
                h=ax.errorbar(x+offset,[p['delta_'+metric+'_mean2_minus_single_mean'] for p in points],yerr=[p['delta_'+metric+'_mean2_minus_single_sample_sd'] for p in points],fmt=marker,color=color,markerfacecolor=color if population=='development' else 'white',capsize=3,markersize=5,label=label)
                if row==0 and column==0:handles.append(h)
            ax.axhline(0,color='0.45',linestyle='--',linewidth=1);ax.set_xticks(x,labels)
            ax.set_title(f'Calibration cap {limit:.0%}: paired {metric.upper()} change')
            ax.set_ylabel('Mean2 − single (percentage points)');ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f'{value*100:.0f} pp'))
            ax.grid(axis='y',alpha=.25)
    fig.suptitle('Matched reduced cohort only: Known94 / Unknown60; mean ± paired seed sample SD\nNegative FNIR change is better; same FPIR cap does not mean equal actual FPIR',fontsize=12,y=.995)
    fig.legend(handles,[s[2] for s in series],loc='upper center',bbox_to_anchor=(.5,.93),ncol=4,fontsize=9)
    fig.subplots_adjust(top=.83,bottom=.07,left=.10,right=.98,hspace=.35,wspace=.30)
    _save_figure(fig,output/'matched-gallery-deltas');plt.close(fig)


def run(analysis,output):
    analysis=Path(analysis);output=Path(output)
    if output.exists():raise FileExistsError('Use a new summary output directory')
    input_hashes={name:hashlib.sha256((analysis/name).read_bytes()).hexdigest() for name in SOURCE_FILES}
    rows,overlays=validate_sources(analysis)
    grouped,margin,gallery=summarize_rows(rows)
    output.mkdir(parents=True,exist_ok=False)
    _write_csv(output/'family-operating-summary.csv',grouped)
    _write_csv(output/'paired-margin-deltas.csv',margin)
    _write_csv(output/'matched-gallery-deltas.csv',gallery)
    figures(grouped,gallery,output)
    report={'schema':'phase8-operating-statistical-summary-v1','complete_models':9,'seeds':list(SEEDS),
            'sample_sd_definition':'sample standard deviation, denominator n-1, across three training seeds; error bars are not confidence intervals',
            'main_query_cohort':{'known':158,'unknown':60,'gallery_identities':64},
            'matched_gallery_query_cohort':{'known':94,'unknown':60,'gallery_identities':64},
            'multiview_query_cohort_matches_exactly':True,
            'same_calibration_fpir_cap_does_not_mean_equal_observed_fpir':True,
            'OOF_is_independent_model_evaluation':False,
            'interpretation':['Development score+margin search contains score-only as a special case, so in-sample gains can arise from additional fitting flexibility.',
                              'Query OOF thresholds were fitted without their held-out source groups, but model checkpoints used full Validation; this is calibration sensitivity, not independent Test evidence.',
                              'Read actual OOF FPIR and constraint_met_seeds beside FNIR; fitting a 5% or 10% cap does not guarantee that rate on held-out queries.',
                              'Gallery deltas compare mean2 against single on identical Known94/Unknown60 only; never compare these deltas with the original Known158 headline.',
                              'Three seeds do not establish statistical significance, physical identity correctness, airport performance or deployment readiness.'],
            'source_analysis_artifact_sha256':input_hashes,
            'summary_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'source_image_reads':0,'model_inference_calls':0,'test_used':False}
    if any(hashlib.sha256((analysis/name).read_bytes()).hexdigest()!=digest for name,digest in input_hashes.items()):
        raise ValueError('Saved analysis changed during summary')
    with (output/'interpretation.json').open('x',encoding='utf-8') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    return {'complete_models':9,'grouped_operating_rows':len(grouped),'paired_margin_rows':len(margin),'matched_gallery_delta_rows':len(gallery),'source_image_reads':0,'test_used':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(run(args.analysis,args.output)))
