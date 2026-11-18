"""Lock a preregistered, development-only Phase 8 candidate after all nine runs.

Reuses the independent run audit and recomputes the full locked Validation's
score/margin operating points. Never selects from Test or a reduced Gallery
cohort, and never treats Query cross-calibration as independent model testing.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'dinov2-carrier-baseline'))
from phase8_open_set import (LOCK, POLICY, allowed_unknown_count, analyze_ranking,
                             gallery_protocol, load_validation_vectors,
                             oof_calibration, rank_protocol)
from phase8_stability import (BUDGETS, FAMILIES, audit_run, validate_config)
from v2_data import load_v2_dataset, sha256_file

SEEDS = (42, 43, 44)
FAMILY_RULE = 'mean across three seeds of same-full-cohort FNIR@FPIR5% using score+margin; tie mean FNIR@10%, higher mean mAP, higher mean Top1, lexical family; development selection only'
REPRESENTATIVE_RULE = 'median FNIR@5% within chosen family; seed ascending final tie, not best-of-three'


def _pinned_json(path, expected=None):
    path = Path(path)
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        raise ValueError('Independent JSON SHA-256 pin differs')
    with path.open(encoding='utf-8') as stream:
        value = json.load(stream)
    if sha256_file(path) != digest:
        raise ValueError('JSON changed during read')
    return value, digest


def validate_prereg(value):
    if value.get('registered_before_new_seed_training') is not True or value.get('lock_sha256') != LOCK:
        raise ValueError('Expected pre-training registration for the immutable v2 dataset')
    expected = {'images':282, 'gallery_identities':64, 'gallery_photos':64,
                'known_queries':158, 'unknown_queries':60}
    if (value.get('main_validation') != expected or value.get('repeat_seeds') != [43,44]
            or value.get('operating_points') != [.05,.10]
            or value.get('family_selection') != FAMILY_RULE
            or value.get('representative_seed') != REPRESENTATIVE_RULE):
        raise ValueError('Preregistered selection rule or full Validation cohort differs')
    protected = value.get('protected', {})
    if (protected.get('physical_carriers') != 5 or protected.get('unmapped_physical_slots') != 3
            or protected.get('Phase5_Test') != 'no inference or selection'
            or protected.get('v2_Test') != 'no image reads, inference or selection in Phase8'):
        raise ValueError('Preregistration does not preserve evaluation protections')
    if value.get('resource_limits', {}).get('paid_GPU') is not False:
        raise ValueError('Paid GPU use is forbidden')


def validate_manifest(value):
    entries = value.get('models')
    if not isinstance(entries, list) or len(entries) != 9:
        raise ValueError('Candidate selection requires all nine completed seed/family runs')
    pairs = [(entry.get('family'), entry.get('seed')) for entry in entries]
    if (len(set(pairs)) != 9 or set(pairs) != {(f,s) for f in FAMILIES for s in SEEDS}
            or any(type(entry.get('seed')) is not int for entry in entries)):
        raise ValueError('Missing, repeated, or unauthorized family/seed')
    names = [entry.get('name') for entry in entries]
    if (any(not isinstance(n,str) or not n or Path(n).name != n or n in {'.','..'} for n in names)
            or len(set(names)) != 9):
        raise ValueError('Unsafe/repeated model result name')
    for entry in entries:
        if not isinstance(entry.get('run_dir'), str) or not entry['run_dir']:
            raise ValueError('Every model needs its original completed run directory')
        for key in ('vectors_sha256','checkpoint_sha256'):
            value = entry.get(key)
            if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError('Every model requires vector and checkpoint SHA-256 pins')
        run = Path(entry['run_dir'])
        if Path(entry.get('vectors_path','')).resolve() != (run/'restored-validation.npz').resolve():
            raise ValueError('Manifest vectors do not belong to their declared run')
    return sorted(entries, key=lambda r:(r['family'],r['seed']))


def _op(row, limit):
    found=[item for item in row['operating_points'] if item['fpir_limit']==limit]
    if len(found)!=1:
        raise ValueError('Missing or duplicate registered operating point')
    return found[0]


def choose_candidate(records):
    """Use exact Known-miss fractions for the two primary family tie-breaks."""
    if (len(records)!=9 or {(r['family'],r['seed']) for r in records} != {(f,s) for f in FAMILIES for s in SEEDS}
            or len({(r['family'],r['seed']) for r in records})!=9):
        raise ValueError('Selection needs all three seeds of all three families')
    for row in records:
        if len(row['operating_points'])!=2 or type(row['seed']) is not int:
            raise ValueError('Expected exactly OP5/OP10 and an integer registered seed')
        for limit in (.05,.10):
            op = _op(row,limit)
            if ((op['known_query_count'],op['unknown_query_count']) != (158,60)
                    or op.get('method')!='score_and_margin'
                    or op['unknown_accepted']>allowed_unknown_count(limit,60)
                    or op['maximum_unknown_accept_count']!=allowed_unknown_count(limit,60)
                    or op['fn']+op['tp']!=158 or op['fnir']!=op['fn']/158
                    or op['fpir']!=op['unknown_accepted']/60):
                raise ValueError('Model selection point is not the protected full-cohort constrained rule')
        if not all(math.isfinite(row[k]) and 0<=row[k]<=1 for k in ('top1','mAP')):
            raise ValueError('Invalid family retrieval metric')
    summary=[]
    order={}
    for family in FAMILIES:
        rows=sorted((r for r in records if r['family']==family),key=lambda r:r['seed'])
        fn5=Fraction(sum(_op(r,.05)['fn'] for r in rows),3*158)
        fn10=Fraction(sum(_op(r,.10)['fn'] for r in rows),3*158)
        top1=statistics.mean(r['top1'] for r in rows)
        mean_map=statistics.mean(r['mAP'] for r in rows)
        summary.append({'family':family,'seeds':[r['seed'] for r in rows],
                        'mean_fnir_at_fpir5':float(fn5),'mean_fnir_at_fpir10':float(fn10),
                        'mean_mAP':mean_map,'mean_top1':top1,
                        'sample_sd_fnir_at_fpir5':statistics.stdev(_op(r,.05)['fnir'] for r in rows)})
        order[family]=(fn5,fn10,-mean_map,-top1,family)
    family=min(order,key=order.get)
    candidates=[r for r in records if r['family']==family]
    median=sorted(Fraction(_op(r,.05)['fn'],158) for r in candidates)[1]
    representative=min((r for r in candidates if Fraction(_op(r,.05)['fn'],158)==median),key=lambda r:r['seed'])
    return representative,sorted(summary,key=lambda row:order[row['family']])


def _oof_evidence(value):
    evidence=[]
    for limit in (.05,.10):
        margin=next(r for r in value['aggregate'] if r['method']=='score_and_margin' and r['calibration_fpir_limit']==limit)
        control=next(r for r in value['aggregate'] if r['method']=='score_only' and r['calibration_fpir_limit']==limit)
        evidence.append({'calibration_fpir_limit':limit,'score_and_margin':margin,'score_only_control':control,
                         'OOF_constraint_met':margin['unknown_accepted']<=allowed_unknown_count(limit,margin['unknown_query_count']),
                         'control_OOF_constraint_met':control['unknown_accepted']<=allowed_unknown_count(limit,control['unknown_query_count']),
                         'fnir_margin_minus_score_only':margin['fnir']-control['fnir'],
                         'fpir_margin_minus_score_only':margin['fpir']-control['fpir'],
                         'single_deployment_threshold_exists':False})
    return evidence


def select(prereg_path, expected_prereg_sha256, manifest_path, source_root, output):
    output=Path(output)
    if output.exists():
        raise FileExistsError('Never overwrite a locked development candidate')
    prereg,prereg_sha=_pinned_json(prereg_path,expected_prereg_sha256)
    validate_prereg(prereg)
    manifest,manifest_sha=_pinned_json(manifest_path)
    entries=validate_manifest(manifest)
    dataset=load_v2_dataset(ROOT/'audits/2026-11-18/v2-finalization',Path(source_root),
                            expected_lock_sha256=LOCK,repository_root=ROOT,verify_images=False)
    train=dataset.rows_for('train');validation=dataset.rows_for('validation')
    if (len(train),len(validation))!=(1254,282):
        raise ValueError('Unexpected immutable Train/Validation population')
    overlay=gallery_protocol(validation,'locked_single')
    if overlay['counts']!={'gallery_identities':64,'gallery_images':64,'known_queries':158,'unknown_queries':60,
                          'queries':218,'promoted_images':0,'excluded_query_images':0,'identities_with_no_remaining_known_query':0}:
        raise ValueError('Candidate must use the original full Validation query cohort')
    reference_path=ROOT/'experiments/phase7-local-2026-11-18/models/head_only/config.json'
    reference,reference_sha=_pinned_json(reference_path)
    by_pair={(e['family'],e['seed']):e for e in entries}
    parent_sha={}
    for seed in SEEDS:
        head_dir=Path(by_pair[('head_only',seed)]['run_dir'])
        parent,_=_pinned_json(head_dir/'completed.json')
        parent_sha[seed]=parent['best_checkpoint_sha256']
    records=[];audits=[];frozen_inputs=[];oof_by_name={};configs={}
    for entry in entries:
        family,seed=entry['family'],entry['seed'];run=Path(entry['run_dir']).resolve()
        if run.is_symlink() or not run.is_dir():
            raise ValueError('Missing/unsafe run directory')
        config,_=_pinned_json(run/'config.json')
        completion,_=_pinned_json(run/'completed.json')
        if family!='head_only' and (completion.get('sampled_peak_mps_driver_bytes',0)<=0 or completion.get('memory',{}).get('mps_driver_bytes',0)<=0):
            raise ValueError('Image adaptation lacks measured local MPS execution evidence')
        validate_config(config,reference,family,seed,None if family=='head_only' else parent_sha[seed])
        result,_,audit=audit_run(run,family,seed,train,validation,reference,None if family=='head_only' else parent_sha[seed])
        if result['checkpoint_sha256']!=entry['checkpoint_sha256']:
            raise ValueError('Run-selected checkpoint differs from input manifest')
        vectors,vector_provenance=load_validation_vectors(entry['vectors_path'],validation,
                entry['vectors_sha256'],entry['checkpoint_sha256'])
        ranking=rank_protocol(validation,vectors,overlay)
        if ranking['top1_accuracy']!=result['top1'] or ranking['mAP']!=result['mAP']:
            raise ValueError('Verified full Validation ranking differs from run audit')
        analysis=analyze_ranking(ranking)
        record={'name':entry['name'],'family':family,'seed':seed,'run_dir':str(run),
                'checkpoint_sha256':entry['checkpoint_sha256'],'checkpoint_name':result['best_checkpoint'],
                'top1':result['top1'],'mAP':result['mAP'],
                'operating_points':analysis['constrained_score_margin'],
                'score_only_control_points':analysis['constrained_score']}
        records.append(record);audits.append(audit);configs[entry['name']]=config
        oof_by_name[entry['name']]=oof_calibration(validation,ranking)
        for name,key in [('config.json','config_sha256'),('completed.json','completion_sha256'),('history.json','history_sha256')]:
            frozen_inputs.append((run/name,audit[key]))
        frozen_inputs.extend([(run/'restored-validation.npz',vector_provenance['sha256']),
                              (run/result['best_checkpoint'],entry['checkpoint_sha256'])])
    representative,families=choose_candidate(records)
    selected_name=representative['name']
    selected_oof=oof_by_name[selected_name]
    result={'schema':'mycarrier-phase8-development-candidate-lock-v1',
            'status':'DEVELOPMENT_ONLY','production_recommended':False,
            'independent_test_validation_completed':False,
            'reason':'Family, seed, checkpoint and rejection parameters were chosen using Validation; Query cross-calibration does not remove model-selection bias',
            'dataset_lock_sha256':LOCK,'preregistered_protocol_sha256':prereg_sha,
            'input_manifest_sha256':manifest_sha,'phase7_reference_config_sha256':reference_sha,
            'all_nine_runs_completed_and_audited':True,
            'selection_rules':{'family':FAMILY_RULE,'representative_seed':REPRESENTATIVE_RULE,
                               'operating_point':POLICY['constrained_selection'],'gallery_protocol':'locked_single'},
            'family_ranking':families,'model_selection_records':records,
            'selected_model':{**representative,'checkpoint_path':str(Path(representative['run_dir'])/representative['checkpoint_name']),
                              'training_pins':configs[selected_name]},
            'locked_rejection_parameters':representative['operating_points'],
            'selected_model_OOF_evidence':_oof_evidence(selected_oof),
            'selected_model_OOF_protocol':selected_oof['fold_protocol'],
            'OOF_interpretation':selected_oof['warning'],
            'validation_counts':{'images':282,'gallery_identities':64,'gallery_images':64,'known_queries':158,'unknown_queries':60},
            'validation_rows':validation,'gallery_overlay':overlay,
            'metric_definitions':{'top1_mAP':'Known158 only; Gallery one identity prototype; AP is reciprocal rank',
                                  'FPIR':'Unknown accepted / Unknown60',
                                  'FNIR':'Known not correctly accepted / Known158, including rejection and wrong identity',
                                  'identity_F1':'2TP/(2TP+FP+FN), accepted wrong Known counts in FP and FN',
                                  'acceptance':POLICY['acceptance'],
                                  'scoring_precision':'NumPy float64 stable normalization/cosine from preserved float32 model embeddings'},
            'run_audits':audits,'code_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in (Path(__file__).resolve(),ROOT/'scripts/phase8_open_set.py',ROOT/'scripts/phase8_stability.py',ROOT/'dinov2-carrier-baseline/local_finetuning.py',ROOT/'dinov2-carrier-baseline/image_training.py',ROOT/'dinov2-carrier-baseline/head_training.py',ROOT/'dinov2-carrier-baseline/retrieval_metrics.py',ROOT/'dinov2-carrier-baseline/v2_data.py')},
            'source_image_reads':0,'model_inference_calls':0,'test_used':False,'physical_evaluation_used':False,
            'physical_carriers_reserved':5,'unmapped_physical_reservation_slots':3}
    if (sha256_file(prereg_path)!=prereg_sha or sha256_file(manifest_path)!=manifest_sha
            or sha256_file(reference_path)!=reference_sha):
        raise ValueError('Selection input JSON changed during audit')
    for path,digest in frozen_inputs:
        if sha256_file(path)!=digest:
            raise ValueError('Source run artifact changed during candidate selection')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')
    return {'selected_family':representative['family'],'representative_seed':representative['seed'],
            'checkpoint_sha256':representative['checkpoint_sha256'],'candidate_lock_sha256':sha256_file(output),
            'production_recommended':False,'test_used':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prereg',type=Path,required=True)
    parser.add_argument('--expected-prereg-sha256',required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(select(args.prereg,args.expected_prereg_sha256,args.manifest,args.source_root,args.output)))
