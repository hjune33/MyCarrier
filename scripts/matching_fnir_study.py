"""Three-photo matching comparison on preserved Validation embeddings only.

prepare seals a previously reproduced Mean baseline, objective registration-only
quality measurements, and score-free source-group Query folds. analyze never
loads a model or image and never reads protected Test vectors or predictions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'dinov2-carrier-baseline'))
import registration_count_study as registration
from phase8_open_set import accepted_metrics, calibration_folds
from retrieval_metrics import rank_embeddings
from v2_data import sha256_file

NAMESPACE = ROOT/'experiments/matching-fnir-2026-11-20'
REGISTRATION_PLAN = ROOT/'experiments/registration-count-2026-11-20/preflight-v1/analysis-plan.json'
REGISTRATION_PLAN_SHA = '7a14786228038f21fc1f070f13106d237be06297e8361f46cadb6fa8ac230d93'
OLD_RESULTS = ROOT/'experiments/registration-count-2026-11-20/results-v1'
OLD_SUMMARY_SHA = 'f321a6304692c43808353f65e838353d34cf25d45be0dcd50b3cb601dad82341'
BASELINE_RECEIPT_SHA = '972715e1707e2b9e93580a652a4ef69e144afd16fc0914216f760746aa519f9f'
STUDY_DESIGN = NAMESPACE/'study-design-v1.json'
STUDY_DESIGN_SHA = '41a468aa556f22dab970bf079345badcb02c399360f25112a4212ea51925d3cd'
QUALITY_PINS = {
    'quality-rule.json':'9a7d64f4465864c83f54514d0909d4f07947abb19ac03d731c629f76244cd8dd',
    'quality-measurements.csv':'05f2b217e14213eaa9c5a2209b354739ab529b0e000369210e8beee91d05355f',
    'quality-summary.json':'e5f61965e778d7e5a4243039a019715ead27d49511c470bf73903ddbeb49bb2b'}
METHODS = ('mean', 'max_similarity', 'quality_weighted_mean')
CV_SEEDS = (42, 43, 44)
LIMITS = (.05, .10)
ERROR_CATEGORIES = ('known_correct_accept', 'known_rank_correct_reject',
    'known_wrong_id_accept', 'known_wrong_id_reject', 'unknown_accept', 'unknown_reject')


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def output_path(path):
    path = Path(path).resolve()
    if path.exists() or path == NAMESPACE.resolve() or not path.is_relative_to(NAMESPACE.resolve()):
        raise ValueError('Use a fresh subdirectory in the matching-FNIR namespace')
    return path


def code_hashes(quality_available=False):
    paths = [Path(__file__), ROOT/'scripts/registration_count_study.py',
        ROOT/'scripts/phase8_open_set.py', ROOT/'dinov2-carrier-baseline/retrieval_metrics.py',
        ROOT/'dinov2-carrier-baseline/v2_data.py']
    if quality_available:
        paths.append(ROOT/'scripts/matching_image_quality.py')
    return {str(path.resolve()): sha256_file(path) for path in paths}


def load_locked_inputs():
    if sha256_file(REGISTRATION_PLAN) != REGISTRATION_PLAN_SHA:
        raise ValueError('Original registration plan SHA changed')
    original = registration.read_json(REGISTRATION_PLAN)
    registration.verify_hashes(original['input_sha256'])
    registration.verify_hashes(original['code_sha256'])
    rows, vectors, provenance, inputs = registration.load_inputs(original['source_root'], original['run_dir'])
    panel = original['panels']['main3']
    if (panel != registration.build_panel(rows, 'main3') or len(panel['gallery_ids']) != 50
            or panel['counts']['known_queries'] != 44 or panel['counts']['unknown_queries'] != 60
            or any(len(value) != 3 for value in panel['ordered_registration_indices'].values())):
        raise ValueError('Expected fixed three-photo G50/K44/U60 population')
    old_summary = OLD_RESULTS/'summary.json'
    if sha256_file(old_summary) != OLD_SUMMARY_SHA:
        raise ValueError('Original registration results summary changed')
    old = registration.read_json(old_summary)
    for name, digest in old['artifact_sha256'].items():
        if sha256_file(OLD_RESULTS/name) != digest:
            raise ValueError('Original registration result artifact changed')
    inputs.update({str(REGISTRATION_PLAN): REGISTRATION_PLAN_SHA,
        str(old_summary): OLD_SUMMARY_SHA,
        **{str(OLD_RESULTS/name): digest for name,digest in old['artifact_sha256'].items()}})
    return rows, vectors, panel, provenance, inputs


def verify_baseline_receipt(path):
    path = Path(path).resolve(strict=True)
    if path.is_symlink() or sha256_file(path) != BASELINE_RECEIPT_SHA:
        raise ValueError('Trusted first Mean-reproduction receipt changed')
    value = registration.read_json(path)
    expected = {'schema':'matching-fnir-mean-baseline-reproduction-v1', 'status':'passed',
        'registration_plan_sha256':REGISTRATION_PLAN_SHA,
        'cache_sha256':registration.MODEL_PINS['restored-validation.npz'],
        'checkpoint_sha256':registration.MODEL_PINS['epoch-003.pt'],
        'dataset_lock_sha256':registration.LOCK, 'gallery_identities':50,
        'gallery_photos':150, 'known_queries':44, 'unknown_queries':60,
        'new_matching_methods_computed':False, 'model_loading_or_inference':False,
        'training':False, 'Test_features_or_results_used':False}
    if any(value.get(key) != item for key,item in expected.items()):
        raise ValueError('Mean-reproduction receipt has invalid scope or population')
    return value


def reproduce_mean(rows, vectors, panel):
    """Gate: fail before any alternative matching score is computed."""
    rank = registration.rank_panel(rows, vectors, panel, 3)
    old_retrieval = [row for row in read_csv(OLD_RESULTS/'retrieval.csv')
                     if row['panel']=='main3' and row['registrations']=='3']
    if len(old_retrieval) != 1:
        raise ValueError('Missing original three-photo retrieval row')
    target = old_retrieval[0]
    if (not np.isclose(rank['top1_accuracy'], float(target['top1']), atol=2e-12, rtol=0)
            or not np.isclose(rank['mAP'], float(target['mAP']), atol=2e-12, rtol=0)
            or rank['top1_correct_count'] != 42):
        raise ValueError('Mean baseline retrieval does not reproduce')
    _, policies = registration.score_only_policies(rank, LIMITS)
    old_ops = [row for row in read_csv(OLD_RESULTS/'operating-points.csv')
               if row['panel']=='main3' and row['registrations']=='3']
    for policy in policies:
        matching = [row for row in old_ops if float(row['fpir_limit']) == policy['fpir_limit']]
        if len(matching) != 1:
            raise ValueError('Missing original Mean operating point')
        if any(not np.isclose(float(matching[0][key]), value, atol=2e-12, rtol=0)
               for key,value in policy.items() if key != 'method'):
            raise ValueError('Mean baseline policy or metric does not reproduce')
    saved = [row for row in read_csv(OLD_RESULTS/'per-query.csv')
             if row['panel']=='main3' and row['registrations']=='3']
    checked, maximum_error = 0, 0.
    for policy in policies:
        for position,index in enumerate(panel['query_indices']):
            old = [row for row in saved if int(row['row_index'])==index
                   and float(row['fpir_limit'])==policy['fpir_limit']]
            if len(old) != 1:
                raise ValueError('Saved Mean query coverage differs')
            score = float(rank['top1_scores'][position])
            accepted = score >= policy['score_threshold']
            if (old[0]['predicted_id'] != rank['top1_ids'][position]
                    or (old[0]['accepted']=='True') != accepted):
                raise ValueError('Saved Mean query ID/acceptance differs')
            error = abs(score-float(old[0]['score'])); maximum_error=max(maximum_error,error)
            if error > 2e-12:
                raise ValueError('Saved Mean query cosine differs')
            checked += 1
    return rank, {'passed':True, 'top1':rank['top1_accuracy'], 'mAP':rank['mAP'],
        'operating_points':policies, 'saved_query_decisions_reproduced':checked,
        'maximum_score_error':maximum_error, 'compared_against_original_saved_results':True}


def validate_quality_rows(measurements, rows, panel):
    expected = {index:(label,position+1) for label,indices in panel['ordered_registration_indices'].items()
                for position,index in enumerate(indices)}
    if len(measurements) != len(expected):
        raise ValueError('Quality measurements must cover exactly the fixed registrations')
    found, values = set(), {}
    for item in measurements:
        try:
            index = int(item['row_index']); position=int(item['registration_position'])
            sharpness=float(item['sharpness']); weight=float(item['weight'])
        except (KeyError,TypeError,ValueError,OverflowError) as exc:
            raise ValueError('Invalid quality measurement') from exc
        if (str(index) != str(item['row_index']) or index not in expected or index in found
                or not np.isfinite(sharpness) or sharpness < 0
                or not np.isfinite(weight) or not 0 <= weight <= 1):
            raise ValueError('Invalid/duplicate/non-registration quality row')
        row=rows[index]; label,order=expected[index]
        if (item.get('source_label') != label or position != order
                or any(item.get(key) != row[key] for key in ('relative_path','raw_sha256','pixel_sha256'))):
            raise ValueError('Quality metadata no longer binds the exact registered image')
        found.add(index);values[index]=(sharpness,weight)
    result={}
    for label,indices in panel['ordered_registration_indices'].items():
        sharp=np.array([values[i][0] for i in indices],dtype=np.float64)
        weights=np.array([values[i][1] for i in indices],dtype=np.float64)
        if not np.any(sharp > 0):
            raise ValueError('All-zero quality cannot be replaced with arbitrary weights')
        scaled=sharp/np.max(sharp);expected_weights=scaled/scaled.sum()
        if not np.allclose(weights,expected_weights,atol=1e-12,rtol=0):
            raise ValueError('Quality weights are not objective sharpness/sum3')
        result[label]=weights.tolist()
    return result


def load_quality(directory, rows, panel):
    if directory is None:
        return None, {}, {'available':False, 'reason':'objective registration quality not supplied',
                           'arbitrary_fallback_weights_created':False}
    directory=Path(directory).resolve(strict=True)
    unavailable=directory/'quality-unavailable.json'
    if unavailable.exists() and not (directory/'quality-summary.json').exists():
        record=registration.read_json(unavailable)
        if record.get('available') is not False or record.get('fallback_weights_created') is not False:
            raise ValueError('Invalid explicit quality-unavailable report')
        return None,{str(unavailable):sha256_file(unavailable)},record
    summary_path=directory/'quality-summary.json';rule_path=directory/'quality-rule.json'
    csv_path=directory/'quality-measurements.csv'
    registration.verify_hashes({str(directory/name):digest for name,digest in QUALITY_PINS.items()})
    summary=registration.read_json(summary_path)
    if (summary.get('available') is not True
            or summary.get('original_registration_plan_sha256') != REGISTRATION_PLAN_SHA
            or summary.get('cache_sha256') != registration.MODEL_PINS['restored-validation.npz']
            or summary.get('quality_csv_sha256') != sha256_file(csv_path)
            or summary.get('quality_rule_file_sha256') != sha256_file(rule_path)
            or summary.get('registered_images_measured') != 150 or summary.get('gallery_identities') != 50
            or summary.get('raw_and_representative_pixel_hashes_verified') != 150
            or summary.get('all_original_source_sha256_before_after_identical') is not True
            or summary.get('code_sha256') != sha256_file(ROOT/'scripts/matching_image_quality.py')
            or summary.get('decoder_code_sha256') != sha256_file(ROOT/'dinov2-carrier-baseline/v2_data.py')
            or summary.get('existing_model_geometry_code_sha256') != sha256_file(ROOT/'dinov2-carrier-baseline/dinov2_features.py')):
        raise ValueError('Objective quality provenance is missing or changed')
    weights=validate_quality_rows(read_csv(csv_path),rows,panel)
    pins={str(path):sha256_file(path) for path in (summary_path,rule_path,csv_path)}
    pins.update(summary['source_file_sha256'])
    registration.verify_hashes(pins)
    return weights,pins,{'available':True, 'registration_images':150,
        'objective_measurement':'registration-only interior four-neighbor Laplacian population variance',
        'weight_rule':'variance_i/sum_three_variances', 'query_images_or_labels_used':False,
        'limitation':'sharpness proxy is affected by texture, compression and background; not validated carrier quality',
        'arbitrary_fallback_weights_created':False}


def ranking_from_scores(scores, gallery_ids, query_ids, query_indices, method):
    scores=np.asarray(scores)
    if (np.iscomplexobj(scores) or scores.ndim!=2 or scores.shape!=(len(query_ids),len(gallery_ids))
            or not np.isfinite(scores).all() or np.any(scores < -1) or np.any(scores > 1)
            or len(set(gallery_ids))!=len(gallery_ids) or len(gallery_ids)<2):
        raise ValueError('Invalid ID-level cosine score matrix')
    labels=np.asarray(gallery_ids);identity_order=np.argsort(labels,kind='stable')
    order=identity_order[np.argsort(-scores[:,identity_order],axis=1,kind='stable')]
    ranked=labels[order];known=np.isin(query_ids,labels)
    correct=known & (ranked[:,0]==np.asarray(query_ids))
    ap=np.full(len(query_ids),np.nan,dtype=np.float64)
    for i in np.flatnonzero(known):
        ap[i]=1./(int(np.flatnonzero(ranked[i]==query_ids[i])[0])+1)
    return {'split':'validation','method':method,'scores':scores,'order':order,
        'gallery_ids':list(gallery_ids),'query_ids':list(query_ids),'query_row_indices':list(query_indices),
        'top1_ids':ranked[:,0].tolist(),'top1_scores':scores[np.arange(len(scores)),order[:,0]],
        'is_known':known,'top1_correct':correct,'average_precision':ap,
        'top1_accuracy':float(correct[known].mean()),'mAP':float(ap[known].mean()),
        'known_query_count':int(known.sum()),'unknown_query_count':int((~known).sum()),
        'query_count':len(query_ids),'gallery_identity_count':len(gallery_ids)}


def rank_matching(rows, vectors, panel, method, weights=None):
    if panel != registration.build_panel(rows,'main3'):
        raise ValueError('Matching requires the unchanged main3 metadata panel')
    if method not in METHODS:
        raise ValueError('Unknown matching method')
    values=registration.unit_rows(vectors)
    if len(values)!=len(rows):
        raise ValueError('Validation vector membership differs')
    if method=='mean':
        rank=registration.rank_panel(rows,vectors,panel,3);rank['method']=method
        return rank
    ids=panel['gallery_ids'];query=panel['query_indices'];qs=values[query]
    if method=='max_similarity':
        scores=np.column_stack([np.clip(qs @ values[panel['ordered_registration_indices'][label]].T,-1,1).max(axis=1)
                                for label in ids])
    else:
        if weights is None or set(weights)!=set(ids):
            raise ValueError('Objective quality weights required for every Gallery ID')
        prototypes=[]
        for label in ids:
            w=np.asarray(weights[label],dtype=np.float64)
            if w.shape!=(3,) or not np.isfinite(w).all() or np.any(w<0) or not np.isclose(w.sum(),1,atol=1e-12,rtol=0):
                raise ValueError('Expected three finite nonnegative weights summing to one')
            prototypes.append((values[panel['ordered_registration_indices'][label]]*w[:,None]).sum(axis=0))
        prototypes=registration.unit_rows(prototypes)
        # Shared ranker applies the same final unit-vector cosine convention.
        scores=rank_embeddings(prototypes,ids,qs,[rows[i]['source_label'] for i in query])['scores']
    rank=ranking_from_scores(scores,ids,[rows[i]['source_label'] for i in query],query,method)
    rank['cohort_id']=panel['query_cohort_sha256']
    return rank


def validate_assignment(rows, query_indices, assignments, folds=5):
    assignments=np.asarray(assignments)
    if (assignments.shape!=(len(query_indices),) or assignments.dtype.kind not in 'iu'
            or set(assignments.tolist())!=set(range(folds))):
        raise ValueError('Invalid source-fold assignment')
    groups={}
    for pos,index in enumerate(query_indices):
        group=rows[index]['leakage_group'];value=int(assignments[pos])
        if group in groups and groups[group]!=value:
            raise ValueError('One source group crosses calibration/evaluation folds')
        groups[group]=value
    known=np.array([rows[i]['role']=='query_known' for i in query_indices])
    for fold in range(folds):
        held=assignments==fold;fit=~held
        if any(not np.any(mask & population) for mask in (fit,held) for population in (known,~known)):
            raise ValueError('Each calibration/evaluation fold needs Known and Unknown')
        if {rows[query_indices[i]]['leakage_group'] for i in np.flatnonzero(held)} & {rows[query_indices[i]]['leakage_group'] for i in np.flatnonzero(fit)}:
            raise ValueError('Source overlap across threshold calibration/evaluation')
    return assignments


def make_folds(rows,panel,seeds=CV_SEEDS):
    result={}
    for seed in seeds:
        assignments,protocol=calibration_folds(rows,panel['query_indices'],5,seed)
        validate_assignment(rows,panel['query_indices'],assignments)
        result[str(seed)]={'assignments':assignments.tolist(),'protocol':protocol}
    return result


def verify_study_design(folds):
    if sha256_file(STUDY_DESIGN)!=STUDY_DESIGN_SHA:
        raise ValueError('Score-blind study design SHA changed')
    design=registration.read_json(STUDY_DESIGN)
    if (design.get('new_method_scores_observed_before_design') is not False
            or design.get('baseline_reproduction_sha256')!=BASELINE_RECEIPT_SHA
            or design.get('primary_split_seed')!=42
            or design.get('prespecified_split_sensitivity_seeds')!=[43,44]
            or design.get('primary_operating_point')!=.05
            or design.get('secondary_operating_point')!=.10
            or design.get('new_training_or_model_inference_or_Test_use_allowed') is not False
            or design.get('source_group_CV')!={key:value['protocol'] for key,value in folds.items()}):
        raise ValueError('Prepared source folds or study scope differ from the score-blind design')
    return design


def subset_ranking(ranking,mask):
    mask=np.asarray(mask)
    if mask.dtype!=bool or mask.shape!=ranking['top1_scores'].shape:
        raise ValueError('Expected boolean Query subset')
    return {'split':ranking.get('split'),**{key:np.asarray(ranking[key])[mask]
        for key in ('top1_scores','top1_correct','is_known')}}


def fit_policy(ranking,fit,limit):
    """Only fit Query labels/scores enter threshold selection."""
    if ranking.get('split')!='validation':
        raise ValueError('Threshold fitting accepts Validation only')
    _,policies=registration.score_only_policies(subset_ranking(ranking,fit),(limit,))
    return policies[0]


def error_categories(ranking,accepted):
    known=np.asarray(ranking['is_known']);correct=np.asarray(ranking['top1_correct']);accepted=np.asarray(accepted)
    if accepted.dtype!=bool or accepted.shape!=known.shape:
        raise ValueError('Expected boolean acceptance decisions')
    out=np.empty(len(known),dtype=object)
    out[known & correct & accepted]='known_correct_accept'
    out[known & correct & ~accepted]='known_rank_correct_reject'
    out[known & ~correct & accepted]='known_wrong_id_accept'
    out[known & ~correct & ~accepted]='known_wrong_id_reject'
    out[~known & accepted]='unknown_accept';out[~known & ~accepted]='unknown_reject'
    return out


def metrics_with_errors(ranking,accepted,mask=None):
    if mask is None:
        mask=np.ones(len(accepted),dtype=bool)
    subset=subset_ranking(ranking,mask)
    metrics=accepted_metrics(np.asarray(accepted)[mask],subset['top1_correct'],subset['is_known'])
    counts=Counter(error_categories(ranking,np.asarray(accepted))[mask].tolist())
    metrics.update({name+'_count':counts[name] for name in ERROR_CATEGORIES})
    metrics['known_top1_wrong_count']=counts['known_wrong_id_accept']+counts['known_wrong_id_reject']
    known=np.asarray(ranking['is_known']) & mask
    metrics['top1']=float(np.asarray(ranking['top1_correct'])[known].mean())
    metrics['mAP']=float(np.asarray(ranking['average_precision'])[known].mean())
    return metrics


def paired_changes(mean,alternative,mean_accept,alternative_accept):
    if (mean['query_row_indices']!=alternative['query_row_indices']
            or mean['gallery_ids']!=alternative['gallery_ids']
            or not np.array_equal(mean['is_known'],alternative['is_known'])):
        raise ValueError('Paired matching comparisons require identical Query and Gallery IDs')
    known=mean['is_known'];before=mean_accept & mean['top1_correct'];after=alternative_accept & alternative['top1_correct']
    return {'known_rescued':int(np.count_nonzero(~before & after & known)),
        'known_lost':int(np.count_nonzero(before & ~after & known)),
        'unknown_resolved':int(np.count_nonzero(mean_accept & ~alternative_accept & ~known)),
        'unknown_new':int(np.count_nonzero(~mean_accept & alternative_accept & ~known)),
        'top1_rescued':int(np.count_nonzero(~mean['top1_correct'] & alternative['top1_correct'] & known)),
        'top1_lost':int(np.count_nonzero(mean['top1_correct'] & ~alternative['top1_correct'] & known)),
        'fnir_delta':float(np.count_nonzero(before & known)-np.count_nonzero(after & known))/int(known.sum()),
        'fpir_delta':float(np.count_nonzero(alternative_accept & ~known)-np.count_nonzero(mean_accept & ~known))/int((~known).sum())}


def prepare(baseline_receipt,quality_directory,output):
    destination=output_path(output)
    baseline=verify_baseline_receipt(baseline_receipt)
    rows,vectors,panel,provenance,pins=load_locked_inputs()
    _,reproduction=reproduce_mean(rows,vectors,panel)
    if baseline['query_cohort_sha256']!=panel['query_cohort_sha256']:
        raise ValueError('First reproduced Mean cohort differs')
    weights,quality_pins,quality_status=load_quality(quality_directory,rows,panel)
    pins.update(quality_pins)
    pins[str(Path(baseline_receipt).resolve())]=BASELINE_RECEIPT_SHA
    methods=list(METHODS if weights is not None else METHODS[:2])
    folds=make_folds(rows,panel)
    design=verify_study_design(folds)
    pins[str(STUDY_DESIGN)]=STUDY_DESIGN_SHA
    sources=code_hashes(weights is not None)
    plan={'schema':'matching-fnir-analysis-plan-v1','date_seoul':'2026-11-20',
        'registration_plan_sha256':REGISTRATION_PLAN_SHA,
        'baseline_receipt_path':str(Path(baseline_receipt).resolve()),'baseline_receipt_sha256':BASELINE_RECEIPT_SHA,
        'baseline_reproduction':reproduction,'quality_directory':str(Path(quality_directory).resolve()) if quality_directory else None,
        'quality_status':quality_status,'quality_weights':weights,'methods':methods,
        'panel':panel,'canonical_rows_sha256':registration.digest_json(rows),'input_sha256':pins,'code_sha256':sources,
        'fpir_limits':list(LIMITS),'cv_seeds':list(CV_SEEDS),'cv_primary_seed':42,'cv_sensitivity_seeds':[43,44],
        'source_folds':folds,'threshold_selection':['min_fnir','max_identity_f1','min_fpir','max_score_threshold'],
        'score_blind_study_design_sha256':STUDY_DESIGN_SHA,
        'recommendation_criteria':design['recommendation_criteria'],
        'threshold_candidates':'unique calibration Top1 scores, -1, nextafter(1,+inf)',
        'method_rules':{'mean':'normalize image vectors, arithmetic mean per ID, normalize prototype',
            'max_similarity':'maximum of three image cosines per ID; rank IDs, not individual photos',
            'quality_weighted_mean':'normalize images, sum registration-only sharpness-normalized weights, normalize prototype'},
        'cv_scope':'source-group-disjoint Query threshold calibration only; fixed Gallery retains all50 IDs and shares Known sources',
        'complete_source_independent_pipeline_validation':False,'independent_Test':False,
        'new_model_inference_allowed':False,'new_training_allowed':False,'Test_features_or_results_allowed':False,
        'matching_analysis_image_decoding_allowed':False,
        'source_image_bytes_may_be_hashed_for_integrity_only':True,
        'quality_registration_image_reads_already_completed_separately':weights is not None,
        'selection_interpretation':'Compare FNIR together with actual heldout FPIR; lowering a threshold to raise false accepts is not improvement',
        'consistency_interpretation':'seeds42/43/44 reuse the same Query data, sensitivity to partitioning only, not independent trials'}
    registration.verify_hashes(pins);registration.verify_hashes(sources)
    destination.mkdir(parents=True,exist_ok=False)
    registration.write_json(destination/'analysis-plan.json',plan)
    registration.write_json(destination/'preflight.json',{'baseline_passed_before_alternative_scores':True,
        'counts':panel['counts'],'gallery_photos':150,'quality_status':quality_status,
        'source_folds':folds,'methods':methods,'alternative_matching_scores_computed':False,
        'model_inference_calls':0,'new_training_calls':0,'Test_features_or_results_used':False})
    registration.write_json(destination/'plan-receipt.json',{'analysis_plan_sha256':sha256_file(destination/'analysis-plan.json'),
        'preflight_sha256':sha256_file(destination/'preflight.json'),'analysis_has_not_run':True})
    return {'plan':str(destination/'analysis-plan.json'),'plan_sha256':sha256_file(destination/'analysis-plan.json'),
        'methods':methods,'alternative_matching_scores_computed':False}


def query_records(rows,ranking,accepted,scope,seed,limit,thresholds,assignments=None):
    categories=error_categories(ranking,accepted);columns={label:i for i,label in enumerate(ranking['gallery_ids'])}
    output=[]
    for pos,index in enumerate(ranking['query_row_indices']):
        row=rows[index];known=bool(ranking['is_known'][pos])
        rank=int(np.flatnonzero(ranking['order'][pos]==columns[row['source_label']])[0])+1 if known else None
        output.append({'scope':scope,'cv_seed':seed,'fold':int(assignments[pos]) if assignments is not None else '',
            'method':ranking['method'],'fpir_limit':limit,'row_index':index,
            **{key:row[key] for key in ('source_label','relative_path','leakage_group','role')},
            'predicted_id':ranking['top1_ids'][pos],'score':float(ranking['top1_scores'][pos]),
            'score_threshold':float(thresholds[pos]),'true_rank':rank,
            'average_precision':float(ranking['average_precision'][pos]) if known else None,
            'accepted':bool(accepted[pos]),'correct_accept':bool(accepted[pos] and ranking['top1_correct'][pos]),
            'error_category':categories[pos]})
    return output


def analyze(plan_path,output,expected_plan_sha256):
    destination=output_path(output);started=time.perf_counter();plan_path=Path(plan_path).resolve(strict=True)
    if not isinstance(expected_plan_sha256,str) or len(expected_plan_sha256)!=64 or sha256_file(plan_path)!=expected_plan_sha256:
        raise ValueError('Trusted analysis plan SHA mismatch')
    plan=registration.read_json(plan_path);receipt=registration.read_json(plan_path.parent/'plan-receipt.json')
    if (plan.get('schema')!='matching-fnir-analysis-plan-v1' or plan.get('registration_plan_sha256')!=REGISTRATION_PLAN_SHA
            or plan.get('new_model_inference_allowed') is not False or plan.get('new_training_allowed') is not False
            or plan.get('Test_features_or_results_allowed') is not False or plan.get('cv_seeds')!=list(CV_SEEDS)
            or plan.get('fpir_limits')!=list(LIMITS) or receipt['analysis_plan_sha256']!=expected_plan_sha256
            or sha256_file(plan_path.parent/'preflight.json')!=receipt['preflight_sha256']):
        raise ValueError('Invalid or changed matching analysis protocol')
    registration.verify_hashes(plan['input_sha256']);registration.verify_hashes(plan['code_sha256'])
    verify_baseline_receipt(plan['baseline_receipt_path'])
    rows,vectors,panel,provenance,pins=load_locked_inputs()
    mean,reproduction=reproduce_mean(rows,vectors,panel)
    weights,quality_pins,quality_status=load_quality(plan['quality_directory'],rows,panel)
    pins.update(quality_pins);pins[plan['baseline_receipt_path']]=BASELINE_RECEIPT_SHA
    methods=list(METHODS if weights is not None else METHODS[:2]);folds=make_folds(rows,panel)
    verify_study_design(folds);pins[str(STUDY_DESIGN)]=STUDY_DESIGN_SHA
    if (pins!=plan['input_sha256'] or panel!=plan['panel'] or methods!=plan['methods']
            or weights!=plan['quality_weights'] or quality_status!=plan['quality_status']
            or folds!=plan['source_folds'] or code_hashes(weights is not None)!=plan['code_sha256']
            or registration.digest_json(rows)!=plan['canonical_rows_sha256']):
        raise ValueError('Prepared inputs/methods/weights/cohort/folds no longer match')
    # The first alternative scores are computed only after Mean has reproduced.
    mean['method']='mean';rankings={'mean':mean}
    for method in methods[1:]:rankings[method]=rank_matching(rows,vectors,panel,method,weights)
    retrieval=[];operating=[];sweeps=[];fold_rows=[];queries=[];decisions={};query_count=len(panel['query_indices'])
    for method,ranking in rankings.items():
        retrieval.append({'method':method,'gallery_identities':50,'known_queries':44,'unknown_queries':60,
                          'top1':ranking['top1_accuracy'],'mAP':ranking['mAP']})
        sweep,policies=registration.score_only_policies(ranking,LIMITS)
        sweeps.extend({'method':method,**value} for value in sweep)
        for policy in policies:
            limit=policy['fpir_limit'];accepted=ranking['top1_scores']>=policy['score_threshold']
            decisions['development','',method,limit]=accepted
            operating.append({'scope':'development','cv_seed':'','method':method,'fpir_limit':limit,
                'score_threshold':policy['score_threshold'],'deployment_single_threshold':True,
                **metrics_with_errors(ranking,accepted)})
            queries.extend(query_records(rows,ranking,accepted,'development','',limit,
                np.full(query_count,policy['score_threshold'])))
        for seed in CV_SEEDS:
            assignments=np.asarray(folds[str(seed)]['assignments'])
            validate_assignment(rows,panel['query_indices'],assignments)
            for limit in LIMITS:
                accepted=np.zeros(query_count,dtype=bool);thresholds=np.full(query_count,np.nan)
                for fold in range(5):
                    held=assignments==fold;fit=~held;policy=fit_policy(ranking,fit,limit)
                    threshold=policy['score_threshold'];thresholds[held]=threshold
                    accepted[held]=ranking['top1_scores'][held]>=threshold
                    fold_rows.append({'cv_seed':seed,'fold':fold,'method':method,'fpir_limit':limit,
                        'score_threshold':threshold,'fit_known_queries':policy['known_query_count'],
                        'fit_unknown_queries':policy['unknown_query_count'],
                        'maximum_unknown_accept_count':policy['maximum_unknown_accept_count'],
                        'fit_unknown_accepted':policy['unknown_accepted'],'fit_fpir':policy['fpir'],
                        'fit_fnir':policy['fnir'],'fit_f1':policy['f1'],
                        'query_source_group_overlap':0,**metrics_with_errors(ranking,accepted,held)})
                if not np.isfinite(thresholds).all():raise ValueError('OOF coverage incomplete')
                decisions['oof',seed,method,limit]=accepted
                operating.append({'scope':'oof','cv_seed':seed,'method':method,'fpir_limit':limit,
                    'score_threshold':None,'deployment_single_threshold':False,
                    **metrics_with_errors(ranking,accepted)})
                queries.extend(query_records(rows,ranking,accepted,'oof',seed,limit,thresholds,assignments))
    paired=[]
    for scope,seed in [('development','')]+[('oof',seed) for seed in CV_SEEDS]:
        for method in methods[1:]:
            for limit in LIMITS:
                paired.append({'scope':scope,'cv_seed':seed,'reference_method':'mean','method':method,
                    'fpir_limit':limit,**paired_changes(rankings['mean'],rankings[method],
                        decisions[scope,seed,'mean',limit],decisions[scope,seed,method,limit])})
    registration.verify_hashes(plan['input_sha256']);registration.verify_hashes(plan['code_sha256'])
    if sha256_file(plan_path)!=expected_plan_sha256:raise ValueError('Plan changed during analysis')
    destination.mkdir(parents=True,exist_ok=False)
    for filename,values in [('retrieval.csv',retrieval),('operating-points.csv',operating),
            ('threshold-sweep.csv',sweeps),('fold-results.csv',fold_rows),('query-results.csv',queries),
            ('paired-changes.csv',paired)]:registration.write_csv(destination/filename,values)
    context={'schema':'matching-fnir-analysis-context-v1','plan_sha256':expected_plan_sha256,
        'input_sha256':plan['input_sha256'],'code_sha256':plan['code_sha256'],'quality_status':quality_status,
        'baseline_reproduction':reproduction,'saved_validation_vectors':provenance,
        'same_Gallery50_IDs_and_Query104_for_all_methods_and_folds':True,
        'source_query_folds':folds,'primary_cv_seed':42,'sensitivity_cv_seeds':[43,44],
        'fixed_Gallery_source_independent':False,'query_threshold_CV_is_not_independent_model_Test':True,
        'new_model_inference_calls':0,'training_calls':0,'embedding_generation_calls':0,
        'matching_analysis_image_decoding_calls':0,
        'registration_image_bytes_hashed_for_integrity_only':quality_status.get('available') is True,
        'quality_registration_image_decodes_completed_separately':quality_status.get('available') is True,
        'Test_features_or_results_used':False,'existing_service_thresholds_modified':False,
        'inputs_code_before_after_unchanged':True,'numpy_version':np.__version__,
        'wall_seconds':time.perf_counter()-started}
    registration.write_json(destination/'context.json',context)
    summary={'schema':'matching-fnir-summary-v1','complete':True,'methods':methods,'quality_status':quality_status,
        'plan_sha256':expected_plan_sha256,'retrieval':retrieval,'operating_points':operating,
        'primary_source_group_CV_seed':42,'primary_fpir_limit':.05,
        'heldout_FPIR_targets_are_measurements_not_guarantees':True,
        'independent_Test_completed':False,'production_recommended':False,
        'model_inference_calls':0,'training_calls':0,'Test_features_or_results_used':False,
        'artifact_sha256':{p.name:sha256_file(p) for p in sorted(destination.iterdir()) if p.is_file()}}
    registration.write_json(destination/'summary.json',summary)
    return {'results':str(destination),'summary_sha256':sha256_file(destination/'summary.json'),
            'methods':methods,'operating_points':len(operating),'fold_results':len(fold_rows),
            'query_decisions':len(queries),'complete':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--baseline-receipt',type=Path,required=True)
    p.add_argument('--quality-directory',type=Path);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('analyze');p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--expected-plan-sha256',required=True);p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    value=prepare(args.baseline_receipt,args.quality_directory,args.output) if args.command=='prepare' else analyze(args.plan,args.output,args.expected_plan_sha256)
    print(json.dumps(value,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
