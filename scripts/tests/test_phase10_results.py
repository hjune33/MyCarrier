"""Synthetic frozen-Test result tests; never reads real images or embeddings."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'phase10_results.py'
spec = importlib.util.spec_from_file_location('phase10_results', SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
from phase10_protocol import build_test_overlays, threshold_spec


def example():
    membership = [('A','gallery','g'), ('B','gallery','g'),
                  ('A','query_known','a1'), ('A','query_known','a2'), ('A','query_known','a3'),
                  ('B','query_known','b1'), ('B','query_known','b2'), ('B','query_known','b3'),
                  ('C','query_unknown','c1'), ('C','query_unknown','c2'),
                  ('D','query_unknown','d1'), ('D','query_unknown','d2')]
    rows = []
    for i, (label, role, view) in enumerate(membership):
        rows.append({'partition':'test','source_label':label,'role':role,
                     'relative_path':f'{label}/session01/{view}.png',
                     'raw_sha256':f'{i + 1:064x}','pixel_sha256':f'{i + 100:064x}',
                     'view_group':f'{label}-{view}','leakage_group':label})
    vectors = np.random.default_rng(104).normal(size=(len(rows), 6)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    protocol = {'dataset_lock_sha256':mod.LOCK_SHA,'model_checkpoint_sha256':mod.CHECKPOINT_SHA,
                'test_rows_sha256':mod.json_digest(rows),
                'model':{'family':'last2','seed':42,'epoch':3,'checkpoint_sha256':mod.CHECKPOINT_SHA},
                'gallery_protocols':build_test_overlays(rows,fixed_counts=False),
                'thresholds':threshold_spec()}
    return rows, vectors, protocol


def test_evaluate_is_fully_serializable_fixed_and_nonmutating():
    rows, vectors, protocol = example()
    before_rows, before_protocol, before_vectors = copy.deepcopy(rows), copy.deepcopy(protocol), vectors.copy()
    result = mod.evaluate(rows, vectors, protocol)
    assert len(result['metrics']) == 6
    assert len(result['paired_comparisons']) == 2
    assert result['thresholds_fitted_on_test'] is False
    assert result['model_training_or_inference_in_this_evaluator'] is False
    assert result['evaluation_protocol_sha256'] == mod.json_digest(protocol)
    assert all(row['method'] == 'score_only' for row in result['metrics'])
    assert result['rankings'][0]['comparison_role'] == 'context_only'
    assert result['rankings'][1]['known_query_count'] == result['rankings'][2]['known_query_count'] == 4
    assert all(v['independent_fixed_threshold_counts_verified'] for v in result['verification'].values())
    json.dumps(result, allow_nan=False)
    assert rows == before_rows and protocol == before_protocol
    np.testing.assert_array_equal(vectors, before_vectors)
    assert mod.verify_results(rows,vectors,protocol,result)['model_inference_calls'] == 0


def test_exact_identity_ties_use_lexical_order_and_ap_excludes_unknown():
    rows, vectors, protocol = example()
    vectors = np.ones_like(vectors) / np.sqrt(vectors.shape[1])
    result = mod.evaluate(rows,vectors,protocol)
    assert all(r['predicted_id'] == 'A' for r in result['predictions'])
    for row in result['rankings']:
        assert row['top1'] == .5
        assert row['mAP'] == .75
    assert all(r['average_precision'] is None for r in result['predictions'] if not r['is_known'])


def test_mean_prototype_averages_unit_images_then_renormalizes():
    rows, vectors, protocol = example()
    vectors = np.zeros_like(vectors)
    vectors[:,0] = 1.
    vectors[1] = np.array([0.,1.,0.,0.,0.,0.])
    vectors[2] = np.array([0.,0.,1.,0.,0.,0.])
    vectors[5] = np.array([0.,1.,0.,0.,0.,0.])
    result = mod.evaluate(rows,vectors,protocol)
    multi = result['similarities']['reduced_mean2']
    single = result['similarities']['reduced_single']
    assert multi['query_row_indices'] == single['query_row_indices']
    assert multi['gallery_ids'] == ['A','B']
    assert multi['scores'][0][0] == pytest.approx(1 / np.sqrt(2))
    assert single['scores'][0][0] == 1.


def test_wrong_known_is_both_fp_fn_and_unknown_never_tp():
    ranking={'is_known':np.array([True,True,False,False]),
             'top1_correct':np.array([True,False,False,False])}
    metric=mod.manual_metrics(ranking,np.array([True,True,True,False]))
    assert (metric['tp'],metric['fp'],metric['fn'],metric['tn']) == (1,2,1,1)
    assert metric['f1'] == .4 and metric['fpir'] == metric['fnir'] == .5
    assert metric['known_misidentified'] == 1


@pytest.mark.parametrize('field', ['threshold','target','margin','method','policy_count',
                                  'overlay_queries','overlay_cohort','model','seed_bool','lock','row_pin'])
def test_protocol_or_threshold_tampering_rejected(field):
    rows,vectors,p=example()
    if field=='threshold':p['thresholds']['reduced_mean2'][0]['score_threshold']-=.01
    elif field=='target':p['thresholds']['reduced_single'][0]['fpir_target']=.2
    elif field=='margin':p['thresholds']['reduced_single'][0]['margin_threshold']=.1
    elif field=='method':p['thresholds']['reduced_single'][0]['method']='score_and_margin'
    elif field=='policy_count':p['thresholds']['reduced_mean2'].pop()
    elif field=='overlay_queries':p['gallery_protocols']['reduced_mean2']['query_indices'].pop()
    elif field=='overlay_cohort':p['gallery_protocols']['reduced_mean2']['cohort_id']='0'*64
    elif field=='model':p['model']['epoch']=5
    elif field=='seed_bool':p['model']['seed']=True
    elif field=='lock':p['dataset_lock_sha256']='0'*64
    else:p['test_rows_sha256']='0'*64
    with pytest.raises(ValueError):mod.evaluate(rows,vectors,p)


@pytest.mark.parametrize('field',['validation','missing_partition','changed_row','duplicate_raw'])
def test_explicit_test_and_canonical_metadata_required(field):
    rows,vectors,p=example()
    if field=='validation':rows[-1]['partition']='validation'
    elif field=='missing_partition':rows[-1].pop('partition')
    elif field=='changed_row':rows[-1]['source_label']='Z'
    else:rows[-1]['raw_sha256']=rows[-2]['raw_sha256'];p['test_rows_sha256']=mod.json_digest(rows)
    with pytest.raises(ValueError):mod.evaluate(rows,vectors,p)


@pytest.mark.parametrize('field',['nan','inf','complex','integer','zero','unnormalized','wrong_count','wrong_dims'])
def test_bad_vectors_rejected(field):
    rows,vectors,p=example()
    if field=='nan':vectors[0,0]=np.nan
    elif field=='inf':vectors[0,0]=np.inf
    elif field=='complex':vectors=vectors.astype(complex)
    elif field=='integer':vectors=vectors.astype(int)
    elif field=='zero':vectors[0]=0
    elif field=='unnormalized':vectors[0]*=2
    elif field=='wrong_count':vectors=vectors[:-1]
    else:vectors=vectors[:,0]
    with pytest.raises(ValueError):mod.evaluate(rows,vectors,p)


def test_real_calibration_functions_cannot_be_called(monkeypatch):
    import retrieval_metrics
    def forbidden(*args,**kwargs):
        raise AssertionError('Test calibration is forbidden')
    monkeypatch.setattr(retrieval_metrics,'select_validation_threshold',forbidden)
    rows,vectors,p=example()
    result=mod.evaluate(rows,vectors,p)
    assert len(result['metrics']) == 6


def test_paired_known_and_unknown_transitions_count_both_directions():
    rows,vectors,p=example()
    r=mod.rank_mode(rows,vectors,p['gallery_protocols']['reduced_single'])
    right=copy.deepcopy(r)
    r['is_known']=right['is_known']=np.array([True,True,True,True,False,False,False,False])
    r['top1_correct']=np.array([True,False,True,False,False,False,False,False])
    right['top1_correct']=np.array([False,True,True,False,False,False,False,False])
    left=np.array([True,True,True,False,True,False,True,False])
    second=np.array([True,True,True,False,False,True,True,False])
    result=mod._paired(rows,r,left,right,second)
    assert result['known_rescued_by_mean2'] == result['known_lost_by_mean2'] == 1
    assert result['unknown_rescued_by_mean2'] == result['unknown_newly_accepted_by_mean2'] == 1
    assert result['known_correct_accept_count_delta'] == result['unknown_accept_count_delta'] == 0
    assert result['fnir_delta_mean2_minus_single'] == result['fpir_delta_mean2_minus_single'] == 0
    right['query_row_indices'].reverse()
    with pytest.raises(ValueError):mod._paired(rows,r,left,right,second)


def test_unknown_micro_macro_and_concentration_cover_all_unknowns():
    rows,vectors,p=example()
    result=mod.evaluate(rows,vectors,p)
    for row in result['unknown_analysis']:
        assert row['unknown_queries'] == 4 and row['unknown_proxy_ids'] == row['unknown_source_groups'] == 2
        assert sum(r['queries'] for r in row['per_proxy_id']) == 4
        assert sum(r['accepted'] for r in row['per_proxy_id']) == row['unknown_accepted']
        if row['unknown_accepted']:
            assert sum(r['accepted_share'] for r in row['accepted_gallery_concentration']) == pytest.approx(1.)


@pytest.mark.parametrize('field',['metric','prediction','similarity','verification','paired'])
def test_saved_result_tampering_rejected(field):
    rows,vectors,p=example();result=mod.evaluate(rows,vectors,p)
    if field=='metric':result['metrics'][0]['fnir']+=.01
    elif field=='prediction':result['predictions'][0]['predicted_id']='Z'
    elif field=='similarity':result['similarities']['reduced_single']['scores'][0][0]+=.01
    elif field=='verification':result['verification']['reduced_single']['query_count']+=1
    else:result['paired_comparisons'][0]['unknown_accept_count_delta']+=1
    with pytest.raises(ValueError):mod.verify_results(rows,vectors,p,result)


def test_numeric_ranking_audit_detects_wrong_ap_and_identity():
    rows,vectors,p=example();overlay=p['gallery_protocols']['reduced_single']
    ranking=mod.rank_mode(rows,vectors,overlay)
    ranking['average_precision'][0]=-.1
    with pytest.raises(ValueError):mod.audit_ranking(rows,vectors,overlay,ranking)
    ranking=mod.rank_mode(rows,vectors,overlay);ranking['top1_ids'][0]='Z'
    with pytest.raises(ValueError):mod.audit_ranking(rows,vectors,overlay,ranking)
