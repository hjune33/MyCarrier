"""Synthetic Phase 8 rejection/Gallery/OOF tests; no image/model execution."""
import copy
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'phase8_open_set.py'
spec = importlib.util.spec_from_file_location('phase8_open_set', SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def row(label, role, view, group=None):
    return dict(partition='validation', role=role, source_label=label,
                relative_path=f'{label}/session01/{view}.png',
                raw_sha256=hashlib.sha256(f'raw-{label}-{view}'.encode()).hexdigest(),
                pixel_sha256=hashlib.sha256(f'pixel-{label}-{view}'.encode()).hexdigest(),
                view_group=f'{label}-{view}', leakage_group=group or label)


def example_rows():
    return [row('A','gallery','g'),row('B','gallery','g'),
            row('A','query_known','a1'),row('A','query_known','a2'),row('A','query_known','a3'),
            row('B','query_known','b1'),row('B','query_known','b2'),
            row('C','query_unknown','c1'),row('C','query_unknown','c2'),row('D','query_unknown','d1')]


def example_ranking():
    return dict(split='validation',top1_scores=np.array([.9,.7,.95,.8]),
                margins=np.array([.3,.2,.01,.01]),
                top1_correct=np.array([True,True,False,False]),
                is_known=np.array([True,True,False,False]),
                top1_accuracy=1.,mAP=1.,known_query_count=2,unknown_query_count=2,gallery_identity_count=2)


def test_score_margin_can_reject_ambiguous_unknown_without_rejecting_known():
    grid = mod.decision_grid(example_ranking())
    score = mod.constrained_policy(grid,0.,True)
    margin = mod.constrained_policy(grid,0.,False)
    assert score['fnir'] == 1.0
    assert margin['fnir'] == 0.0
    assert margin['fpir'] == 0.0
    assert margin['margin_threshold'] == .2
    assert margin['score_threshold'] == .7


def test_every_grid_count_matches_independent_boolean_acceptance():
    ranking = example_ranking()
    ranking['top1_correct'][1] = False  # Accepted wrong Known is both FP and FN.
    grid = mod.decision_grid(ranking)
    for i,t in enumerate(grid['score_thresholds']):
        for j,d in enumerate(grid['margin_thresholds']):
            accepted=(ranking['top1_scores']>=t)&(ranking['margins']>=d)
            expected=mod.accepted_metrics(accepted,ranking['top1_correct'],ranking['is_known'])
            actual=mod._grid_row(grid,i,j)
            assert all(actual[key]==value for key,value in expected.items())


def test_grid_selector_matches_bruteforce_defined_ties():
    grid=mod.decision_grid(example_ranking())
    for maximum in range(3):
        candidates=[mod._grid_row(grid,i,j) for i,j in itertools.product(range(len(grid['score_thresholds'])),range(len(grid['margin_thresholds']))) if grid['unknown_accepted'][i,j]<=maximum]
        best=max(candidates,key=lambda r:(-r['fnir'],r['f1'],-r['fpir'],r['score_threshold'],r['margin_threshold']))
        i,j=mod._best_grid_index(grid,maximum)
        assert mod._grid_row(grid,i,j)==best


def test_allowed_count_exact_decimal_boundary():
    assert mod.allowed_unknown_count(.05,60)==3
    assert mod.allowed_unknown_count(.10,60)==6
    assert mod.allowed_unknown_count(.05,48)==2
    assert mod.allowed_unknown_count(.04999999999999999,60)==2
    assert mod.allowed_unknown_count(.1,30)==3
    assert mod.allowed_unknown_count(1.,60)==60


@pytest.mark.parametrize('value',[-.1,1.1,np.nan,np.inf,True])
def test_bad_constraints_rejected(value):
    with pytest.raises(ValueError):mod.allowed_unknown_count(value,60)


def test_explicit_test_or_missing_validation_marker_rejected():
    for marker in ('test',None):
        ranking=example_ranking();ranking['split']=marker
        with pytest.raises(ValueError):mod.decision_grid(ranking)
    for key,value in [('top1_scores',np.array([np.nan,.7,.95,.8])),('margins',np.array([-.1,.2,.01,.01]))]:
        ranking=example_ranking();ranking[key]=value
        with pytest.raises(ValueError):mod.decision_grid(ranking)


def test_wrong_known_counts_twice_and_unknown_not_true_positive():
    r=mod.accepted_metrics(np.array([True,True,True,False]),np.array([True,False,False,False]),np.array([True,True,False,False]))
    assert (r['tp'],r['fp'],r['fn'],r['tn'])==(1,2,1,1)
    assert r['f1']==.4 and r['fpir']==.5 and r['fnir']==.5
    with pytest.raises(ValueError):mod.accepted_metrics(np.ones(2,dtype=bool),np.ones(2,dtype=bool),np.array([True,False]))


def test_gallery_overlay_is_score_free_and_matched_without_mutating_lock():
    rows=example_rows();before=copy.deepcopy(rows)
    single=mod.gallery_protocol(rows)
    reduced=mod.gallery_protocol(rows,'reduced_single')
    multi=mod.gallery_protocol(rows,'reduced_mean2')
    assert rows==before
    assert single['counts']['known_queries']==5
    assert reduced['counts']['known_queries']==3
    assert reduced['query_indices']==multi['query_indices']
    assert reduced['cohort_id']==multi['cohort_id']!=single['cohort_id']
    assert multi['counts']['gallery_images']==4
    for i in multi['promoted_indices']:
        peers=[j for j,r in enumerate(rows) if r['role']=='query_known' and r['source_label']==rows[i]['source_label']]
        assert rows[i]['raw_sha256']==min(rows[j]['raw_sha256'] for j in peers)
    assert not set(multi['gallery_indices'])&set(multi['query_indices'])


def test_promoted_repeated_view_group_excluded_from_queries():
    rows=example_rows()
    promoted=mod.gallery_protocol(rows,'reduced_mean2')['promoted_indices'][0]
    peer=next(i for i,r in enumerate(rows) if r['role']=='query_known' and r['source_label']==rows[promoted]['source_label'] and i!=promoted)
    rows[peer]['view_group']=rows[promoted]['view_group']
    p=mod.gallery_protocol(rows,'reduced_mean2')
    assert promoted in p['excluded_query_indices'] and peer in p['excluded_query_indices']


def test_gallery_query_raw_pixel_view_leakage_rejected():
    for key in ('raw_sha256','pixel_sha256','view_group'):
        rows=example_rows();rows[2][key]=rows[0][key]
        with pytest.raises(ValueError):mod.gallery_protocol(rows)
    rows=example_rows();rows[-1]['partition']='test'
    with pytest.raises(ValueError):mod.gallery_protocol(rows)


def test_single_ranking_matches_shared_and_margin_uses_distinct_identities():
    rows=example_rows();values=np.random.default_rng(0).normal(size=(len(rows),6));values/=np.linalg.norm(values,axis=1,keepdims=True)
    p=mod.gallery_protocol(rows);r=mod.rank_protocol(rows,values,p)
    direct=mod.rank_embeddings(values[p['gallery_indices']],['A','B'],values[p['query_indices']],[rows[i]['source_label'] for i in p['query_indices']])
    np.testing.assert_array_equal(r['top1_scores'],direct['top1_scores'])
    assert np.all(r['margins']>=0)
    multi=mod.rank_protocol(rows,values,mod.gallery_protocol(rows,'reduced_mean2'))
    assert multi['scores'].shape==(6,2)  # Four photos but two ID prototypes.
    changed=copy.deepcopy(p);changed['query_indices']=changed['query_indices'][:-1]
    with pytest.raises(ValueError):mod.rank_protocol(rows,values,changed)


def test_tie_ranking_is_identity_lexical_and_margin_zero():
    rows=example_rows();values=np.ones((len(rows),3))/np.sqrt(3)
    ranking=mod.rank_protocol(rows,values,mod.gallery_protocol(rows))
    assert set(ranking['top1_ids'])=={'A'}
    np.testing.assert_array_equal(ranking['margins'],0.)


def test_vector_loader_requires_pinned_exact_rows_and_sha(tmp_path):
    rows=example_rows();path=tmp_path/'vectors.npz'
    values=np.ones((len(rows),4),dtype=np.float32)/2
    np.savez(path,validation=values,rows_json=np.asarray(json.dumps(rows)),dataset_lock_sha256=np.asarray(mod.LOCK),checkpoint_sha256=np.asarray('a'*64))
    loaded,provenance=mod.load_validation_vectors(path,rows,mod.sha256_file(path),'a'*64)
    np.testing.assert_array_equal(loaded,values)
    assert provenance['validation_images']==len(rows)
    with pytest.raises(ValueError):mod.load_validation_vectors(path,list(reversed(rows)))
    with pytest.raises(ValueError):mod.load_validation_vectors(path,rows,'0'*64)
    with pytest.raises(ValueError):mod.load_validation_vectors(path,rows,expected_checkpoint_sha256='b'*64)


def test_zero_or_malformed_vectors_rejected(tmp_path):
    rows=example_rows();path=tmp_path/'bad.npz'
    np.savez(path,validation=np.zeros((len(rows),3)),rows_json=np.asarray(json.dumps(rows)),dataset_lock_sha256=np.asarray(mod.LOCK),checkpoint_sha256=np.asarray('a'*64))
    with pytest.raises(ValueError):mod.load_validation_vectors(path,rows)


def test_analysis_nesting_score_margin_constraint_not_worse_in_sample():
    r=mod.analyze_ranking(example_ranking(),limits=(0.,.5))
    assert r['exact_score_margin_candidate_count']>len(r['score_sweep'])
    for score,margin in zip(r['constrained_score'],r['constrained_score_margin']):
        assert margin['fnir']<=score['fnir']
        assert margin['unknown_accepted']<=margin['maximum_unknown_accept_count']


def test_grouped_oof_deterministic_and_no_group_crosses_fold():
    rows=example_rows();protocol=mod.gallery_protocol(rows)
    assignments,record=mod.calibration_folds(rows,protocol['query_indices'],folds=2)
    again,_=mod.calibration_folds(rows,protocol['query_indices'],folds=2)
    np.testing.assert_array_equal(assignments,again)
    for group in {r['leakage_group'] for r in rows}:
        assigned={assignments[p] for p,i in enumerate(protocol['query_indices']) if rows[i]['leakage_group']==group}
        assert len(assigned)<=1
    assert all(r['known_queries']>0 and r['unknown_queries']>0 for r in record['fold_counts'])
    values=np.random.default_rng(3).normal(size=(len(rows),7));values/=np.linalg.norm(values,axis=1,keepdims=True)
    ranking=mod.rank_protocol(rows,values,protocol)
    oof=mod.oof_calibration(rows,ranking,folds=2)
    assert len(oof['aggregate'])==4
    assert len(oof['fold_results'])==8
    assert all(r['query_count']==8 for r in oof['aggregate'])
    assert all(r['calibration_unknown_accepted']<=r['calibration_maximum_unknown_count'] for r in oof['fold_results'])
    assert oof['test_used'] is False
