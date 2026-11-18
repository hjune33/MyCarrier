"""Synthetic Unknown summaries: no model, image or Test input is loaded."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'phase9_unknown_analysis.py'
spec = importlib.util.spec_from_file_location('phase9_unknown_analysis', SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def row(label, role, name, group=None):
    return {'partition': 'validation', 'role': role, 'source_label': label,
            'relative_path': f'{label}/{name}.png',
            'raw_sha256': hashlib.sha256(f'raw:{label}:{name}'.encode()).hexdigest(),
            'pixel_sha256': hashlib.sha256(f'pixel:{label}:{name}'.encode()).hexdigest(),
            'view_group': f'{label}:{name}', 'leakage_group': group or label}


def example():
    rows = [row('A', 'gallery', 'g'), row('B', 'gallery', 'g'),
            row('A', 'query_known', 'q'), row('B', 'query_known', 'q'),
            row('C', 'query_unknown', 'q1', 'CD'), row('C', 'query_unknown', 'q2', 'CD'),
            row('C', 'query_unknown', 'q3', 'CD'), row('D', 'query_unknown', 'q1', 'CD'),
            row('E', 'query_unknown', 'q1'), row('E', 'query_unknown', 'q2')]
    indices = list(range(2, len(rows)))
    ranking = {'split': 'validation', 'query_row_indices': indices,
               'cohort_id': mod._cohort_digest(rows, indices),
               'query_ids': [rows[i]['source_label'] for i in indices],
               'gallery_ids': ['A', 'B'], 'top1_ids': ['A', 'B', 'A', 'A', 'A', 'B', 'B', 'A'],
               'top1_scores': np.array([.9, .8, .85, .7, .5, .75, .6, .4]),
               'top1_correct': np.array([True, True, False, False, False, False, False, False]),
               'is_known': np.array([True, True, False, False, False, False, False, False]),
               'query_count': 8, 'known_query_count': 2, 'unknown_query_count': 6,
               'gallery_identity_count': 2}
    accepted = np.array([True, True, True, False, False, True, False, False])
    return rows, ranking, accepted


def test_micro_macro_and_connected_group_rates_are_distinct():
    rows, ranking, accepted = example()
    result = mod.summarize_unknowns(rows, ranking, accepted)
    summary = result['summary']
    assert summary['unknown_query_count'] == 6
    assert summary['unknown_proxy_identity_count'] == 3
    assert summary['unknown_leakage_group_count'] == 2
    assert summary['micro_fpir'] == pytest.approx(2 / 6)
    assert summary['macro_identity_fpir'] == pytest.approx((1 / 3 + 1 + 0) / 3)
    assert summary['macro_leakage_group_fpir'] == .25
    assert summary['proxy_identities_any_accepted'] == 2
    assert summary['leakage_groups_any_accepted_fraction'] == .5
    per_id = {r['source_label']: r for r in result['per_identity']}
    assert per_id['C']['unknown_accepted'] == 1 and per_id['C']['unknown_queries'] == 3
    group = result['per_leakage_group'][0]
    assert group['leakage_group'] == 'CD' and group['proxy_identity_count'] == 2
    assert summary['maximum_accepted_gallery_share'] == .5
    assert len(result['query_records']) == 6
    assert result['test_used'] is False and result['model_or_media_reads'] == 0
    assert any('not verified physical' in warning for warning in result['warnings'])
    json.dumps(result, allow_nan=False)


def test_score_quantiles_and_prediction_concentration_are_unknown_only():
    rows, ranking, accepted = example()
    result = mod.summarize_unknowns(rows, ranking, accepted)
    distribution = result['score_distribution']
    assert distribution['all_unknown']['count'] == 6
    assert distribution['all_unknown']['maximum'] == .85
    assert distribution['accepted_unknown']['minimum'] == .75
    assert distribution['accepted_unknown']['median'] == .8
    predicted = {r['predicted_gallery_id']: r for r in result['predicted_gallery_concentration']}
    assert predicted['A']['unknown_predictions'] == 4
    assert predicted['B']['unknown_predictions'] == 2
    assert predicted['A']['accepted_unknowns'] == predicted['B']['accepted_unknowns'] == 1


def test_zero_acceptance_uses_null_empty_distribution_and_concentration():
    rows, ranking, accepted = example()
    result = mod.summarize_unknowns(rows, ranking, np.zeros_like(accepted))
    assert result['summary']['micro_fpir'] == 0
    assert result['summary']['maximum_accepted_gallery_share'] is None
    assert result['score_distribution']['accepted_unknown']['count'] == 0
    assert result['score_distribution']['accepted_unknown']['median'] is None
    assert all(r['accepted_unknown_share'] is None for r in result['predicted_gallery_concentration'])
    json.dumps(result, allow_nan=False)


def test_wilson_interval_boundaries_and_reference_value():
    zero = mod.wilson_interval(0, 60)
    all_accepted = mod.wilson_interval(60, 60)
    middle = mod.wilson_interval(30, 60)
    assert zero['lower'] == pytest.approx(0, abs=1e-15)
    assert zero['upper'] == pytest.approx(.06017185214208986)
    assert all_accepted['upper'] == pytest.approx(1.)
    assert all_accepted['lower'] == pytest.approx(1 - zero['upper'])
    assert middle['lower'] == pytest.approx(1 - middle['upper'])
    assert middle['independent_coverage_claimed'] is False


@pytest.mark.parametrize('accepted,population', [(-1, 60), (61, 60), (0, 0),
                                                (True, 60), (0, False), (1.5, 60),
                                                (np.nan, 60), (1, 60.)])
def test_wilson_bad_event_counts_rejected(accepted, population):
    with pytest.raises(ValueError):
        mod.wilson_interval(accepted, population)


def test_paired_transitions_track_rescued_and_introduced_accepts():
    rows, ranking, left = example()
    right_ranking = copy.deepcopy(ranking)
    right_ranking['top1_ids'][2] = 'B'
    right_ranking['top1_scores'][2] += .02
    right = left.copy()
    right[5] = False
    right[6] = True
    result = mod.paired_unknown_transitions(rows, ranking, left, right_ranking, right)
    summary = result['summary']
    assert summary['unknown_queries'] == 6
    assert summary['both_accepted'] == 1
    assert summary['both_rejected'] == 3
    assert summary['left_accepted_right_rejected'] == summary['left_rejected_right_accepted'] == 1
    assert summary['left_unknown_accepted'] == summary['right_unknown_accepted'] == 2
    assert summary['fpir_delta_right_minus_left'] == 0
    assert summary['predicted_gallery_identity_changed'] == 1
    assert result['unknown_score_delta_distribution']['maximum'] == pytest.approx(.02)
    by_id = {r['source_label']: r for r in result['per_identity']}
    assert by_id['D']['left_accepted_right_rejected'] == 1
    assert by_id['E']['left_rejected_right_accepted'] == 1
    json.dumps(result, allow_nan=False)


def test_paired_mismatched_query_order_rejected_even_if_digest_rebound():
    rows, ranking, accepted = example()
    right = copy.deepcopy(ranking)
    permutation = [1, 0, 2, 3, 4, 5, 6, 7]
    right['query_row_indices'] = [ranking['query_row_indices'][i] for i in permutation]
    right['cohort_id'] = mod._cohort_digest(rows, right['query_row_indices'])
    for key in ('query_ids', 'top1_ids', 'top1_scores', 'top1_correct', 'is_known'):
        value = ranking[key]
        right[key] = [value[i] for i in permutation] if isinstance(value, list) else value[permutation]
    with pytest.raises(ValueError, match='identical ordered'):
        mod.paired_unknown_transitions(rows, ranking, accepted, right, accepted[permutation])


@pytest.mark.parametrize('kind', ['split_test', 'split_missing', 'row_test', 'cohort',
                                 'duplicate_query', 'gallery_as_query', 'out_of_range',
                                 'bool_index', 'query_label', 'prediction', 'known', 'correct',
                                 'counts', 'nan', 'complex', 'outside_cosine', 'raw_duplicate',
                                 'bad_hash', 'missing_group'])
def test_bad_metadata_and_ranking_binding_rejected(kind):
    rows, ranking, accepted = example()
    if kind == 'split_test': ranking['split'] = 'test'
    elif kind == 'split_missing': ranking.pop('split')
    elif kind == 'row_test': rows[-1]['partition'] = 'test'
    elif kind == 'cohort': ranking['cohort_id'] = '0' * 64
    elif kind == 'duplicate_query': ranking['query_row_indices'][0] = ranking['query_row_indices'][1]
    elif kind == 'gallery_as_query': ranking['query_row_indices'][0] = 0
    elif kind == 'out_of_range': ranking['query_row_indices'][0] = len(rows)
    elif kind == 'bool_index': ranking['query_row_indices'][0] = True
    elif kind == 'query_label': ranking['query_ids'][-1] = 'C'
    elif kind == 'prediction': ranking['top1_ids'][-1] = 'unknown'
    elif kind == 'known': ranking['is_known'][-1] = True
    elif kind == 'correct': ranking['top1_correct'][-1] = True
    elif kind == 'counts': ranking['unknown_query_count'] = True
    elif kind == 'nan': ranking['top1_scores'][-1] = np.nan
    elif kind == 'complex': ranking['top1_scores'] = ranking['top1_scores'].astype(complex)
    elif kind == 'outside_cosine': ranking['top1_scores'][-1] = 1.01
    elif kind == 'raw_duplicate': rows[-1]['raw_sha256'] = rows[-2]['raw_sha256']
    elif kind == 'bad_hash': rows[-1]['pixel_sha256'] = 'unverified'
    elif kind == 'missing_group': rows[-1].pop('leakage_group')
    with pytest.raises(ValueError):
        mod.summarize_unknowns(rows, ranking, accepted)


@pytest.mark.parametrize('decision', [True, [1] * 8, [True] * 7,
                                    np.ones((8, 1), dtype=bool), np.ones(8, dtype=float)])
def test_decision_vector_requires_exact_boolean_population(decision):
    rows, ranking, _ = example()
    with pytest.raises(ValueError):
        mod.summarize_unknowns(rows, ranking, decision)


def test_helpers_do_not_mutate_canonical_rows_or_rankings():
    rows, ranking, accepted = example()
    before_rows = copy.deepcopy(rows)
    before = copy.deepcopy(ranking)
    before_accepted = accepted.copy()
    mod.summarize_unknowns(rows, ranking, accepted)
    mod.paired_unknown_transitions(rows, ranking, accepted, ranking, accepted)
    assert rows == before_rows
    for key in ranking:
        if isinstance(ranking[key], np.ndarray): np.testing.assert_array_equal(ranking[key], before[key])
        else: assert ranking[key] == before[key]
    np.testing.assert_array_equal(accepted, before_accepted)
