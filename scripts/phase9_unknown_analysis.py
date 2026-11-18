"""Describe fixed Validation Unknowns without media/model I/O or calibration.

Identity/source diversity here means locked proxy labels and leakage groups.
It does not establish physical identities, visual diversity or independent
photographers. Caller-supplied decisions must already be bound to one ranking.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math

import numpy as np


WARNINGS = [
    'Validation development analysis; not an independent Test or future FPIR guarantee',
    'Proxy IDs and locked leakage groups are not verified physical IDs or independent capture sources',
    'Image-level Wilson intervals are descriptive binomial calculations only: within-ID/source correlation and same-Validation threshold selection invalidate an independent coverage claim',
]


def wilson_interval(accepted_count, population):
    """Return a descriptive two-sided 95% Wilson binomial interval."""
    if (isinstance(accepted_count, (bool, np.bool_))
            or isinstance(population, (bool, np.bool_))
            or not isinstance(accepted_count, (int, np.integer))
            or not isinstance(population, (int, np.integer))
            or population < 1 or not 0 <= accepted_count <= population):
        raise ValueError('Wilson interval requires integer 0 <= accepted <= population and population > 0')
    accepted_count, population = int(accepted_count), int(population)
    z = 1.959963984540054
    rate = accepted_count / population
    denominator = 1 + z * z / population
    center = (rate + z * z / (2 * population)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / population + z * z / (4 * population * population)) / denominator
    return {'lower': max(0., center - half), 'upper': min(1., center + half),
            'confidence': .95, 'method': 'wilson_binomial_descriptive_only',
            'independent_coverage_claimed': False}


def _cohort_digest(rows, query_indices):
    binding = [{k: rows[i][k] for k in
                ('relative_path', 'raw_sha256', 'pixel_sha256', 'view_group', 'source_label')}
               for i in query_indices]
    return hashlib.sha256(json.dumps(binding, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def _validated(rows, ranking, accepted):
    if not isinstance(rows, list) or not rows or not isinstance(ranking, dict):
        raise ValueError('Expected explicit Validation rows and ranking')
    if ranking.get('split') != 'validation':
        raise ValueError('Unknown analysis accepts only explicit Validation rankings')
    text_fields = ('relative_path', 'raw_sha256', 'pixel_sha256', 'view_group',
                   'source_label', 'leakage_group')
    for row in rows:
        if (not isinstance(row, dict) or row.get('partition') != 'validation'
                or row.get('role') not in {'gallery', 'query_known', 'query_unknown'}
                or any(not isinstance(row.get(k), str) or not row[k].strip() for k in text_fields)):
            raise ValueError('Incomplete or non-Validation row metadata')
        if any(len(row[k]) != 64 or any(c not in '0123456789abcdef' for c in row[k])
               for k in ('raw_sha256', 'pixel_sha256')):
            raise ValueError('Invalid Validation media digest')
    for key in ('relative_path', 'raw_sha256', 'pixel_sha256'):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError('Duplicate Validation media')
    indices = ranking.get('query_row_indices')
    if (not isinstance(indices, list) or not indices
            or any(type(i) is not int or not 0 <= i < len(rows) for i in indices)
            or len(set(indices)) != len(indices)
            or any(rows[i]['role'] not in {'query_known', 'query_unknown'} for i in indices)):
        raise ValueError('Ranking must identify unique canonical Query rows')
    if ranking.get('cohort_id') != _cohort_digest(rows, indices):
        raise ValueError('Ranking cohort digest differs from canonical Query metadata')
    n = len(indices)
    labels = ranking.get('query_ids')
    predictions = ranking.get('top1_ids')
    gallery_ids = ranking.get('gallery_ids')
    if (not isinstance(labels, list) or labels != [rows[i]['source_label'] for i in indices]
            or not isinstance(predictions, list) or len(predictions) != n
            or any(not isinstance(label, str) or not label for label in predictions)
            or not isinstance(gallery_ids, list) or len(gallery_ids) < 2
            or any(not isinstance(label, str) or not label for label in gallery_ids)
            or len(set(gallery_ids)) != len(gallery_ids)
            or set(gallery_ids) != {r['source_label'] for r in rows if r['role'] == 'gallery'}
            or not set(predictions) <= set(gallery_ids)):
        raise ValueError('Ranking Query/predicted/Gallery identities do not match metadata')
    accepted = np.asarray(accepted)
    known = np.asarray(ranking.get('is_known'))
    correct = np.asarray(ranking.get('top1_correct'))
    expected_known = np.array([rows[i]['role'] == 'query_known' for i in indices])
    expected_correct = expected_known & (np.asarray(predictions) == np.asarray(labels))
    if (any(v.dtype != bool or v.shape != (n,) for v in (accepted, known, correct))
            or not np.array_equal(known, expected_known)
            or not np.array_equal(known, np.isin(labels, gallery_ids))
            or not np.array_equal(correct, expected_correct)
            or not known.any() or known.all()):
        raise ValueError('Decision and Known/correct vectors must match canonical Query metadata')
    if np.iscomplexobj(ranking.get('top1_scores')):
        raise ValueError('Complex similarity scores are forbidden')
    try:
        scores = np.asarray(ranking.get('top1_scores'), dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Invalid similarity scores') from exc
    if scores.shape != (n,) or not np.isfinite(scores).all() or np.any((scores < -1) | (scores > 1)):
        raise ValueError('Invalid cosine similarity scores')
    for key, expected in (('query_count', n), ('known_query_count', int(known.sum())),
                          ('unknown_query_count', int((~known).sum())),
                          ('gallery_identity_count', len(gallery_ids))):
        if (key in ranking and (type(ranking[key]) is not int or ranking[key] != expected)):
            raise ValueError('Stored ranking population does not match metadata')
    return indices, scores, known, accepted


def _distribution(values):
    values = np.asarray(values, dtype=np.float64)
    names = ('minimum', 'p05', 'p25', 'median', 'p75', 'p95', 'maximum')
    if not len(values):
        return {'count': 0, **dict.fromkeys(names)}
    return {'count': len(values), **dict(zip(names, map(float, np.quantile(values, [0, .05, .25, .5, .75, .95, 1]))))}


def _group_rows(query_records, key):
    groups = defaultdict(list)
    for record in query_records:
        groups[record[key]].append(record)
    result = []
    for label, records in sorted(groups.items()):
        count = len(records)
        accepted = sum(r['accepted'] for r in records)
        result.append({key: label, 'unknown_queries': count, 'unknown_accepted': accepted,
                       'unknown_rejected': count - accepted, 'fpir': accepted / count,
                       'any_accepted': accepted > 0,
                       'proxy_identity_count': len({r['source_label'] for r in records}),
                       'leakage_group_count': len({r['leakage_group'] for r in records}),
                       'score_min': min(r['top1_score'] for r in records),
                       'score_median': float(np.median([r['top1_score'] for r in records])),
                       'score_max': max(r['top1_score'] for r in records)})
    return result


def summarize_unknowns(rows, ranking, accepted):
    """Summarize accepted Unknowns; decisions are not fitted or changed here.

    ``ranking`` must come from the exact fixed Validation row order and expose
    ``query_row_indices``/``cohort_id`` as ``phase8_open_set.rank_protocol`` does.
    ``accepted`` is one strict boolean per ranking Query, including Knowns.
    """
    indices, scores, known, accepted = _validated(rows, ranking, accepted)
    records = []
    for position in np.flatnonzero(~known):
        index = indices[int(position)]
        row = rows[index]
        records.append({'query_row_index': index, 'relative_path': row['relative_path'],
                        'source_label': row['source_label'], 'leakage_group': row['leakage_group'],
                        'predicted_gallery_id': ranking['top1_ids'][int(position)],
                        'top1_score': float(scores[position]), 'accepted': bool(accepted[position])})
    per_identity = _group_rows(records, 'source_label')
    per_group = _group_rows(records, 'leakage_group')
    total, num_accepted = len(records), int(accepted[~known].sum())
    concentration = []
    for gallery_id in sorted(ranking['gallery_ids']):
        matched = [r for r in records if r['predicted_gallery_id'] == gallery_id]
        matched_accepted = sum(r['accepted'] for r in matched)
        concentration.append({'predicted_gallery_id': gallery_id, 'unknown_predictions': len(matched),
                              'unknown_prediction_share': len(matched) / total,
                              'accepted_unknowns': matched_accepted,
                              'accepted_unknown_share': matched_accepted / num_accepted if num_accepted else None})
    summary = {'unknown_query_count': total, 'unknown_proxy_identity_count': len(per_identity),
               'unknown_leakage_group_count': len(per_group), 'unknown_accepted': num_accepted,
               'unknown_rejected': total - num_accepted, 'micro_fpir': num_accepted / total,
               'macro_identity_fpir': sum(r['fpir'] for r in per_identity) / len(per_identity),
               'macro_leakage_group_fpir': sum(r['fpir'] for r in per_group) / len(per_group),
               'proxy_identities_any_accepted': sum(r['any_accepted'] for r in per_identity),
               'leakage_groups_any_accepted': sum(r['any_accepted'] for r in per_group),
               'proxy_identities_any_accepted_fraction': sum(r['any_accepted'] for r in per_identity) / len(per_identity),
               'leakage_groups_any_accepted_fraction': sum(r['any_accepted'] for r in per_group) / len(per_group),
               'maximum_accepted_gallery_share': max(r['accepted_unknowns'] for r in concentration) / num_accepted if num_accepted else None,
               'micro_fpir_wilson95_descriptive': wilson_interval(num_accepted, total)}
    return {'schema': 'phase9-validation-unknown-analysis-v1', 'split': 'validation',
            'cohort_id': ranking['cohort_id'], 'summary': summary,
            'per_identity': per_identity, 'per_leakage_group': per_group,
            'score_distribution': {'all_unknown': _distribution(scores[~known]),
                                   'accepted_unknown': _distribution(scores[~known & accepted]),
                                   'rejected_unknown': _distribution(scores[~known & ~accepted])},
            'predicted_gallery_concentration': concentration, 'query_records': records,
            'warnings': list(WARNINGS), 'test_used': False, 'model_or_media_reads': 0}


def paired_unknown_transitions(rows, left_ranking, left_accepted, right_ranking, right_accepted):
    """Compare Unknown decisions on exactly the same canonical Query cohort."""
    left_indices, left_scores, known, left = _validated(rows, left_ranking, left_accepted)
    right_indices, right_scores, right_known, right = _validated(rows, right_ranking, right_accepted)
    if (left_indices != right_indices or left_ranking['cohort_id'] != right_ranking['cohort_id']
            or not np.array_equal(known, right_known)
            or left_ranking['gallery_ids'] != right_ranking['gallery_ids']):
        raise ValueError('Paired Unknown comparison requires identical ordered Query/Gallery identity cohorts')
    records = []
    for position in np.flatnonzero(~known):
        position = int(position)
        row = rows[left_indices[position]]
        records.append({'query_row_index': left_indices[position], 'source_label': row['source_label'],
                        'leakage_group': row['leakage_group'], 'left_accepted': bool(left[position]),
                        'right_accepted': bool(right[position]),
                        'left_predicted_gallery_id': left_ranking['top1_ids'][position],
                        'right_predicted_gallery_id': right_ranking['top1_ids'][position],
                        'left_score': float(left_scores[position]), 'right_score': float(right_scores[position]),
                        'score_delta_right_minus_left': float(right_scores[position] - left_scores[position])})

    def counts(subset):
        both_accepted = sum(r['left_accepted'] and r['right_accepted'] for r in subset)
        both_rejected = sum(not r['left_accepted'] and not r['right_accepted'] for r in subset)
        rescued = sum(r['left_accepted'] and not r['right_accepted'] for r in subset)
        introduced = sum(not r['left_accepted'] and r['right_accepted'] for r in subset)
        n = len(subset)
        return {'unknown_queries': n, 'both_accepted': both_accepted, 'both_rejected': both_rejected,
                'left_accepted_right_rejected': rescued, 'left_rejected_right_accepted': introduced,
                'left_unknown_accepted': both_accepted + rescued,
                'right_unknown_accepted': both_accepted + introduced,
                'net_accept_count_change_right_minus_left': introduced - rescued,
                'fpir_delta_right_minus_left': (introduced - rescued) / n,
                'predicted_gallery_identity_changed': sum(r['left_predicted_gallery_id'] != r['right_predicted_gallery_id'] for r in subset)}

    grouped = {}
    for key in ('source_label', 'leakage_group'):
        labels = sorted({r[key] for r in records})
        grouped[key] = [{key: label, **counts([r for r in records if r[key] == label])} for label in labels]
    return {'schema': 'phase9-paired-validation-unknown-transitions-v1', 'split': 'validation',
            'cohort_id': left_ranking['cohort_id'], 'summary': counts(records),
            'per_identity': grouped['source_label'], 'per_leakage_group': grouped['leakage_group'],
            'unknown_score_delta_distribution': _distribution([r['score_delta_right_minus_left'] for r in records]),
            'query_records': records, 'warnings': list(WARNINGS),
            'thresholds_may_differ_between_paired_protocols': True,
            'test_used': False, 'model_or_media_reads': 0}
