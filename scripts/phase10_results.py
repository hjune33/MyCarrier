"""Pure evaluation of frozen Phase10 Test vectors and precommitted policies.

No image/model/file I/O, threshold fitting, sweep, policy selection, or tuning.
The caller must first freeze the protocol and obtain vectors in its one-shot
inference pass. Rechecking these saved vectors never invokes a model.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dinov2-carrier-baseline'))
sys.path.insert(0, str(ROOT / 'scripts'))
from retrieval_metrics import open_set_metrics, rank_embeddings

LOCK_SHA = '519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3'
CHECKPOINT_SHA = '97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973'
MODES = ('locked_single', 'reduced_single', 'reduced_mean2')
THRESHOLDS = {
    'locked_single': (.7094194513137506, .6890006260622897),
    'reduced_single': (.7094194513137506, .6890006260622897),
    'reduced_mean2': (.7254211227258719, .7070059653125683),
}


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _unit(values):
    values = np.asarray(values, dtype=np.float64)
    scale = np.max(np.abs(values), axis=1)
    if np.any(scale == 0):
        raise ValueError('Zero embedding or mean prototype')
    scaled = values / scale[:, None]
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def validate_inputs(rows, vectors, protocol):
    """Bind Test metadata and policies before inspecting any similarities."""
    from phase10_protocol import build_test_overlays
    if (not isinstance(rows, list) or not rows or not isinstance(protocol, dict)
            or any(not isinstance(r, dict) or r.get('partition') != 'test' for r in rows)):
        raise ValueError('Phase10 evaluation requires explicit Test rows')
    if (protocol.get('dataset_lock_sha256') != LOCK_SHA
            or protocol.get('model_checkpoint_sha256') != CHECKPOINT_SHA
            or protocol.get('test_rows_sha256') != json_digest(rows)):
        raise ValueError('Frozen dataset/model/Test-row binding differs')
    model = protocol.get('model', {})
    if (not isinstance(model, dict) or model.get('family') != 'last2'
            or type(model.get('seed')) is not int or model.get('seed') != 42
            or type(model.get('epoch')) is not int or model.get('epoch') != 3
            or model.get('checkpoint_sha256') != CHECKPOINT_SHA):
        raise ValueError('Only the fixed Last2 seed42 epoch3 is allowed')
    expected = build_test_overlays(rows, fixed_counts=False)
    if protocol.get('gallery_protocols') != expected:
        raise ValueError('Frozen Gallery overlay differs from metadata-only rule')
    single, multi = expected['reduced_single'], expected['reduced_mean2']
    if (single['query_indices'] != multi['query_indices']
            or single['cohort_id'] != multi['cohort_id']):
        raise ValueError('Primary comparison requires identical Query population/order')
    expected_thresholds = {
        mode: [{'fpir_target': target, 'score_threshold': threshold,
                'margin_threshold': 0., 'method': 'score_only'}
               for target, threshold in zip((.05, .10), THRESHOLDS[mode])]
        for mode in MODES}
    if protocol.get('thresholds') != expected_thresholds:
        raise ValueError('Frozen Validation Score-only thresholds changed')
    values = np.asarray(vectors)
    if (values.ndim != 2 or values.shape[0] != len(rows) or values.shape[1] < 1
            or values.dtype not in (np.dtype('float32'), np.dtype('float64'))
            or not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values.astype(np.float64), axis=1), 1., atol=2e-5, rtol=0)):
        raise ValueError('Expected one finite normalized float vector per canonical Test image')
    return values, expected


def rank_mode(rows, vectors, overlay):
    groups = defaultdict(list)
    for index in overlay['gallery_indices']:
        groups[rows[index]['source_label']].append(index)
    ids = sorted(groups)
    prototypes = []
    for label in ids:
        indices = groups[label]
        if len(indices) not in {1, 2}:
            raise ValueError('Expected one or two registration images per identity')
        # Match the Validation scorer's normalization count exactly: a single
        # stored vector goes straight to the shared ranker; mean2 first averages
        # per-image unit vectors and is normalized by that same ranker.
        prototypes.append(vectors[indices[0]] if len(indices) == 1
                          else _unit(vectors[indices]).mean(axis=0))
    qi = overlay['query_indices']
    result = rank_embeddings(prototypes, ids, vectors[qi], [rows[i]['source_label'] for i in qi])
    result['split'] = 'test'
    result['query_row_indices'] = list(qi)
    result['cohort_id'] = overlay['cohort_id']
    return result


def audit_ranking(rows, vectors, overlay, ranking):
    """Independent Python identity ordering and reciprocal-rank verification."""
    if (ranking.get('split') != 'test' or ranking['query_row_indices'] != overlay['query_indices']
            or ranking['cohort_id'] != overlay['cohort_id']):
        raise ValueError('Ranking no longer matches frozen Test cohort')
    indices_by_id = defaultdict(list)
    for index in overlay['gallery_indices']:
        indices_by_id[rows[index]['source_label']].append(index)
    ids = sorted(indices_by_id)
    prototypes = []
    for label in ids:
        registrations = np.asarray(vectors[indices_by_id[label]], dtype=np.float64)
        registrations = registrations / np.linalg.norm(registrations, axis=1, keepdims=True)
        mean = registrations.mean(axis=0)
        prototypes.append(mean / np.linalg.norm(mean))
    qs = np.asarray(vectors[overlay['query_indices']], dtype=np.float64)
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    scores = np.clip(qs @ np.asarray(prototypes).T, -1., 1.)
    if not np.allclose(scores, ranking['scores'], atol=1e-12, rtol=0):
        raise ValueError('Independent cosine score matrix differs')
    hits, aps = [], []
    for position, index in enumerate(overlay['query_indices']):
        ordered = sorted(range(len(ids)), key=lambda column: (-scores[position, column], ids[column]))
        truth = rows[index]['source_label']
        if (ids[ordered[0]] != ranking['top1_ids'][position]
                or not np.isclose(scores[position, ordered[0]], ranking['top1_scores'][position], atol=1e-12, rtol=0)):
            raise ValueError('Independent top-one identity/score differs')
        if truth in ids:
            if not bool(ranking['is_known'][position]):
                raise ValueError('Known Query marked as Unknown')
            hit = ids[ordered[0]] == truth
            ap = 1. / (1 + next(rank for rank, column in enumerate(ordered) if ids[column] == truth))
            hits.append(hit); aps.append(ap)
            if bool(ranking['top1_correct'][position]) != hit:
                raise ValueError('Known correctness marker differs')
            if not np.isclose(ranking['average_precision'][position], ap, atol=1e-14, rtol=0):
                raise ValueError('Per-Query reciprocal rank differs')
        elif bool(ranking['is_known'][position]) or bool(ranking['top1_correct'][position]):
            raise ValueError('Unknown included in Known correctness')
    if (not hits or not np.isclose(np.mean(hits), ranking['top1_accuracy'], atol=1e-14, rtol=0)
            or not np.isclose(np.mean(aps), ranking['mAP'], atol=1e-14, rtol=0)):
        raise ValueError('Independent Known-only Top1/mAP differs')
    return {'independent_cosine_matrix_verified': True, 'independent_identity_ranking_verified': True,
            'known_only_reciprocal_rank_mAP_verified': True,
            'query_count': len(qs), 'known_query_count': len(hits)}


def manual_metrics(ranking, accepted):
    """Count wrong Known in both FP and FN, without calling shared metrics."""
    accepted = np.asarray(accepted)
    known = np.asarray(ranking['is_known'])
    correct = np.asarray(ranking['top1_correct'])
    if (any(a.dtype != bool or a.ndim != 1 for a in (accepted, known, correct))
            or accepted.shape != known.shape or known.shape != correct.shape
            or not known.any() or known.all() or np.any(correct & ~known)):
        raise ValueError('Expected aligned boolean Known/Unknown Test decisions')
    tp = sum(bool(a) and bool(k) and bool(c) for a, k, c in zip(accepted, known, correct))
    wrong = sum(bool(a) and bool(k) and not bool(c) for a, k, c in zip(accepted, known, correct))
    rejected = sum(not bool(a) and bool(k) for a, k in zip(accepted, known))
    ua = sum(bool(a) and not bool(k) for a, k in zip(accepted, known))
    nk, nu = int(known.sum()), int((~known).sum())
    fp, fn = wrong + ua, rejected + wrong
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': nu - ua,
            'known_correct_accepted': tp, 'known_misidentified': wrong, 'known_rejected': rejected,
            'unknown_accepted': ua, 'unknown_rejected': nu - ua,
            'known_query_count': nk, 'unknown_query_count': nu, 'query_count': nk + nu,
            'precision': tp / (tp + fp) if tp + fp else 0., 'recall': tp / nk,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
            'fpir': ua / nu, 'fnir': fn / nk}


def _unknown_summary(rows, ranking, accepted):
    records = []
    for position, index in enumerate(ranking['query_row_indices']):
        if not ranking['is_known'][position]:
            records.append({'source_label': rows[index]['source_label'],
                            'leakage_group': rows[index]['leakage_group'],
                            'predicted_gallery_id': ranking['top1_ids'][position],
                            'accepted': bool(accepted[position])})
    summaries = {}
    for field, output_key in [('source_label', 'per_proxy_id'), ('leakage_group', 'per_source_group')]:
        grouped = defaultdict(list)
        for record in records:
            grouped[record[field]].append(record)
        summaries[output_key] = [{field: label, 'queries': len(members),
            'accepted': sum(r['accepted'] for r in members),
            'fpir': sum(r['accepted'] for r in members) / len(members)}
            for label, members in sorted(grouped.items())]
    accepted_total = sum(r['accepted'] for r in records)
    concentration = []
    for label in ranking['gallery_ids']:
        num = sum(r['accepted'] and r['predicted_gallery_id'] == label for r in records)
        if num:
            concentration.append({'gallery_id': label, 'unknown_accepted': num,
                                  'accepted_share': num / accepted_total})
    return {'unknown_queries': len(records), 'unknown_accepted': accepted_total,
            'micro_fpir': accepted_total / len(records),
            'unknown_proxy_ids': len(summaries['per_proxy_id']),
            'unknown_source_groups': len(summaries['per_source_group']),
            'macro_proxy_id_fpir': float(np.mean([r['fpir'] for r in summaries['per_proxy_id']])),
            'macro_source_group_fpir': float(np.mean([r['fpir'] for r in summaries['per_source_group']])),
            **summaries, 'accepted_gallery_concentration': concentration,
            'scope': 'locked proxy labels and declared source graph; not verified physical/source independence'}


def _paired(rows, left, left_accepted, right, right_accepted):
    if (left['query_row_indices'] != right['query_row_indices'] or left['cohort_id'] != right['cohort_id']
            or left['gallery_ids'] != right['gallery_ids']
            or not np.array_equal(left['is_known'], right['is_known'])):
        raise ValueError('Paired outcomes require identical Query and Gallery identity populations')
    known = left['is_known']
    lcorrect = left_accepted & left['top1_correct'] & known
    rcorrect = right_accepted & right['top1_correct'] & known
    nu = int((~known).sum()); nk = int(known.sum())
    transitions = {'known_queries': nk, 'unknown_queries': nu,
        'known_correct_both': int(np.count_nonzero(lcorrect & rcorrect)),
        'known_rescued_by_mean2': int(np.count_nonzero(~lcorrect & rcorrect & known)),
        'known_lost_by_mean2': int(np.count_nonzero(lcorrect & ~rcorrect & known)),
        'known_failed_both': int(np.count_nonzero(~lcorrect & ~rcorrect & known)),
        'unknown_accepted_both': int(np.count_nonzero(left_accepted & right_accepted & ~known)),
        'unknown_rejected_both': int(np.count_nonzero(~left_accepted & ~right_accepted & ~known)),
        'unknown_rescued_by_mean2': int(np.count_nonzero(left_accepted & ~right_accepted & ~known)),
        'unknown_newly_accepted_by_mean2': int(np.count_nonzero(~left_accepted & right_accepted & ~known)),
        'unknown_top1_gallery_changed': sum(not bool(known[i]) and left['top1_ids'][i] != right['top1_ids'][i]
                                          for i in range(len(known)))}
    transitions['known_correct_accept_count_delta'] = transitions['known_rescued_by_mean2'] - transitions['known_lost_by_mean2']
    transitions['unknown_accept_count_delta'] = transitions['unknown_newly_accepted_by_mean2'] - transitions['unknown_rescued_by_mean2']
    transitions['fnir_delta_mean2_minus_single'] = -transitions['known_correct_accept_count_delta'] / nk
    transitions['fpir_delta_mean2_minus_single'] = transitions['unknown_accept_count_delta'] / nu
    return transitions


def evaluate(rows, vectors, protocol):
    """Evaluate saved Test embeddings at frozen Validation thresholds only.

    All returned values serialize with JSON allow_nan=False. ``locked_single``
    is context only; primary effects use the two exactly matched reduced modes.
    ``fpir_target`` names the Validation target, not a claim about Test FPIR.
    """
    values, overlays = validate_inputs(rows, vectors, protocol)
    metrics, ranking_summaries, predictions, errors, unknowns, paired = [], [], [], [], [], []
    similarities, verification, rankings, decisions = {}, {}, {}, {}
    for mode in MODES:
        ranking = rank_mode(rows, values, overlays[mode])
        verification[mode] = audit_ranking(rows, values, overlays[mode], ranking)
        ranking_summaries.append({'gallery_protocol': mode, 'cohort_id': ranking['cohort_id'],
            'comparison_role': 'context_only' if mode == 'locked_single' else 'primary_matched',
            'top1': ranking['top1_accuracy'], 'mAP': ranking['mAP'],
            'known_query_count': ranking['known_query_count'], 'unknown_query_count': ranking['unknown_query_count'],
            'gallery_identity_count': ranking['gallery_identity_count'],
            'gallery_photos': len(overlays[mode]['gallery_indices'])})
        similarities[mode] = {'query_row_indices': ranking['query_row_indices'],
                             'gallery_ids': ranking['gallery_ids'], 'scores': ranking['scores'].tolist()}
        point_decisions = {}
        for policy in protocol['thresholds'][mode]:
            target, threshold = policy['fpir_target'], policy['score_threshold']
            accepted = ranking['top1_scores'] >= threshold
            actual = open_set_metrics(ranking['top1_scores'], ranking['top1_correct'], ranking['is_known'], threshold)
            manual = manual_metrics(ranking, accepted)
            if any(manual[k] != actual[k] for k in manual):
                raise ValueError('Independent fixed-threshold event count differs')
            point_decisions[target] = accepted
            metrics.append({'gallery_protocol': mode, 'cohort_id': ranking['cohort_id'],
                'comparison_role': 'context_only' if mode == 'locked_single' else 'primary_matched',
                'method': 'score_only', 'validation_fpir_target': target,
                'top1': ranking['top1_accuracy'], 'mAP': ranking['mAP'], **actual,
                'test_fpir_target_met': actual['fpir'] <= target})
            unknowns.append({'gallery_protocol': mode, 'validation_fpir_target': target,
                             **_unknown_summary(rows, ranking, accepted)})
            for position, index in enumerate(ranking['query_row_indices']):
                known = bool(ranking['is_known'][position])
                correct = bool(ranking['top1_correct'][position])
                accept = bool(accepted[position])
                if (known and not (correct and accept)) or (not known and accept):
                    row = rows[index]
                    category = ('known_rejected' if not accept else 'known_misidentified') if known else 'unknown_accepted'
                    errors.append({'gallery_protocol': mode, 'validation_fpir_target': target,
                        'query_row_index': index, 'relative_path': row['relative_path'],
                        'source_label': row['source_label'], 'leakage_group': row['leakage_group'],
                        'view_group': row['view_group'], 'category': category,
                        'predicted_id': ranking['top1_ids'][position],
                        'top1_score': float(ranking['top1_scores'][position]), 'threshold': threshold,
                        'score_minus_threshold': float(ranking['top1_scores'][position] - threshold),
                        'ranking_correct_before_rejection': correct})
        verification[mode]['independent_fixed_threshold_counts_verified'] = True
        for position, index in enumerate(ranking['query_row_indices']):
            row = rows[index]
            order = ranking['order'][position]
            predictions.append({'gallery_protocol': mode, 'cohort_id': ranking['cohort_id'],
                'query_row_index': index, 'relative_path': row['relative_path'],
                'source_label': row['source_label'], 'role': row['role'],
                'leakage_group': row['leakage_group'], 'view_group': row['view_group'],
                'predicted_id': ranking['top1_ids'][position],
                'top1_score': float(ranking['top1_scores'][position]),
                'top2_score': float(ranking['scores'][position, order[1]]),
                'is_known': bool(ranking['is_known'][position]),
                'top1_correct': bool(ranking['top1_correct'][position]),
                'average_precision': float(ranking['average_precision'][position]) if ranking['is_known'][position] else None,
                'accepted_target5': bool(point_decisions[.05][position]),
                'accepted_target10': bool(point_decisions[.10][position])})
        rankings[mode], decisions[mode] = ranking, point_decisions
    for target in (.05, .10):
        paired.append({'validation_fpir_target': target,
            'cohort_id': overlays['reduced_single']['cohort_id'],
            **_paired(rows, rankings['reduced_single'], decisions['reduced_single'][target],
                      rankings['reduced_mean2'], decisions['reduced_mean2'][target])})
    return {'schema': 'mycarrier-phase10-fixed-test-results-v1', 'dataset_lock_sha256': LOCK_SHA,
            'model_checkpoint_sha256': CHECKPOINT_SHA, 'evaluation_protocol_sha256': json_digest(protocol),
            'test_rows_sha256': json_digest(rows), 'thresholds_fitted_on_test': False,
            'model_training_or_inference_in_this_evaluator': False,
            'rankings': ranking_summaries, 'metrics': metrics, 'paired_comparisons': paired,
            'unknown_analysis': unknowns, 'predictions': predictions, 'errors': errors,
            'similarities': similarities, 'verification': verification,
            'interpretation': 'Fixed unused v2 Proxy Test; not real-airport or verified physical-carrier performance. A Validation FPIR target may be exceeded on Test.'}


def verify_results(rows, vectors, protocol, claimed):
    """Verify stored results from stored vectors; performs no model inference."""
    actual = evaluate(rows, vectors, protocol)
    if json_digest(actual) != json_digest(claimed):
        raise ValueError('Stored Test results differ from fixed-vector recomputation')
    return {'stored_results_verified': True, 'results_sha256': json_digest(actual),
            'model_inference_calls': 0, 'threshold_tuning_calls': 0}
