"""Fixed Last2 Validation-only paired Gallery comparison; no model/media I/O.

Reuses the immutable Phase 8 overlay, ranker, and calibration rules. A second,
simple per-query oracle checks the actual ranking and open-set count outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'dinov2-carrier-baseline'))
from phase8_open_set import (LOCK, accepted_metrics, analyze_ranking, calibration_folds,
                            constrained_policy, decision_grid, gallery_protocol,
                            load_validation_vectors, oof_calibration, rank_protocol)
from v2_data import load_v2_dataset, sha256_file

CHECKPOINT_SHA = '97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973'
VECTORS_SHA = '18df68cf87a8d57f8aa8348588568fe6f752eb4baf5e096f93756f56eafdfeac'
CONFIG_SHA = '2defcc0370d8d07cc5a3d7b8884c472c1351947bd679682ac8f194d4312a147e'
COMPLETED_SHA = 'd96614c8f05c56e7cb3bdc0e8c08b35d2b170d3e78092724d21110405770953c'
PLAN_SHA = '9b9a3a9d733061510dc0a87ae628e56765c0bcc311045dc3c610571c622787db'
COHORT_SHA = 'cc392d2233636634442b1502a539140df905a0fafd288edb9c0a96bf80eac751'
LIMITS = (.05, .10)
MODES = ('locked_single', 'reduced_single', 'reduced_mean2')


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot publish an empty results table')
    with Path(path).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def verify_model_files(run_dir):
    run_dir = Path(run_dir)
    pins = {'epoch-003.pt': CHECKPOINT_SHA, 'restored-validation.npz': VECTORS_SHA,
            'config.json': CONFIG_SHA, 'completed.json': COMPLETED_SHA}
    for name, pin in pins.items():
        path = run_dir / name
        if path.is_symlink() or not path.is_file() or sha256_file(path) != pin:
            raise ValueError(f'Fixed model artifact changed or missing: {name}')
    completed = json.loads((run_dir / 'completed.json').read_text())
    if (completed['best_checkpoint'] != 'epoch-003.pt'
            or completed['best_checkpoint_sha256'] != CHECKPOINT_SHA):
        raise ValueError('Expected existing Last2 seed42 epoch3')
    return pins


def assert_matched(single, multi):
    if (single['mode'] != 'reduced_single' or multi['mode'] != 'reduced_mean2'
            or single['query_indices'] != multi['query_indices']
            or single['cohort_id'] != multi['cohort_id']
            or single['promoted_indices'] != multi['promoted_indices']
            or single['excluded_query_indices'] != multi['excluded_query_indices']):
        raise ValueError('Gallery comparison must use exactly matched Query rows/order')


def acceptance(ranking, policy):
    if ranking.get('split') != 'validation':
        raise ValueError('Phase9 accepts explicit Validation only')
    return ((ranking['top1_scores'] >= policy['score_threshold'])
            & (ranking['margins'] >= policy['margin_threshold']))


def manual_metrics(ranking, accepted):
    """Count identity events in Python, independently of shared metric code."""
    known = [bool(x) for x in ranking['is_known']]
    correct = [bool(x) for x in ranking['top1_correct']]
    if (np.asarray(accepted).dtype != bool or len(accepted) != len(known)
            or not any(known) or all(known)):
        raise ValueError('Expected boolean decisions on both populations')
    tp = sum(bool(a) and k and c for a, k, c in zip(accepted, known, correct))
    wrong = sum(bool(a) and k and not c for a, k, c in zip(accepted, known, correct))
    ua = sum(bool(a) and not k for a, k in zip(accepted, known))
    nk, nu = sum(known), len(known) - sum(known)
    return {'tp': tp, 'fp': wrong + ua, 'fn': nk - tp, 'tn': nu - ua,
            'f1': 2 * tp / (nk + tp + wrong + ua),
            'fpir': ua / nu, 'fnir': (nk - tp) / nk}


def audit_ranking(rows, vectors, protocol, ranking):
    """Independent normalizing, cosine sorting, and reciprocal-rank check."""
    if (ranking.get('split') != 'validation'
            or ranking['query_row_indices'] != protocol['query_indices']):
        raise ValueError('Ranking no longer matches Validation protocol')
    grouped = {}
    for i in protocol['gallery_indices']:
        grouped.setdefault(rows[i]['source_label'], []).append(i)
    ids = sorted(grouped)
    prototypes = []
    for label in ids:
        unit = np.asarray(vectors[grouped[label]], dtype=np.float64)
        unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
        mean = unit.mean(axis=0)
        prototypes.append(mean / np.linalg.norm(mean))
    qs = np.asarray(vectors[protocol['query_indices']], dtype=np.float64)
    qs = qs / np.linalg.norm(qs, axis=1, keepdims=True)
    scores = np.clip(qs @ np.asarray(prototypes).T, -1., 1.)
    np.testing.assert_allclose(scores, ranking['scores'], atol=1e-12, rtol=0)
    correct, ap = [], []
    for position, index in enumerate(protocol['query_indices']):
        ordered = sorted(range(len(ids)), key=lambda j: (-scores[position, j], ids[j]))
        truth = rows[index]['source_label']
        if ids[ordered[0]] != ranking['top1_ids'][position]:
            raise ValueError('Independent Top1 identity check failed')
        if truth in ids:
            correct.append(int(ids[ordered[0]] == truth))
            ap.append(1. / (1 + next(j for j, k in enumerate(ordered) if ids[k] == truth)))
    if (not np.isclose(np.mean(correct), ranking['top1_accuracy'], atol=1e-14, rtol=0)
            or not np.isclose(np.mean(ap), ranking['mAP'], atol=1e-14, rtol=0)):
        raise ValueError('Independent Known-only Top1/mAP check failed')
    return {'query_count': len(qs), 'known_count': len(ap), 'cosine_identity_ranking_verified': True,
            'known_only_reciprocal_rank_mAP_verified': True}


def verify_policy(ranking, policy):
    actual = manual_metrics(ranking, acceptance(ranking, policy))
    if any(actual[k] != policy[k] for k in actual):
        raise ValueError('Policy metric differs from independent event count')
    if policy.get('method') == 'score_only':
        # Enumerate feasible score acceptance states by a simple loop, including ties.
        candidates = np.unique(np.r_[-1., ranking['top1_scores'], np.nextafter(1., np.inf)])
        best = None
        for threshold in candidates:
            accepted = ranking['top1_scores'] >= threshold
            metrics = manual_metrics(ranking, accepted)
            ua = int(np.count_nonzero(accepted & ~ranking['is_known']))
            if ua <= policy['maximum_unknown_accept_count']:
                key = (-metrics['fnir'], metrics['f1'], -metrics['fpir'], float(threshold))
                if best is None or key > best[0]:
                    best = (key, float(threshold))
        if best[1] != policy['score_threshold']:
            raise ValueError('Score-only optimum differs from independent exhaustive check')
    return actual


def oof_decisions(rows, ranking, method, limit, oof):
    assignments, protocol = calibration_folds(rows, ranking['query_row_indices'], 5, 42)
    if protocol != oof['fold_protocol']:
        raise ValueError('Grouped OOF split differs')
    accepted = np.zeros(len(assignments), dtype=bool)
    for fold in range(5):
        found = [r for r in oof['fold_results'] if r['method'] == method
                 and r['fpir_limit'] == limit and r['heldout_fold'] == fold]
        if len(found) != 1:
            raise ValueError('Missing grouped OOF decision policy')
        mask = assignments == fold
        accepted[mask] = acceptance(ranking, found[0])[mask]
    metrics = accepted_metrics(accepted, ranking['top1_correct'], ranking['is_known'])
    found = [r for r in oof['aggregate'] if r['method'] == method and r['calibration_fpir_limit'] == limit]
    if len(found) != 1 or any(found[0][k] != v for k, v in metrics.items()):
        raise ValueError('OOF heldout decision counts differ from stored aggregate')
    return accepted


def run(source_root, run_dir, output):
    from phase9_unknown_analysis import summarize_unknowns, paired_unknown_transitions
    output = Path(output).resolve()
    namespace = ROOT / 'experiments/phase9-multigallery-2026-11-18'
    if output.exists() or not output.is_relative_to(namespace) or output == namespace:
        raise ValueError('Use a fresh Phase9 result subdirectory')
    plan = namespace / 'analysis-plan.json'
    if sha256_file(plan) != PLAN_SHA:
        raise ValueError('Phase9 analysis plan pin differs')
    pins = verify_model_files(run_dir)
    data = load_v2_dataset(ROOT / 'audits/2026-11-18/v2-finalization', Path(source_root),
                           expected_lock_sha256=LOCK, repository_root=ROOT, verify_images=False)
    rows = data.rows_for('validation')
    if len(rows) != 282:
        raise ValueError('Expected locked Validation282')
    vectors, provenance = load_validation_vectors(Path(run_dir) / 'restored-validation.npz', rows,
                                                  VECTORS_SHA, CHECKPOINT_SHA)
    protocols = {mode: gallery_protocol(rows, mode) for mode in MODES}
    assert_matched(protocols['reduced_single'], protocols['reduced_mean2'])
    if (protocols['reduced_single']['cohort_id'] != COHORT_SHA
            or protocols['reduced_single']['counts']['known_queries'] != 94
            or protocols['reduced_single']['counts']['unknown_queries'] != 60):
        raise ValueError('Expected existing Phase8 matched Query cohort')
    rankings, analyses, oo, audits = {}, {}, {}, {}
    for mode in MODES:
        ranking = rank_protocol(rows, vectors, protocols[mode])
        audits[mode] = audit_ranking(rows, vectors, protocols[mode], ranking)
        analysis = analyze_ranking(ranking)
        for policy in analysis['constrained_score'] + analysis['constrained_score_margin']:
            verify_policy(ranking, policy)
        # Check recomputation against already preserved Phase8 results; not a new independent sample.
        old_path = ROOT / f'experiments/phase8-local-2026-11-18/open-set-all9-v1/last2-seed42/{mode}/analysis.json'
        old = json.loads(old_path.read_text())
        slim = {k: v for k, v in analysis.items() if k not in {'score_sweep', 'score_margin_frontier'}}
        if old != slim:
            raise ValueError('Fresh computation differs from preserved Phase8 analysis')
        audits[mode]['matches_phase8_preserved_result'] = True
        rankings[mode], analyses[mode] = ranking, analysis
        oo[mode] = oof_calibration(rows, ranking)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'gallery-overlays.json', protocols)
    operating, oof_rows, transfer, unknown, transitions, query_rows = [], [], [], [], [], []
    decisions = {}
    for mode in MODES:
        ranking, analysis = rankings[mode], analyses[mode]
        write_csv(output / f'{mode}-threshold-sweep.csv', analysis['score_sweep'])
        write_csv(output / f'{mode}-margin-frontier.csv', analysis['score_margin_frontier'])
        write_json(output / f'{mode}-oof-calibration.json', oo[mode])
        rank_metrics = {'top1': ranking['top1_accuracy'], 'mAP': ranking['mAP']}
        for method, policies in [('score_only', analysis['constrained_score']),
                                 ('score_and_margin', analysis['constrained_score_margin'])]:
            for policy in policies:
                limit = policy['fpir_limit']
                prefix = {'gallery_protocol': mode, 'cohort_id': ranking['cohort_id'],
                          'method': method, 'fpir_limit': limit}
                operating.append({**prefix, **rank_metrics, **{k: v for k, v in policy.items() if k not in prefix}})
                for scope in ('development', 'query_oof'):
                    accepted = (acceptance(ranking, policy) if scope == 'development'
                                else oof_decisions(rows, ranking, method, limit, oo[mode]))
                    decisions[mode, method, limit, scope] = accepted
                    if mode != 'locked_single':
                        unknown.append({**prefix, 'scope': scope,
                                        'analysis': summarize_unknowns(rows, ranking, accepted)})
                for item in oo[mode]['aggregate']:
                    if item['method'] == method and item['calibration_fpir_limit'] == limit:
                        oof_rows.append({**prefix, **rank_metrics, **{k: v for k, v in item.items() if k != 'method'}})
        for position, index in enumerate(ranking['query_row_indices']):
            row = rows[index]
            query_rows.append({'gallery_protocol': mode, 'cohort_id': ranking['cohort_id'],
                               **{key: row[key] for key in ('relative_path', 'source_label', 'role', 'view_group', 'leakage_group')},
                               'predicted_id': ranking['top1_ids'][position],
                               'top1_score': float(ranking['top1_scores'][position]),
                               'margin': float(ranking['margins'][position]),
                               'is_known': bool(ranking['is_known'][position]),
                               'top1_correct': bool(ranking['top1_correct'][position])})
    for method in ('score_only', 'score_and_margin'):
        for limit in LIMITS:
            for scope in ('development', 'query_oof'):
                transitions.append({'method': method, 'fpir_limit': limit, 'scope': scope,
                    'analysis': paired_unknown_transitions(rows, rankings['reduced_single'],
                        decisions['reduced_single', method, limit, scope], rankings['reduced_mean2'],
                        decisions['reduced_mean2', method, limit, scope])})
    for policy in analyses['reduced_single']['constrained_score']:
        accepted = acceptance(rankings['reduced_mean2'], policy)
        transfer.append({'calibration_gallery': 'reduced_single', 'evaluation_gallery': 'reduced_mean2',
            'calibration_fpir_limit': policy['fpir_limit'], 'score_threshold': policy['score_threshold'],
            'margin_threshold': 0., 'interpretation': 'threshold-transfer sensitivity only; primary comparison recalibrates each Gallery',
            **manual_metrics(rankings['reduced_mean2'], accepted)})
    write_csv(output / 'operating-points.csv', operating)
    write_csv(output / 'oof-operating-points.csv', oof_rows)
    write_csv(output / 'single-threshold-transfer.csv', transfer)
    write_csv(output / 'query-predictions.csv', query_rows)
    write_json(output / 'unknown-analysis.json', unknown)
    write_json(output / 'paired-unknown-transitions.json', transitions)
    write_json(output / 'result-verification.json', audits)
    context = {'schema': 'mycarrier-phase9-fixed-model-validation-v1',
        'model': {'family': 'last2', 'seed': 42, 'epoch': 3, 'artifact_sha256': pins},
        'vectors': provenance, 'dataset_lock_sha256': LOCK, 'analysis_plan_sha256': PLAN_SHA,
        'primary_method': 'score_only', 'margin': 'control_only',
        'source_image_reads': 0, 'training_calls': 0, 'model_inference_calls': 0,
        'phase5_test_used': False, 'v2_test_used': False, 'paid_gpu_used': False,
        'independent_data_evaluated': False, 'production_recommended': False,
        'physical_carriers_reserved': 5, 'unmapped_physical_slots': 3,
        'warning': 'Recomputed same preserved Validation vectors; checkpoint selected on whole Validation; Query OOF is calibration sensitivity, not independent Test.',
        'numpy_version': np.__version__,
        'code_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in
            [Path(__file__).resolve(), ROOT/'scripts/phase8_open_set.py', ROOT/'scripts/phase9_unknown_analysis.py',
             ROOT/'dinov2-carrier-baseline/retrieval_metrics.py', ROOT/'dinov2-carrier-baseline/v2_data.py']}}
    verify_model_files(run_dir)
    write_json(output / 'analysis-context.json', context)
    return {'result_directory': str(output), 'fixed_model_and_phase8_results_verified': True,
            'matched_queries': {'known': 94, 'unknown': 60}, 'independent_test_completed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.source_root, args.run_dir, args.output), indent=2))


if __name__ == '__main__':
    main()
