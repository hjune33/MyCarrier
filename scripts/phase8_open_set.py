"""Phase 8 Validation-only open-set calibration on preserved embeddings.

No model/media I/O and no modification of locked roles. Multi-view enrollment is
an explicitly separate development overlay with a matched reduced query cohort.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_FLOOR
import hashlib
import json
import math
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dinov2-carrier-baseline'))
from retrieval_metrics import rank_embeddings, select_validation_threshold
from v2_data import load_v2_dataset, sha256_file

LOCK = '519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3'
POLICY = {
    'split': 'validation',
    'acceptance': 'top1_cosine >= score_threshold AND (top1_cosine-top2_cosine) >= margin_threshold',
    'constrained_selection': ['min_fnir', 'max_identity_f1', 'min_fpir', 'max_score_threshold', 'max_margin_threshold'],
    'score_candidates': 'unique calibration top1 scores, -1, nextafter(1,+inf)',
    'margin_candidates': 'unique calibration top1-top2 margins, 0, nextafter(2,+inf)',
    'fpir_constraint': 'unknown_accept_count <= floor(limit * calibration_unknown_count), floating-point stable',
    'in_sample_warning': 'Selection and evaluation on same Validation is optimistic, not independent Test evidence',
    'prototype': 'L2-normalized mean of per-image L2-normalized Gallery vectors, one prototype per identity',
    'gallery_overlay': 'minimum raw_sha256 Known Query per identity becomes second Gallery view; remove its view group from Query; never change locked source roles',
}


def _json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def _unit_rows(values):
    if np.iscomplexobj(values):
        raise ValueError('Complex embedding vectors are forbidden')
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError('Expected nonempty finite embedding matrix')
    scale = np.max(np.abs(values), axis=1)
    if np.any(scale == 0):
        raise ValueError('Zero embedding/prototype')
    scaled = values / scale[:, None]
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def _validation_rows(rows):
    if not rows or any(r.get('partition') != 'validation' for r in rows):
        raise ValueError('Only explicit locked Validation rows are accepted')
    if any(r.get('role') not in {'gallery', 'query_known', 'query_unknown'} for r in rows):
        raise ValueError('Invalid Validation role')
    for key in ('relative_path', 'raw_sha256', 'pixel_sha256'):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError('Duplicate Validation media identity')


def load_validation_vectors(path, canonical_rows, expected_sha256=None, expected_checkpoint_sha256=None):
    """Read only a fresh-restore NPZ exactly bound to canonical Validation rows."""
    _validation_rows(canonical_rows)
    path = Path(path)
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('Validation NPZ SHA mismatch')
    with np.load(path, allow_pickle=False) as data:
        required = {'validation', 'rows_json', 'dataset_lock_sha256', 'checkpoint_sha256'}
        if not required <= set(data.files):
            raise ValueError('Missing independently restored Validation metadata')
        if data['rows_json'].shape != () or data['dataset_lock_sha256'].shape != () or data['checkpoint_sha256'].shape != ():
            raise ValueError('Non-scalar Validation provenance')
        if str(data['dataset_lock_sha256']) != LOCK:
            raise ValueError('Validation NPZ dataset lock differs')
        if expected_checkpoint_sha256 is not None and str(data['checkpoint_sha256']) != expected_checkpoint_sha256:
            raise ValueError('Validation NPZ checkpoint differs')
        rows = json.loads(str(data['rows_json']))
        vectors = np.array(data['validation'], copy=True)
    if rows != canonical_rows:
        raise ValueError('Validation rows differ from fixed v2 membership/order')
    if (vectors.ndim != 2 or len(vectors) != len(rows) or vectors.dtype not in (np.float32, np.float64)
            or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=2e-5, rtol=0)):
        raise ValueError('Invalid normalized Validation vectors')
    return vectors, {'path': str(path.resolve()), 'sha256': digest,
                     'dataset_lock_sha256': LOCK, 'validation_images': len(rows)}


def gallery_protocol(rows, mode='locked_single'):
    """Return a metadata-only overlay, without changing any original row."""
    _validation_rows(rows)
    if mode not in {'locked_single', 'reduced_single', 'reduced_mean2'}:
        raise ValueError('Unknown Gallery protocol')
    galleries = [i for i, r in enumerate(rows) if r['role'] == 'gallery']
    known = [i for i, r in enumerate(rows) if r['role'] == 'query_known']
    unknown = [i for i, r in enumerate(rows) if r['role'] == 'query_unknown']
    enrolled = [rows[i]['source_label'] for i in galleries]
    if len(enrolled) < 2 or len(enrolled) != len(set(enrolled)):
        raise ValueError('Need at least two unique Gallery identities')
    if (any(rows[i]['source_label'] not in enrolled for i in known)
            or any(rows[i]['source_label'] in enrolled for i in unknown)):
        raise ValueError('Known/Unknown enrollment mismatch')
    grouped = defaultdict(list)
    for i in known:
        grouped[rows[i]['source_label']].append(i)
    if set(grouped) != set(enrolled):
        raise ValueError('Every Gallery identity requires an original Known Query')
    promoted = []
    excluded = []
    if mode != 'locked_single':
        promoted = [min(grouped[label], key=lambda i: (rows[i]['raw_sha256'], rows[i]['relative_path']))
                    for label in sorted(enrolled)]
        promoted_groups = {rows[i]['view_group'] for i in promoted}
        excluded = [i for i in known if rows[i]['view_group'] in promoted_groups]
        known = [i for i in known if i not in excluded]
    query = sorted(known + unknown)
    actual_gallery = sorted(galleries + (promoted if mode == 'reduced_mean2' else []))
    if not known or not unknown:
        raise ValueError('Overlay needs remaining Known and Unknown Query populations')
    for key in ('relative_path', 'raw_sha256', 'pixel_sha256', 'view_group'):
        if {rows[i][key] for i in actual_gallery} & {rows[i][key] for i in query}:
            raise ValueError('Gallery/Query media or repeated-view leakage')
    query_binding = [{k: rows[i][k] for k in ('relative_path', 'raw_sha256', 'pixel_sha256', 'view_group', 'source_label')}
                     for i in query]
    return {'schema': 'phase8-validation-gallery-overlay-v1', 'mode': mode,
            'locked_roles_modified': False, 'enrollment_selection_uses_scores': False,
            'gallery_indices': actual_gallery, 'query_indices': query,
            'promoted_indices': promoted, 'excluded_query_indices': excluded,
            'cohort_id': _json_digest(query_binding),
            'counts': {'gallery_identities': len(enrolled), 'gallery_images': len(actual_gallery),
                       'known_queries': len(known), 'unknown_queries': len(unknown),
                       'queries': len(query), 'promoted_images': len(promoted),
                       'excluded_query_images': len(excluded),
                       'identities_with_no_remaining_known_query': len(set(enrolled) - {rows[i]['source_label'] for i in known})},
            'comparison_warning': ('original locked cohort' if mode == 'locked_single' else
                'development overlay; compare only with reduced_single on exactly the same query cohort, not the original 158 Known Queries')}


def rank_protocol(rows, vectors, protocol):
    """Cosine ranking among identity prototypes, with top-two identity margin."""
    _validation_rows(rows)
    expected = gallery_protocol(rows, protocol['mode'])
    if protocol != expected:
        raise ValueError('Gallery overlay no longer matches fixed metadata-derived protocol')
    values = np.asarray(vectors)
    if values.ndim != 2 or len(values) != len(rows) or not np.isfinite(values).all():
        raise ValueError('Embedding population differs from Validation')
    grouped = defaultdict(list)
    for i in protocol['gallery_indices']:
        grouped[rows[i]['source_label']].append(i)
    ids = sorted(grouped)
    prototypes = []
    for label in ids:
        indices = grouped[label]
        prototypes.append(values[indices[0]] if len(indices) == 1 else _unit_rows(values[indices]).mean(axis=0))
    qi = protocol['query_indices']
    ranking = rank_embeddings(prototypes, ids, values[qi], [rows[i]['source_label'] for i in qi])
    order = ranking['order']
    ranking['top2_scores'] = ranking['scores'][np.arange(len(qi)), order[:, 1]]
    ranking['margins'] = ranking['top1_scores'] - ranking['top2_scores']
    ranking['split'] = 'validation'
    ranking['query_row_indices'] = qi
    ranking['cohort_id'] = protocol['cohort_id']
    return ranking


def accepted_metrics(accepted, correct, known):
    accepted = np.asarray(accepted)
    correct = np.asarray(correct)
    known = np.asarray(known)
    if (accepted.dtype != bool or correct.dtype != bool or known.dtype != bool
            or accepted.ndim != 1 or accepted.shape != correct.shape or correct.shape != known.shape
            or np.any(correct & ~known) or not known.any() or known.all()):
        raise ValueError('Metrics require boolean Known/Unknown query vectors')
    tp = int(np.count_nonzero(accepted & known & correct))
    wrong = int(np.count_nonzero(accepted & known & ~correct))
    ua = int(np.count_nonzero(accepted & ~known))
    nk, nu = int(known.sum()), int((~known).sum())
    fp, fn = wrong + ua, nk - tp
    denominator = 2 * tp + fp + fn
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': nu - ua,
            'known_correct_accepted': tp, 'known_misidentified': wrong,
            'known_rejected': nk - tp - wrong, 'unknown_accepted': ua, 'unknown_rejected': nu - ua,
            'known_query_count': nk, 'unknown_query_count': nu, 'query_count': nk + nu,
            'precision': tp / (tp + fp) if tp + fp else 0.0,
            'recall': tp / nk, 'f1': 2 * tp / denominator if denominator else 0.0,
            'fpir': ua / nu, 'fnir': fn / nk}


def _inputs(ranking):
    if ranking.get('split') != 'validation':
        raise ValueError('Calibration requires an explicit Validation marker')
    if np.iscomplexobj(ranking['top1_scores']) or np.iscomplexobj(ranking['margins']):
        raise ValueError('Complex scores/margins are forbidden')
    score = np.asarray(ranking['top1_scores'], dtype=np.float64)
    margin = np.asarray(ranking['margins'], dtype=np.float64)
    correct = np.asarray(ranking['top1_correct'])
    known = np.asarray(ranking['is_known'])
    if (score.ndim != 1 or not len(score) or score.shape != margin.shape
            or score.shape != correct.shape or score.shape != known.shape
            or not np.isfinite(score).all() or not np.isfinite(margin).all()
            or np.any((score < -1) | (score > 1)) or np.any((margin < 0) | (margin > 2))):
        raise ValueError('Invalid top-one cosine scores/margins')
    accepted_metrics(np.ones(len(score), dtype=bool), correct, known)
    return score, margin, correct, known


def decision_grid(ranking):
    """Enumerate every acceptance state of the exact score-and-margin rule."""
    score, margin, correct, known = _inputs(ranking)
    thresholds = np.unique(np.r_[-1.0, score, np.nextafter(1.0, np.inf)])
    deltas = np.unique(np.r_[0.0, margin, np.nextafter(2.0, np.inf)])
    score_ok = (score[None, :] >= thresholds[:, None]).astype(np.int32)
    margin_ok = (margin[:, None] >= deltas[None, :]).astype(np.int32)
    tp = score_ok @ (margin_ok * (correct & known)[:, None])
    wrong = score_ok @ (margin_ok * (~correct & known)[:, None])
    ua = score_ok @ (margin_ok * (~known)[:, None])
    nk, nu = int(known.sum()), int((~known).sum())
    denominator = nk + tp + wrong + ua
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=np.float64), where=denominator != 0)
    return {'score_thresholds': thresholds, 'margin_thresholds': deltas,
            'tp': tp, 'wrong': wrong, 'unknown_accepted': ua, 'f1': f1,
            'known_count': nk, 'unknown_count': nu, 'candidate_count': int(tp.size)}


def _grid_row(grid, i, j):
    tp, wrong, ua = int(grid['tp'][i, j]), int(grid['wrong'][i, j]), int(grid['unknown_accepted'][i, j])
    nk, nu = grid['known_count'], grid['unknown_count']
    fp, fn = wrong + ua, nk - tp
    denom = 2 * tp + fp + fn
    return {'score_threshold': float(grid['score_thresholds'][i]),
            'margin_threshold': float(grid['margin_thresholds'][j]),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': nu - ua,
            'known_correct_accepted': tp, 'known_misidentified': wrong,
            'known_rejected': nk - tp - wrong, 'unknown_accepted': ua, 'unknown_rejected': nu - ua,
            'known_query_count': nk, 'unknown_query_count': nu, 'query_count': nk + nu,
            'precision': tp / (tp + fp) if tp + fp else 0.0, 'recall': tp / nk,
            'f1': 2 * tp / denom if denom else 0.0, 'fpir': ua / nu, 'fnir': fn / nk}


def allowed_unknown_count(limit, population):
    if (isinstance(population, bool) or not isinstance(population, (int, np.integer)) or population < 1
            or isinstance(limit, bool) or not isinstance(limit, (int, float, np.floating))
            or not math.isfinite(limit) or limit < 0 or limit > 1):
        raise ValueError('Invalid FPIR constraint')
    return min(int(population), int((Decimal(str(float(limit))) * int(population)).to_integral_value(rounding=ROUND_FLOOR)))


def _best_grid_index(grid, maximum_unknown, score_only=False):
    eligible = grid['unknown_accepted'] <= maximum_unknown
    if score_only:
        mask = np.zeros_like(eligible)
        mask[:, 0] = True  # delta=0, accepting all nonnegative margins.
        eligible &= mask
    i, j = np.nonzero(eligible)
    if not len(i):
        raise ValueError('No feasible rejection policy')
    # np.lexsort's last key is primary, smallest value wins.
    order = np.lexsort((-grid['margin_thresholds'][j], -grid['score_thresholds'][i],
                        grid['unknown_accepted'][i, j], -grid['f1'][i, j], -grid['tp'][i, j]))
    return int(i[order[0]]), int(j[order[0]])


def constrained_policy(grid, limit, score_only=False):
    maximum = allowed_unknown_count(limit, grid['unknown_count'])
    i, j = _best_grid_index(grid, maximum, score_only=score_only)
    return {'fpir_limit': float(limit), 'maximum_unknown_accept_count': maximum,
            'method': 'score_only' if score_only else 'score_and_margin', **_grid_row(grid, i, j)}


def analyze_ranking(ranking, limits=(0.05, 0.10)):
    grid = decision_grid(ranking)
    baseline = select_validation_threshold(ranking)
    score_rows = [_grid_row(grid, i, 0) for i in range(len(grid['score_thresholds']))]
    frontier = []
    seen = set()
    for maximum in range(grid['unknown_count'] + 1):
        i, j = _best_grid_index(grid, maximum)
        if (i, j) in seen:
            continue
        seen.add((i, j))
        frontier.append({'fpir_budget_count': maximum, **_grid_row(grid, i, j)})
    return {'ranking': {'top1': ranking['top1_accuracy'], 'mAP': ranking['mAP'],
                        'known_query_count': ranking['known_query_count'],
                        'unknown_query_count': ranking['unknown_query_count'],
                        'gallery_identity_count': ranking['gallery_identity_count']},
            'f1_score_only': {'score_threshold': baseline['selected_threshold'], 'margin_threshold': 0.0,
                              **baseline['selected_metrics']},
            'constrained_score': [constrained_policy(grid, limit, True) for limit in limits],
            'constrained_score_margin': [constrained_policy(grid, limit) for limit in limits],
            'score_sweep': score_rows, 'score_margin_frontier': frontier,
            'exact_score_margin_candidate_count': grid['candidate_count'],
            'selection_policy': POLICY}


def _ranking_subset(ranking, mask):
    result = dict(ranking)
    for key in ('top1_scores', 'top1_correct', 'is_known', 'margins'):
        result[key] = np.asarray(ranking[key])[mask]
    return result


def calibration_folds(rows, query_indices, folds=5, seed=42):
    """Score-free grouped balancing: connected source groups never cross folds."""
    _validation_rows(rows)
    if folds < 2 or len(query_indices) != len(set(query_indices)):
        raise ValueError('Invalid calibration folds/query cohort')
    groups = defaultdict(list)
    for position, index in enumerate(query_indices):
        row = rows[index]
        if row['role'] not in {'query_known', 'query_unknown'}:
            raise ValueError('Calibration folds accept only original Query rows')
        groups[row['leakage_group']].append(position)
    known = np.array([rows[i]['role'] == 'query_known' for i in query_indices])
    if known.sum() < folds or (~known).sum() < folds:
        raise ValueError('Insufficient Known/Unknown queries for folds')
    target = np.array([known.sum(), (~known).sum()], dtype=float) / folds
    counts = np.zeros((folds, 2), dtype=int)
    assignments = np.full(len(query_indices), -1, dtype=int)
    ordered = []
    for group, positions in groups.items():
        num_known = int(known[positions].sum())
        load = np.array([num_known, len(positions) - num_known])
        tie = hashlib.sha256(f'{seed}:{group}'.encode()).hexdigest()
        ordered.append((float(np.max(load / target)), tie, group, positions, load))
    for _, _, group, positions, load in sorted(ordered, key=lambda item: (-item[0], item[1])):
        increase = np.sum(((counts + load) / target) ** 2 - (counts / target) ** 2, axis=1)
        chosen = min(range(folds), key=lambda f: (increase[f], int(counts[f].sum()), f))
        counts[chosen] += load
        assignments[positions] = chosen
    if np.any(assignments < 0) or np.any(counts == 0):
        raise ValueError('Could not form grouped Known/Unknown calibration folds')
    return assignments, {'fold_count': folds, 'seed': seed,
                         'assignment_uses_scores_or_predictions': False,
                         'group_rule': 'leakage_group', 'gallery_rule': 'all Gallery identities retained in every fold',
                         'fold_counts': [{'fold': f, 'known_queries': int(c[0]), 'unknown_queries': int(c[1])}
                                         for f, c in enumerate(counts)],
                         'group_assignments': {g: int(assignments[p[0]]) for g, p in sorted(groups.items())}}


def oof_calibration(rows, ranking, limits=(0.05, 0.10), folds=5, seed=42):
    """Cross-calibrate Query groups only; model itself was Validation-selected."""
    score, margin, correct, known = _inputs(ranking)
    assignments, fold_protocol = calibration_folds(rows, ranking['query_row_indices'], folds, seed)
    records = []
    aggregate = []
    for method in ('score_only', 'score_and_margin'):
        for limit in limits:
            accepted = np.zeros(len(score), dtype=bool)
            for fold in range(folds):
                held = assignments == fold
                fit = ~held
                grid = decision_grid(_ranking_subset(ranking, fit))
                policy = constrained_policy(grid, limit, score_only=method == 'score_only')
                accepted[held] = ((score[held] >= policy['score_threshold'])
                                  & (margin[held] >= policy['margin_threshold']))
                record = {'method': method, 'fpir_limit': float(limit), 'heldout_fold': fold,
                          'score_threshold': policy['score_threshold'], 'margin_threshold': policy['margin_threshold'],
                          'calibration_unknown_count': int((~known[fit]).sum()),
                          'calibration_unknown_accepted': policy['unknown_accepted'],
                          'calibration_maximum_unknown_count': policy['maximum_unknown_accept_count'],
                          **accepted_metrics(accepted[held], correct[held], known[held])}
                records.append(record)
            aggregate.append({'method': method, 'calibration_fpir_limit': float(limit),
                              'deployment_single_threshold': False,
                              **accepted_metrics(accepted, correct, known)})
    return {'fold_protocol': fold_protocol, 'fold_results': records, 'aggregate': aggregate,
            'warning': 'Query threshold cross-calibration only: model/checkpoint already selected on Validation; not independent generalization evidence; held-out FPIR may exceed calibration limit',
            'gallery_recomputed_per_fold': False, 'test_used': False}


def _write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def _write_csv(path, rows):
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(manifest_path, source_root, output):
    """Manifest entries identify already-restored NPZs; never loads a model."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    entries = manifest['models']
    dataset = load_v2_dataset(ROOT / 'audits/2026-11-18/v2-finalization', Path(source_root),
                              expected_lock_sha256=LOCK, repository_root=ROOT, verify_images=False)
    rows = dataset.rows_for('validation')
    if len(rows) != 282:
        raise ValueError('Expected fixed v2 Validation282')
    protocols = {mode: gallery_protocol(rows, mode) for mode in ('locked_single', 'reduced_single', 'reduced_mean2')}
    if protocols['reduced_single']['cohort_id'] != protocols['reduced_mean2']['cohort_id']:
        raise ValueError('Multi-view and matched baseline cohorts differ')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / 'gallery-overlays.json', protocols)
    _write_json(output / 'analysis-input-manifest.json', {'manifest_sha256': sha256_file(manifest_path), 'dataset_lock_sha256': LOCK, 'manifest': manifest})
    _write_json(output / 'analysis-context.json', {
        'code_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in (Path(__file__).resolve(), ROOT/'dinov2-carrier-baseline/retrieval_metrics.py', ROOT/'dinov2-carrier-baseline/v2_data.py')},
        'numpy_version': np.__version__, 'dataset_lock_sha256': LOCK,
        'original_media_reads': 0, 'model_inference_calls': 0, 'test_used': False,
        'validation_selected_model_cross_calibration_is_not_independent_test': True})
    summaries = []
    operating = []
    heldout_operating = []
    for entry in entries:
        name = entry['name']
        if not isinstance(name, str) or not name or Path(name).name != name or name in {'.', '..'}:
            raise ValueError('Unsafe/empty model result name')
        for key in ('vectors_sha256', 'checkpoint_sha256'):
            if not isinstance(entry.get(key), str) or len(entry[key]) != 64 or any(c not in '0123456789abcdef' for c in entry[key]):
                raise ValueError('Manifest requires independent vector/checkpoint SHA-256 pins')
        vectors, provenance = load_validation_vectors(entry['vectors_path'], rows, entry['vectors_sha256'], entry['checkpoint_sha256'])
        model_dir = output / name
        model_dir.mkdir()
        _write_json(model_dir / 'input-provenance.json', provenance)
        for mode, protocol in protocols.items():
            result_dir = model_dir / mode
            result_dir.mkdir()
            ranking = rank_protocol(rows, vectors, protocol)
            analysis = analyze_ranking(ranking)
            oof = oof_calibration(rows, ranking)
            slim = {k: v for k, v in analysis.items() if k not in {'score_sweep', 'score_margin_frontier'}}
            _write_json(result_dir / 'analysis.json', slim)
            _write_json(result_dir / 'oof-calibration.json', oof)
            _write_csv(result_dir / 'threshold-sweep.csv', analysis['score_sweep'])
            _write_csv(result_dir / 'margin-frontier.csv', analysis['score_margin_frontier'])
            summaries.append({'model': name, 'family': entry.get('family', ''), 'seed': entry.get('seed', ''),
                              'gallery_protocol': mode, 'cohort_id': protocol['cohort_id'], **analysis['ranking'],
                              'f1': analysis['f1_score_only']['f1'], 'fpir': analysis['f1_score_only']['fpir'],
                              'fnir': analysis['f1_score_only']['fnir'], 'threshold': analysis['f1_score_only']['score_threshold']})
            for row in oof['aggregate']:
                heldout_operating.append({'model': name, 'family': entry.get('family', ''), 'seed': entry.get('seed', ''),
                                         'gallery_protocol': mode, 'cohort_id': protocol['cohort_id'], **row})
            for key in ('constrained_score', 'constrained_score_margin'):
                for row in analysis[key]:
                    operating.append({'model': name, 'family': entry.get('family', ''), 'seed': entry.get('seed', ''),
                                      'gallery_protocol': mode, 'cohort_id': protocol['cohort_id'], **row})
    _write_csv(output / 'model-comparison.csv', summaries)
    _write_csv(output / 'constrained-operating-points.csv', operating)
    _write_csv(output / 'oof-operating-points.csv', heldout_operating)
    _write_json(output / 'analysis-policy.json', POLICY)
    return {'models': len(entries), 'gallery_protocols': len(protocols),
            'canonical_validation_images': len(rows), 'test_used': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.source_root, args.output)))
