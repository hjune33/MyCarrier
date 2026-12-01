"""Validation-only registration-count study using immutable saved embeddings.

No model imports, image decoding, training, or Test feature/result I/O. prepare
fixes metadata-derived panels before analyze ranks the saved Validation vectors.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dinov2-carrier-baseline'))
sys.path.insert(0, str(ROOT / 'scripts'))
from retrieval_metrics import rank_embeddings
from phase8_open_set import (LOCK, accepted_metrics, allowed_unknown_count,
                            load_validation_vectors)
from v2_data import load_v2_dataset, sha256_file

NAMESPACE = ROOT / 'experiments/registration-count-2026-11-20'
BUNDLE = ROOT / 'audits/2026-11-18/v2-finalization'
OLD_RESULTS = ROOT / 'experiments/phase9-multigallery-2026-11-18/results-v1'
MODEL_PINS = {
    'epoch-003.pt': '97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973',
    'restored-validation.npz': '18df68cf87a8d57f8aa8348588568fe6f752eb4baf5e096f93756f56eafdfeac',
    'config.json': '2defcc0370d8d07cc5a3d7b8884c472c1351947bd679682ac8f194d4312a147e',
    'completed.json': 'd96614c8f05c56e7cb3bdc0e8c08b35d2b170d3e78092724d21110405770953c',
}
OLD_OVERLAY_SHA = '4f2f17603bacb6251652cf37fad62d190ba6da5b5d4adbc464cf1f9afcfdadb3'
PANEL_MAXIMA = {'main3': 3, 'auxiliary4': 4}
EXPECTED = {'main3': (50, 44, 60, 17, 14), 'auxiliary4': (33, 11, 60, 22, 31)}
LIMITS = (.05, .10)


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read_json(path):
    def invalid(value):
        raise ValueError('Nonfinite JSON is forbidden: ' + value)
    with Path(path).open(encoding='utf-8') as stream:
        value = json.load(stream, parse_constant=invalid)
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot write an empty result table')
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def validate_rows(rows):
    if not rows or any(r.get('partition') != 'validation' for r in rows):
        raise ValueError('Explicit Validation metadata only; Train/Test forbidden')
    for row in rows:
        if row.get('role') not in {'gallery', 'query_known', 'query_unknown'}:
            raise ValueError('Invalid locked Validation role')
        if any(not isinstance(row.get(k), str) or not row[k] for k in
               ('source_label', 'relative_path', 'raw_sha256', 'pixel_sha256', 'view_group', 'leakage_group')):
            raise ValueError('Missing identity/media/source metadata')
    for key in ('relative_path', 'raw_sha256', 'pixel_sha256'):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError('Duplicate media identity: ' + key)
    enrolled = [r['source_label'] for r in rows if r['role'] == 'gallery']
    if len(enrolled) < 2 or len(enrolled) != len(set(enrolled)):
        raise ValueError('Need unique original Gallery IDs')
    if any((r['source_label'] in enrolled) != (r['role'] != 'query_unknown') for r in rows):
        raise ValueError('Known/Unknown enrollment mismatch')
    if set(enrolled) != {r['source_label'] for r in rows if r['role'] == 'query_known'}:
        raise ValueError('Every original Gallery ID needs original Known Query')
    known_sources = {r['leakage_group'] for r in rows if r['role'] != 'query_unknown'}
    if known_sources & {r['leakage_group'] for r in rows if r['role'] == 'query_unknown'}:
        raise ValueError('Unknown shares an enrolled source component')
    # A repeated view cannot be assigned to different proxy identities.
    view_labels = defaultdict(set)
    for row in rows:
        view_labels[row['view_group']].add(row['source_label'])
    if any(len(labels) > 1 for labels in view_labels.values()):
        raise ValueError('Repeated view assigned to different identities')


def registration_orders(rows):
    validate_rows(rows)
    orders = {}
    for first, row in enumerate(rows):
        if row['role'] != 'gallery':
            continue
        selected, used = [first], {row['view_group']}
        candidates = sorted((i for i, r in enumerate(rows)
            if r['role'] == 'query_known' and r['source_label'] == row['source_label']),
            key=lambda i: (rows[i]['raw_sha256'], rows[i]['relative_path']))
        for i in candidates:
            if rows[i]['view_group'] not in used:
                selected.append(i)
                used.add(rows[i]['view_group'])
        orders[row['source_label']] = selected
    return {label: orders[label] for label in sorted(orders)}


def build_panel(rows, name):
    """Keep all exact-max-count eligible IDs, including zero-Query distractors."""
    if name not in PANEL_MAXIMA:
        raise ValueError('Unknown registration-count panel')
    maximum = PANEL_MAXIMA[name]
    orders = registration_orders(rows)
    eligible = [label for label, order in orders.items() if len(order) >= maximum]
    if len(eligible) < 2:
        raise ValueError('Panel needs at least two exact-count Gallery IDs')
    registrations = {label: orders[label][:maximum] for label in eligible}
    selected = {i for order in registrations.values() for i in order}
    used_views = {rows[i]['view_group'] for i in selected}
    known = [i for i, row in enumerate(rows) if row['role'] == 'query_known'
             and row['source_label'] in eligible and row['view_group'] not in used_views]
    unknown = [i for i, row in enumerate(rows) if row['role'] == 'query_unknown']
    if not known or not unknown:
        raise ValueError('Panel needs remaining Known and Unknown Query')
    queries = sorted(known + unknown)
    for key in ('relative_path', 'raw_sha256', 'pixel_sha256', 'view_group'):
        if {rows[i][key] for i in selected} & {rows[i][key] for i in queries}:
            raise ValueError('Gallery/Query media or repeated-view leakage: ' + key)
    excluded = [{'source_label': label, 'available_distinct_views': len(order),
        'required_registration_images': maximum, 'reason': 'insufficient_distinct_registration_views',
        'excluded_from_all_registration_counts_in_panel': True}
        for label, order in orders.items() if label not in eligible]
    zero = [label for label in eligible if not any(rows[i]['source_label'] == label for i in known)]
    binding = [{key: rows[i][key] for key in
        ('source_label', 'relative_path', 'raw_sha256', 'pixel_sha256', 'view_group')} for i in queries]
    return {'panel': name, 'maximum_registrations': maximum,
        'registration_counts': list(range(1, maximum + 1)), 'gallery_ids': eligible,
        'ordered_registration_indices': registrations, 'query_indices': queries,
        'query_cohort_sha256': digest_json(binding),
        'excluded_gallery_identities': excluded, 'zero_known_query_gallery_ids': zero,
        'zero_query_ids_retained_as_gallery_distractors': True,
        'excluded_known_query_indices': [i for i, row in enumerate(rows)
            if row['role'] == 'query_known' and i not in known],
        'counts': {'gallery_identities': len(eligible), 'known_queries': len(known),
            'known_query_identities': len({rows[i]['source_label'] for i in known}),
            'unknown_queries': len(unknown), 'unknown_identities': len({rows[i]['source_label'] for i in unknown}),
            'unknown_source_groups': len({rows[i]['leakage_group'] for i in unknown}),
            'zero_known_query_gallery_identities': len(zero), 'excluded_gallery_identities': len(excluded)},
        'locked_roles_modified': False, 'selection_uses_scores_or_embeddings': False,
        'comparison_scope': 'same Query/order and same Gallery IDs within this panel only'}


def unit_rows(values):
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError('Complex vectors forbidden')
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError('Expected finite nonempty vector matrix')
    scale = np.max(np.abs(values), axis=1)
    if np.any(scale == 0):
        raise ValueError('Zero vector/prototype')
    scaled = values / scale[:, None]
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def rank_panel(rows, vectors, panel, registrations):
    if panel != build_panel(rows, panel.get('panel')):
        raise ValueError('Panel no longer matches metadata-only selection')
    if type(registrations) is not int or registrations not in panel['registration_counts']:
        raise ValueError('Invalid number of registrations')
    values = unit_rows(vectors)
    if len(values) != len(rows):
        raise ValueError('Embedding membership differs')
    prototypes = unit_rows(np.stack([values[panel['ordered_registration_indices'][label][:registrations]].mean(axis=0)
                                    for label in panel['gallery_ids']]))
    query = panel['query_indices']
    ranking = rank_embeddings(prototypes, panel['gallery_ids'], values[query],
                              [rows[i]['source_label'] for i in query])
    ranking.update(split='validation', query_row_indices=query,
                   cohort_id=panel['query_cohort_sha256'], panel=panel['panel'], registrations=registrations)
    return ranking


def score_only_policies(ranking, limits=LIMITS):
    if ranking.get('split') != 'validation':
        raise ValueError('Threshold selection requires explicit Validation')
    scores = np.asarray(ranking['top1_scores'])
    if (np.iscomplexobj(scores) or scores.ndim != 1 or not np.isfinite(scores).all()
            or np.any((scores < -1) | (scores > 1))):
        raise ValueError('Invalid cosine scores')
    correct, known = ranking['top1_correct'], ranking['is_known']
    accepted_metrics(np.ones(len(scores), dtype=bool), correct, known)
    candidates = np.unique(np.r_[-1., scores, np.nextafter(1., np.inf)])
    sweep = [{'score_threshold': float(threshold),
              **accepted_metrics(scores >= threshold, correct, known)} for threshold in candidates]
    policies = []
    for limit in limits:
        maximum = allowed_unknown_count(limit, int(np.count_nonzero(~known)))
        eligible = [row for row in sweep if row['unknown_accepted'] <= maximum]
        best = min(eligible, key=lambda r: (r['fnir'], -r['f1'], r['fpir'], -r['score_threshold']))
        policies.append({'fpir_limit': float(limit), 'score_threshold': best['score_threshold'],
            'method': 'score_only', 'maximum_unknown_accept_count': maximum,
            **{key: value for key, value in best.items() if key != 'score_threshold'}})
    return sweep, policies


def identity_results(rows, ranking, policy):
    accepted = ranking['top1_scores'] >= policy['score_threshold']
    query = ranking['query_row_indices']
    result = []
    for label in sorted(set(ranking['gallery_ids']) | set(ranking['query_ids'])):
        positions = [j for j, i in enumerate(query) if rows[i]['source_label'] == label]
        known = label in ranking['gallery_ids']
        count = len(positions)
        correct = int(np.count_nonzero(ranking['top1_correct'][positions]))
        correct_accept = int(np.count_nonzero(accepted[positions] & ranking['top1_correct'][positions]))
        ua = int(np.count_nonzero(accepted[positions])) if not known else 0
        result.append({'source_label': label, 'population': 'known' if known else 'unknown',
            'query_count': count, 'top1': correct / count if known and count else None,
            'mAP': float(np.mean(ranking['average_precision'][positions])) if known and count else None,
            'known_correct_accepted': correct_accept if known else None,
            'fnir': (count - correct_accept) / count if known and count else None,
            'unknown_accepted': ua if not known else None, 'fpir': ua / count if not known and count else None,
            'retained_gallery_without_known_query': known and not count})
    return result


def paired_changes(rows, before, after, before_policy, after_policy):
    if (before.get('split') != 'validation' or after.get('split') != 'validation'
            or before['query_row_indices'] != after['query_row_indices']
            or before['gallery_ids'] != after['gallery_ids'] or before['cohort_id'] != after['cohort_id']):
        raise ValueError('Paired comparison requires identical Gallery IDs and Query')
    ab = before['top1_scores'] >= before_policy['score_threshold']
    aa = after['top1_scores'] >= after_policy['score_threshold']
    cb, ca = before['top1_correct'] & ab, after['top1_correct'] & aa
    query = before['query_row_indices']
    result = []
    for label in sorted(set(before['gallery_ids']) | set(before['query_ids'])):
        pos = [j for j, i in enumerate(query) if rows[i]['source_label'] == label]
        known = label in before['gallery_ids']
        n = len(pos)
        topb, topa = before['top1_correct'][pos], after['top1_correct'][pos]
        apb, apa = before['average_precision'][pos], after['average_precision'][pos]
        result.append({'source_label': label, 'population': 'known' if known else 'unknown',
            'query_count': n, 'known_correct_accept_rescued': int(np.count_nonzero(~cb[pos] & ca[pos])) if known else None,
            'known_correct_accept_lost': int(np.count_nonzero(cb[pos] & ~ca[pos])) if known else None,
            'unknown_false_accept_rescued': int(np.count_nonzero(ab[pos] & ~aa[pos])) if not known else None,
            'unknown_new_false_accept': int(np.count_nonzero(~ab[pos] & aa[pos])) if not known else None,
            'top1_before': float(np.mean(topb)) if known and n else None,
            'top1_after': float(np.mean(topa)) if known and n else None,
            'top1_delta': float(np.mean(topa.astype(int) - topb.astype(int))) if known and n else None,
            'mAP_before': float(np.mean(apb)) if known and n else None,
            'mAP_after': float(np.mean(apa)) if known and n else None,
            'mAP_delta': float(np.mean(apa - apb)) if known and n else None,
            'known_correct_accept_delta': int(np.count_nonzero(ca[pos])) - int(np.count_nonzero(cb[pos])) if known else None,
            'unknown_accepted_delta': int(np.count_nonzero(aa[pos])) - int(np.count_nonzero(ab[pos])) if not known else None,
            'retained_gallery_without_known_query': known and not n})
    return result


def code_hashes():
    return {str(p.resolve()): sha256_file(p) for p in [Path(__file__),
        ROOT/'scripts/phase8_open_set.py', ROOT/'dinov2-carrier-baseline/retrieval_metrics.py',
        ROOT/'dinov2-carrier-baseline/v2_data.py']}


def verify_hashes(pins):
    for name, digest in pins.items():
        path = Path(name)
        if path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
            raise ValueError('Input/code SHA mismatch: ' + name)


def verify_fixed_run(run_dir):
    run_dir = Path(run_dir).resolve()
    pins = {str(run_dir / name): digest for name, digest in MODEL_PINS.items()}
    verify_hashes(pins)
    completed = read_json(run_dir / 'completed.json')
    if (completed.get('best_checkpoint') != 'epoch-003.pt'
            or completed.get('best_checkpoint_sha256') != MODEL_PINS['epoch-003.pt']):
        raise ValueError('Expected fixed Last2 seed42 epoch3 completion')
    return pins


def load_inputs(source_root, run_dir):
    model_pins = verify_fixed_run(run_dir)
    dataset = load_v2_dataset(BUNDLE, Path(source_root), expected_lock_sha256=LOCK,
                              repository_root=ROOT, verify_images=False)
    rows = dataset.rows_for('validation')
    if len(rows) != 282:
        raise ValueError('Locked Validation count differs')
    vector_path = Path(run_dir).resolve() / 'restored-validation.npz'
    vectors, provenance = load_validation_vectors(vector_path, rows,
        MODEL_PINS['restored-validation.npz'], MODEL_PINS['epoch-003.pt'])
    if vectors.shape != (282, 128):
        raise ValueError('Expected saved282x128 Last2 Validation vectors')
    lock = read_json(BUNDLE / 'dataset-lock.json')
    pins = {str((BUNDLE / 'dataset-lock.json').resolve()): LOCK, **model_pins}
    pins.update({str((BUNDLE / name).resolve()): digest for name, digest in lock['files'].items()})
    pins.update({str((ROOT / name).resolve()): digest for name, digest in lock.get('external_files', {}).items()})
    overlay = OLD_RESULTS / 'gallery-overlays.json'
    if sha256_file(overlay) != OLD_OVERLAY_SHA:
        raise ValueError('Prior Phase9 Gallery overlay pin differs')
    pins[str(overlay.resolve())] = OLD_OVERLAY_SHA
    predictions = OLD_RESULTS / 'query-predictions.csv'
    pins[str(predictions.resolve())] = sha256_file(predictions)
    prior = read_json(overlay)
    orders = registration_orders(rows)
    old_promoted = [order[1] for order in orders.values()]
    first = [order[0] for order in orders.values()]
    if (prior['reduced_single']['promoted_indices'] != old_promoted
            or prior['reduced_mean2']['gallery_indices'] != sorted(first + old_promoted)):
        raise ValueError('Nested second registration differs from existing Phase9 selection')
    return rows, vectors, provenance, pins


def output_path(path):
    output = Path(path).resolve()
    if output == NAMESPACE.resolve() or not output.is_relative_to(NAMESPACE.resolve()) or output.exists():
        raise ValueError('Use a fresh result subdirectory inside the registration-count namespace')
    return output


def fresh_output(path):
    output = output_path(path)
    output.mkdir(parents=True, exist_ok=False)
    return output


def prepare(source_root, run_dir, output):
    output_path(output)
    sources = code_hashes()
    rows, _, provenance, inputs = load_inputs(source_root, run_dir)
    panels = {name: build_panel(rows, name) for name in PANEL_MAXIMA}
    for name, panel in panels.items():
        c = panel['counts']
        actual = tuple(c[k] for k in ('gallery_identities', 'known_queries', 'unknown_queries',
                                     'zero_known_query_gallery_identities', 'excluded_gallery_identities'))
        if actual != EXPECTED[name]:
            raise ValueError('Preflight panel count mismatch: ' + name)
    orders = registration_orders(rows)
    eligibility = [{'source_label': label, 'distinct_views': len(order),
        'eligible_main3': len(order) >= 3, 'eligible_auxiliary4': len(order) >= 4,
        'main3_known_queries': sum(rows[i]['source_label'] == label for i in panels['main3']['query_indices']) if label in panels['main3']['gallery_ids'] else None,
        'auxiliary4_known_queries': sum(rows[i]['source_label'] == label for i in panels['auxiliary4']['query_indices']) if label in panels['auxiliary4']['gallery_ids'] else None}
        for label, order in orders.items()]
    preflight = {'schema': 'registration-count-preflight-v1', 'canonical_validation_images': len(rows),
        'canonical_counts': {role: sum(r['role'] == role for r in rows) for role in ('gallery','query_known','query_unknown')},
        'panels': {name: panel['counts'] for name, panel in panels.items()},
        'gallery_query_raw_pixel_view_overlap': 0, 'original_phase9_second_registration_selection_identical': True,
        'embedding_validation': provenance, 'model_inference_calls': 0, 'training_calls': 0,
        'image_decoding_calls': 0, 'analysis_image_reads': 0, 'test_features_or_results_used': False,
        'metadata_only_eligibility_selection': True, 'ranking_or_new_threshold_selection_performed': False}
    plan = {'schema': 'registration-count-analysis-plan-v1', 'date_seoul': '2026-11-20',
        'source_root': str(Path(source_root).resolve()), 'run_dir': str(Path(run_dir).resolve()),
        'dataset_lock_sha256': LOCK, 'checkpoint_sha256': MODEL_PINS['epoch-003.pt'],
        'input_sha256': inputs, 'code_sha256': sources,
        'canonical_validation_rows_sha256': digest_json(rows), 'panels': panels,
        'fpir_limits': list(LIMITS), 'method': 'score_only',
        'prototype': 'L2-normalize every saved image vector; arithmetic mean; L2-normalize mean',
        'registration_selection': 'original locked Gallery first; distinct Known view groups in ascending(rawSHA,path) order; preserves original second registration',
        'threshold_selection': ['min_fnir','max_identity_f1','min_fpir','max_score_threshold'],
        'threshold_candidates': 'unique Validation top1 scores plus -1 and nextafter(1,+inf)',
        'cross_panel_metrics_directly_comparable': False,
        'same_validation_calibration_and_evaluation_is_not_independent_Test': True,
        'existing_single_double_experiment_runners_reexecuted': False,
        'single_double_scope': 'allowed metric/prototype reranking of preserved vectors on new common panels; prior full64-ID experiment not rerun',
        'prior_saved_top1_reuse': 'verify retained old winners/score pairs only; original results lack full score matrices',
        'test_results_used': False, 'new_model_inference_allowed': False,
        'new_training_allowed': False, 'image_decoding_allowed': False,
        'production_recommended': False, 'preflight_sha256': digest_json(preflight)}
    verify_hashes(inputs); verify_hashes(sources)
    destination = fresh_output(output)
    write_json(destination / 'preflight.json', preflight)
    write_json(destination / 'analysis-plan.json', plan)
    write_csv(destination / 'eligibility.csv', eligibility)
    write_json(destination / 'plan-receipt.json', {'analysis_plan_sha256': sha256_file(destination/'analysis-plan.json'),
        'preflight_sha256': sha256_file(destination/'preflight.json'), 'eligibility_sha256': sha256_file(destination/'eligibility.csv'),
        'analysis_has_not_run': True})
    return {'plan_path': str(destination/'analysis-plan.json'), 'plan_sha256': sha256_file(destination/'analysis-plan.json'),
            'preflight_path': str(destination/'preflight.json'), 'panels': preflight['panels']}


def verify_old_top1_pairs(rows, ranking, registrations):
    mode = {1: 'reduced_single', 2: 'reduced_mean2'}[registrations]
    with (OLD_RESULTS/'query-predictions.csv').open(newline='', encoding='utf-8') as stream:
        old = {row['relative_path']: row for row in csv.DictReader(stream) if row['gallery_protocol'] == mode}
    checked, removed = 0, 0
    for j, i in enumerate(ranking['query_row_indices']):
        row = old.get(rows[i]['relative_path'])
        if row is None:
            raise ValueError('New common Query absent from stored Phase9 reduced cohort')
        if row['predicted_id'] not in ranking['gallery_ids']:
            removed += 1
            continue
        if (row['predicted_id'] != ranking['top1_ids'][j]
                or not np.isclose(float(row['top1_score']), ranking['top1_scores'][j], atol=2e-12, rtol=0)):
            raise ValueError('Retained prior Top1 ID/score pair differs')
        checked += 1
    return {'checked_retained_prior_winner_pairs': checked,
            'prior_winner_removed_by_new_gallery_queries': removed,
            'old_full_gallery_experiment_reexecuted': False}


def analyze(plan_path, output, expected_plan_sha256=None):
    output_path(output)
    started = time.perf_counter()
    plan_path = Path(plan_path).resolve(strict=True)
    plan = read_json(plan_path)
    if (plan.get('schema') != 'registration-count-analysis-plan-v1'
            or plan.get('dataset_lock_sha256') != LOCK or plan.get('method') != 'score_only'
            or plan.get('fpir_limits') != list(LIMITS)
            or plan.get('new_model_inference_allowed') is not False
            or plan.get('test_results_used') is not False):
        raise ValueError('Invalid Validation-only analysis plan')
    plan_sha = sha256_file(plan_path)
    if expected_plan_sha256 is not None and plan_sha != expected_plan_sha256:
        raise ValueError('Trusted analysis plan SHA differs')
    receipt = read_json(plan_path.parent/'plan-receipt.json')
    if receipt['analysis_plan_sha256'] != plan_sha:
        raise ValueError('Analysis plan differs from prepare receipt')
    if (sha256_file(plan_path.parent/'preflight.json') != receipt['preflight_sha256']
            or sha256_file(plan_path.parent/'eligibility.csv') != receipt['eligibility_sha256']
            or digest_json(read_json(plan_path.parent/'preflight.json')) != plan['preflight_sha256']):
        raise ValueError('Prepared preflight or eligibility artifact changed')
    verify_hashes(plan['code_sha256']); verify_hashes(plan['input_sha256'])
    rows, vectors, provenance, current_inputs = load_inputs(plan['source_root'], plan['run_dir'])
    if (current_inputs != plan['input_sha256'] or digest_json(rows) != plan['canonical_validation_rows_sha256']
            or code_hashes() != plan['code_sha256']
            or plan['panels'] != {name: build_panel(rows, name) for name in PANEL_MAXIMA}):
        raise ValueError('Plan membership/source-code/input binding changed')
    retrieval, operating, sweeps, identities, changes, perquery = [], [], [], [], [], []
    results, policies, old_checks = {}, {}, {}
    for name, panel in plan['panels'].items():
        for count in panel['registration_counts']:
            rank = rank_panel(rows, vectors, panel, count)
            results[name, count] = rank
            prefix = {'panel': name, 'registrations': count}
            retrieval.append({**prefix, 'gallery_identities': len(rank['gallery_ids']),
                'known_queries': rank['known_query_count'], 'unknown_queries': rank['unknown_query_count'],
                'top1': rank['top1_accuracy'], 'mAP': rank['mAP']})
            sweep, selected = score_only_policies(rank)
            sweeps.extend({**prefix, **item} for item in sweep)
            if count <= 2:
                old_checks[f'{name}/{count}'] = verify_old_top1_pairs(rows, rank, count)
            for policy in selected:
                limit = policy['fpir_limit']; policies[name, count, limit] = policy
                operating.append({**prefix, **policy})
                identities.extend({**prefix, 'fpir_limit': limit, **item} for item in identity_results(rows, rank, policy))
                accepted = rank['top1_scores'] >= policy['score_threshold']
                columns = {label: j for j, label in enumerate(rank['gallery_ids'])}
                for j, i in enumerate(rank['query_row_indices']):
                    row = rows[i]; known = bool(rank['is_known'][j])
                    true_rank = int(np.flatnonzero(rank['order'][j] == columns[row['source_label']])[0]) + 1 if known else None
                    perquery.append({**prefix, 'fpir_limit': limit, 'row_index': i,
                        **{k: row[k] for k in ('source_label','relative_path','role')},
                        'predicted_id': rank['top1_ids'][j], 'score': float(rank['top1_scores'][j]),
                        'true_rank': true_rank, 'average_precision': float(rank['average_precision'][j]) if known else None,
                        'accepted': bool(accepted[j]), 'correct_accept': bool(accepted[j] and rank['top1_correct'][j])})
        comparisons = [(2, 3)] + ([(3, 4)] if name == 'auxiliary4' else [])
        for previous, current in comparisons:
            for limit in LIMITS:
                changes.extend({'panel': name, 'from_registrations': previous, 'to_registrations': current,
                    'fpir_limit': limit, **item} for item in paired_changes(rows,
                    results[name, previous], results[name, current], policies[name, previous, limit], policies[name, current, limit]))
    verify_hashes(plan['input_sha256']); verify_hashes(plan['code_sha256'])
    if sha256_file(plan_path) != plan_sha:
        raise ValueError('Analysis plan changed while calculating')
    destination = fresh_output(output)
    tables = {'retrieval.csv': retrieval, 'operating-points.csv': operating, 'threshold-sweep.csv': sweeps,
              'id-results.csv': identities, 'paired-changes.csv': changes, 'per-query.csv': perquery}
    for filename, values in tables.items():
        write_csv(destination/filename, values)
    context = {'schema': 'registration-count-analysis-context-v1', 'plan_path': str(plan_path),
        'plan_sha256': plan_sha, 'input_sha256': plan['input_sha256'], 'code_sha256': plan['code_sha256'],
        'saved_validation_vectors': provenance, 'numpy_version': np.__version__,
        'analysis_device': 'local CPU NumPy on saved vectors; no new model/MPS inference',
        'prior_saved_top1_pair_checks': old_checks,
        'model_inference_calls': 0, 'embedding_generation_calls': 0, 'training_calls': 0,
        'image_decoding_calls': 0, 'analysis_image_reads': 0, 'test_features_or_results_used': False,
        'paid_gpu_used': False, 'existing_single_double_experiment_runners_reexecuted': False,
        'single_double_metrics_reaggregated_from_saved_vectors_only': True,
        'code_and_inputs_before_after_sha256_identical': True,
        'calibration_scope': 'Validation-selected checkpoint, same Validation threshold fit/evaluation; not independent Test',
        'wall_seconds': time.perf_counter()-started}
    write_json(destination/'context.json', context)
    summary = {'schema': 'registration-count-summary-v1', 'complete': True,
        'plan_sha256': plan_sha, 'panels': {name: p['counts'] for name,p in plan['panels'].items()},
        'retrieval': retrieval, 'operating_points': operating,
        'artifact_sha256': {p.name: sha256_file(p) for p in sorted(destination.iterdir()) if p.is_file()},
        'cross_panel_metrics_directly_comparable': False, 'independent_test_completed': False,
        'production_recommended': False, 'model_inference_calls': 0, 'training_calls': 0,
        'image_decoding_calls': 0, 'test_features_or_results_used': False,
        'model_checkpoint_sha256': MODEL_PINS['epoch-003.pt'], 'dataset_lock_sha256': LOCK}
    write_json(destination/'summary.json', summary)
    return {'results_path': str(destination), 'summary_sha256': sha256_file(destination/'summary.json'),
            'retrieval_rows': len(retrieval), 'operating_points': len(operating), 'complete': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    p = subs.add_parser('prepare', help='Validate and seal metadata-only comparison conditions')
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p = subs.add_parser('analyze', help='Reaggregate preserved Validation vectors under prepared conditions')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--expected-plan-sha256', required=True, help='Trusted SHA recorded after reviewing prepare output')
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.source_root, args.run_dir, args.output) if args.command == 'prepare' else analyze(args.plan, args.output, args.expected_plan_sha256)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
