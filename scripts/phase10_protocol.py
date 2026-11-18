"""Metadata-only pre-Test protocol for the fixed Last2 v2 one-shot evaluation.

No images, vectors, tensors, scores, threshold fitting, or inference are read.
The original v2 role manifest remains immutable; enrollment is a separate overlay.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dinov2-carrier-baseline'))
from v2_data import LEGACY_TEST_LABELS, sha256_file

LOCK_SHA256 = '519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3'
CHECKPOINT_SHA256 = '97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973'
CONFIG_SHA256 = '2defcc0370d8d07cc5a3d7b8884c472c1351947bd679682ac8f194d4312a147e'
VALIDATION_POLICY_SHA256 = '397a909a41d71bdf4c347f033d27a9b1796090a6a218c590d84480eed96499ba'
MODES = ('locked_single', 'reduced_single', 'reduced_mean2')
EXPECTED_TEST_COUNTS = {'images': 289, 'ids': 81, 'gallery_identities': 64,
                        'gallery_images': 64, 'known_queries': 166, 'unknown_queries': 59}


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in '0123456789abcdef' for c in value))


def _rows(rows, partition):
    if not isinstance(rows, list) or not rows:
        raise ValueError('Need nonempty canonical row list')
    for row in rows:
        if (not isinstance(row, dict) or row.get('partition') != partition
                or any(not isinstance(row.get(k), str) or not row[k] for k in
                       ('relative_path', 'source_label', 'leakage_group', 'view_group'))
                or any(not _sha(row.get(k)) for k in ('raw_sha256', 'pixel_sha256'))):
            raise ValueError('Invalid canonical partition/media metadata')
    for key in ('relative_path', 'raw_sha256', 'pixel_sha256'):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError('Duplicate canonical media: ' + key)


def threshold_spec():
    """Exactly the Validation-fixed Score-only rules; never fitted on Test."""
    single = [(0.05, 0.7094194513137506), (0.10, 0.6890006260622897)]
    mean2 = [(0.05, 0.7254211227258719), (0.10, 0.7070059653125683)]
    return {mode: [{'fpir_target': target, 'score_threshold': threshold,
                    'margin_threshold': 0.0, 'method': 'score_only'}
                   for target, threshold in (mean2 if mode == 'reduced_mean2' else single)]
            for mode in MODES}


def build_test_overlays(rows, *, fixed_counts=True):
    """Use deterministic Phase8 min-rawSHA promotion and matched Query removal.

    An ID with only one original Known Query still remains a Gallery distractor
    in both methods. It has zero matched Known Query and an explicit reason;
    neither a replacement image nor a score-based enrollment choice is allowed.
    """
    _rows(rows, 'test')
    if any(r.get('role') not in {'gallery', 'query_known', 'query_unknown'} for r in rows):
        raise ValueError('Invalid Test role')
    gi = [i for i, r in enumerate(rows) if r['role'] == 'gallery']
    known = [i for i, r in enumerate(rows) if r['role'] == 'query_known']
    unknown = [i for i, r in enumerate(rows) if r['role'] == 'query_unknown']
    labels = [rows[i]['source_label'] for i in gi]
    if len(labels) < 2 or len(labels) != len(set(labels)) or not known or not unknown:
        raise ValueError('Need unique Gallery identities and Known/Unknown Queries')
    if (any(rows[i]['source_label'] not in labels for i in known)
            or any(rows[i]['source_label'] in labels for i in unknown)):
        raise ValueError('Known/Unknown enrollment differs from locked roles')
    grouped = defaultdict(list)
    for i in known:
        grouped[rows[i]['source_label']].append(i)
    if set(grouped) != set(labels):
        raise ValueError('Every locked Gallery ID must have a Known Query')
    counts = {'images': len(rows), 'ids': len({r['source_label'] for r in rows}),
              'gallery_identities': len(labels), 'gallery_images': len(gi),
              'known_queries': len(known), 'unknown_queries': len(unknown)}
    if fixed_counts and counts != EXPECTED_TEST_COUNTS:
        raise ValueError('Fixed v2 Test81 IDs/289 images/counts changed')
    promoted = [min(grouped[label], key=lambda i: (rows[i]['raw_sha256'], rows[i]['relative_path']))
                for label in sorted(labels)]
    promoted_groups = {rows[i]['view_group'] for i in promoted}
    removed = [i for i in known if rows[i]['view_group'] in promoted_groups]
    reduced_known = [i for i in known if i not in removed]
    if not reduced_known:
        raise ValueError('No Known Query remains for paired registration comparison')
    protocols = {}
    for mode in MODES:
        current_known = known if mode == 'locked_single' else reduced_known
        queries = sorted(current_known + unknown)
        gallery = sorted(gi + (promoted if mode == 'reduced_mean2' else []))
        for key in ('relative_path', 'raw_sha256', 'pixel_sha256', 'view_group'):
            if {rows[i][key] for i in gallery} & {rows[i][key] for i in queries}:
                raise ValueError('Gallery/Query exact or repeated-view leakage: ' + key)
        known_groups = {rows[i]['leakage_group'] for i in gallery + current_known}
        if known_groups & {rows[i]['leakage_group'] for i in unknown}:
            raise ValueError('Unknown shares known/enrolled source component')
        binding = [{key: rows[i][key] for key in
                    ('relative_path', 'raw_sha256', 'pixel_sha256', 'view_group', 'source_label')}
                   for i in queries]
        exclusions = []
        if mode != 'locked_single':
            for label in sorted(labels):
                remaining = [i for i in current_known if rows[i]['source_label'] == label]
                if not remaining:
                    exclusions.append({'source_label': label,
                        'reason': 'no_independent_known_query_after_second_registration_view_removed',
                        'original_known_query_count': len(grouped[label]),
                        'excluded_known_query_indices': [i for i in removed if rows[i]['source_label'] == label],
                        'excluded_from_known_query_metrics': True, 'retained_as_gallery_identity': True,
                        'supplemented_images': 0})
        protocols[mode] = {'schema': 'phase10-test-gallery-overlay-v1', 'mode': mode,
            'partition': 'test', 'locked_roles_modified': False,
            'enrollment_selection_uses_scores': False, 'gallery_indices': gallery,
            'query_indices': queries, 'promoted_indices': [] if mode == 'locked_single' else promoted,
            'excluded_query_indices': [] if mode == 'locked_single' else removed,
            'cohort_id': json_digest(binding), 'id_exclusion_reasons': exclusions,
            'counts': {'gallery_identities': len(labels), 'gallery_images': len(gallery),
                       'known_queries': len(current_known), 'known_query_identities': len({rows[i]['source_label'] for i in current_known}),
                       'unknown_queries': len(unknown), 'unknown_identities': len({rows[i]['source_label'] for i in unknown}),
                       'unknown_source_groups': len({rows[i]['leakage_group'] for i in unknown}),
                       'queries': len(queries), 'promoted_images': 0 if mode == 'locked_single' else len(promoted),
                       'excluded_query_images': 0 if mode == 'locked_single' else len(removed),
                       'identities_with_no_remaining_known_query': len(exclusions)},
            'comparison_role': 'context_only_original_query_cohort' if mode == 'locked_single' else 'primary_matched_query_comparison'}
    a, b = protocols['reduced_single'], protocols['reduced_mean2']
    if a['query_indices'] != b['query_indices'] or a['cohort_id'] != b['cohort_id']:
        raise ValueError('Paired Query cohorts differ')
    return protocols


def audit_split_leakage(all_rows, protocol):
    """Check declared graph/media separation, never physical/source omniscience."""
    if not isinstance(all_rows, list) or {r.get('partition') for r in all_rows} != {'train', 'validation', 'test'}:
        raise ValueError('Need all three canonical v2 partitions')
    split_rows = {s: [r for r in all_rows if r['partition'] == s] for s in ('train', 'validation', 'test')}
    for split, rows in split_rows.items():
        _rows(rows, split)
    intersections = {}
    for left, right in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        values = {key: sorted({r[key] for r in split_rows[left]} & {r[key] for r in split_rows[right]})
                  for key in ('source_label', 'relative_path', 'raw_sha256', 'pixel_sha256', 'view_group', 'leakage_group')}
        if any(values.values()):
            raise ValueError('Train/Validation/Test identity/media/source-component leakage')
        intersections[left + '__' + right] = values
    required = {'reserved_source_labels', 'reserved_leakage_groups', 'reserved_raw_sha256',
                'reserved_pixel_sha256', 'leakage_groups'}
    if not isinstance(protocol, dict) or not required <= set(protocol):
        raise ValueError('Need verified reservation/source metadata')
    reserved = set(protocol['reserved_source_labels'])
    if not (set(LEGACY_TEST_LABELS) | {'C09', 'C10'}) <= reserved:
        raise ValueError('Old Phase5 Test or physical reservations missing')
    graph = protocol['leakage_groups']
    denied_groups = set(protocol['reserved_leakage_groups']) | {graph[label] for label in reserved if label in graph}
    denied_raw, denied_pixel = set(protocol['reserved_raw_sha256']), set(protocol['reserved_pixel_sha256'])
    for row in all_rows:
        if (graph.get(row['source_label']) != row['leakage_group']
                or row['source_label'] in reserved or row['leakage_group'] in denied_groups
                or row['raw_sha256'] in denied_raw or row['pixel_sha256'] in denied_pixel):
            raise ValueError('Reserved/connected evaluation data or undeclared source group entered v2')
    return {'partition_intersections': intersections,
            'legacy_phase5_test_identities_and_declared_components_excluded': True,
            'identified_physical_reservations_excluded': ['C09', 'C10'],
            'physical_carriers_reserved': 5, 'unmapped_physical_reservation_slots': 3,
            'all_five_physical_exclusion_proven': False,
            'scope': 'known locked proxy/source/product/duplicate graph and raw/pixel/view separation',
            'same_identity_gallery_query_source_group_overlap_expected': True,
            'physical_identity_globally_verified': False,
            'source_independence_globally_verified': False}


def validate_validation_thresholds(policy_path=None, operating_path=None):
    policy_path = Path(policy_path or ROOT / 'experiments/phase9-multigallery-2026-11-18/development-registration-policy-lock.json')
    operating_path = Path(operating_path or ROOT / 'experiments/phase9-multigallery-2026-11-18/results-v1/operating-points.csv')
    if policy_path.is_symlink() or sha256_file(policy_path) != VALIDATION_POLICY_SHA256:
        raise ValueError('Phase9 Validation policy SHA pin changed')
    policy = json.loads(policy_path.read_text())
    expected_csv = policy['input_file_sha256']['results-v1/operating-points.csv']
    if operating_path.is_symlink() or sha256_file(operating_path) != expected_csv:
        raise ValueError('Phase9 Validation operating-point CSV pin changed')
    if (policy['dataset_lock_sha256'] != LOCK_SHA256
            or policy['model'] != {'family': 'last2', 'seed': 42, 'epoch': 3, 'checkpoint_sha256': CHECKPOINT_SHA256}
            or policy['primary_rejection'] != 'score_only'):
        raise ValueError('Validation policy is not the fixed Last2 Score-only candidate')
    with operating_path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    spec = threshold_spec()
    for mode in MODES:
        for point in spec[mode]:
            matches = [r for r in rows if r['gallery_protocol'] == mode and r['method'] == 'score_only'
                       and float(r['fpir_limit']) == point['fpir_target']]
            if (len(matches) != 1 or float(matches[0]['score_threshold']) != point['score_threshold']
                    or float(matches[0]['margin_threshold']) != 0.0):
                raise ValueError('Fixed threshold differs from Validation evidence')
    return {'policy_file_sha256': VALIDATION_POLICY_SHA256, 'operating_points_file_sha256': expected_csv,
            'threshold_origin': 'Phase9 preserved Validation-only operating points; no Test fitting',
            'test_threshold_adjustment_allowed': False,
            'target_is_not_test_fpir_guarantee': True}


def build_evaluation_protocol(dataset, model_pins, code_sha256, *, validation_policy_path=None,
                              validation_operating_path=None):
    """Construct deterministic, score-free normative protocol before inference."""
    if (dataset.lock_sha256 != LOCK_SHA256 or not isinstance(model_pins, dict)
            or model_pins.get('checkpoint_sha256') != CHECKPOINT_SHA256
            or model_pins.get('config_sha256') != CONFIG_SHA256
            or not isinstance(code_sha256, dict) or not code_sha256
            or any(not isinstance(k, str) or not k or not _sha(v) for k, v in code_sha256.items())):
        raise ValueError('Fixed dataset/model/code artifact pins are missing or changed')
    # Parent binds nested base-artifact, runtime and inference settings here.
    # Required checkpoint/config pins remain exact; all nested values must be
    # serializable finite JSON rather than only flat SHA strings.
    try:
        json_digest(model_pins)
    except (TypeError, ValueError) as exc:
        raise ValueError('Model/runtime bindings must be finite JSON') from exc
    data_protocol = dataset.protocol
    if (data_protocol.get('auxiliary_physical_instances_reserved') != 5
            or data_protocol.get('auxiliary_unmapped_reservation_slots') != 3):
        raise ValueError('Physical reservation status changed without evidence')
    if ('preprocessing' in model_pins
            and model_pins['preprocessing'] != data_protocol['preprocessing']):
        raise ValueError('Model and pinned v2 preprocessing differ')
    rows = dataset.rows_for('test')
    overlays = build_test_overlays(rows)
    leak_audit = audit_split_leakage(dataset.rows, data_protocol)
    evidence = validate_validation_thresholds(validation_policy_path, validation_operating_path)
    return {'schema': 'mycarrier-phase10-fixed-v2-test-protocol-v1',
        'status': 'PRETEST_PROTOCOL', 'prepared_without_test_inference': True,
        'user_authorized_scope': 'One final fixed v2 Proxy Test evaluation for Last2 seed42 epoch3, single vs mean2; old Phase5 Test stays protected',
        'dataset_lock_sha256': LOCK_SHA256, 'model_checkpoint_sha256': CHECKPOINT_SHA256,
        'model': {'family': 'last2', 'seed': 42, 'epoch': 3,
                  'checkpoint_sha256': CHECKPOINT_SHA256, 'artifacts': dict(model_pins)},
        'test_rows_sha256': json_digest(rows), 'test_rows': rows,
        'test_counts': dict(EXPECTED_TEST_COUNTS), 'gallery_protocols': overlays,
        'thresholds': threshold_spec(), 'validation_threshold_evidence': evidence,
        'preprocessing': data_protocol['preprocessing'],
        'preprocessing_sha256': json_digest(data_protocol['preprocessing']),
        'code_sha256': dict(code_sha256), 'leakage_verification': leak_audit,
        'prototype': 'L2-normalized mean of per-image L2-normalized registration vectors; one prototype per ID',
        'primary_modes': ['reduced_single', 'reduced_mean2'],
        'context_only_modes': ['locked_single'],
        'enrollment_selection': 'Minimum raw SHA256 then relative path among locked Known Queries per ID, matching Phase8/9; score-free',
        'paired_query_rule': 'Remove promoted photo and its repeated view group from both primary Query cohorts; no invented supplements',
        'threshold_rule': 'Fixed Validation Score-only thresholds; accept top1 cosine >= threshold; no Test sweep/fitting/margin/model or Gallery-policy reselection',
        'metric_definitions': {'top1': 'Known Query correct top1 / Known Query count',
            'mAP': 'Known Query mean reciprocal rank of true ID among identity prototypes',
            'F1': 'identity 2TP/(2TP+FP+FN); accepted wrong Known contributes to FP and FN',
            'FPIR': 'Unknown accepted / Unknown Query count',
            'FNIR': 'Known rejected or accepted with wrong identity / Known Query count'},
        'evaluation_once': True, 'inference_population': 'all289 locked Test images once, shared vectors for both Gallery methods',
        'result_integrity_recovery': 'Verify and analyze saved vectors/results only; never regenerate Test features after claim',
        'prohibited': ['model_training', 'model_or_threshold_tuning', 'test_threshold_sweep',
                       'margin_policy', 'old_phase5_test_execution', 'paid_gpu', 'original_or_v2_lock_changes'],
        'claim_limits': ['Fixed unseen proxy Test is not newly independent physical/session/photographer capture',
                         'Unknown original web provenance remains incompletely verified',
                         'Proxy Test results are not airport deployment performance',
                         'Five physical carriers remain reserved, three source IDs unmapped']}


def validate_evaluation_protocol(value, dataset, *, validation_policy_path=None, validation_operating_path=None):
    if not isinstance(value, dict):
        raise ValueError('Expected normative protocol object')
    try:
        expected = build_evaluation_protocol(dataset, value['model']['artifacts'], value['code_sha256'],
            validation_policy_path=validation_policy_path, validation_operating_path=validation_operating_path)
    except (KeyError, TypeError) as exc:
        raise ValueError('Incomplete protocol artifact binding') from exc
    if value != expected:
        raise ValueError('Frozen protocol differs from canonical metadata or fixed conditions')
    return {'canonical_protocol_sha256': json_digest(expected), 'normative_conditions_verified': True,
            'test_score_or_feature_reads': 0, 'model_inference_calls': 0}
