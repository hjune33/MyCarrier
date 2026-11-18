"""Metadata-only preparation gate for a future, separately approved evaluation.

Does not import a model, inspect images, fit thresholds, or execute either Test.
Declared reviews are checked for completeness/binding, not verified as facts.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

CHECKPOINT_SHA256 = '97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973'
V2_LOCK_SHA256 = '519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3'
SCHEMA = 'carrier-phase9-independent-preparation-v1'
PROTECTED_SCOPES = ('all_v2_ids_and_source_components', 'all_phase5_test_ids_and_source_components',
                    'all_historical_development_ids_and_source_components', 'all_five_physical_reservations')
PROTECTED_KEYS = ('physical_id', 'source_identity_id', 'source_component', 'raw_sha256', 'pixel_sha256', 'view_group')
REVIEW_GATES = ('physical_identity', 'source_provenance', 'rights', 'consent', 'privacy', 'non_synthetic_origin')


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def is_sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def nonempty(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def zero_error_upper_bound(population, confidence=.95):
    """One-sided binomial bound; requires genuinely independent Bernoulli trials."""
    if (type(population) is not int or population < 1 or isinstance(confidence, bool)
            or not isinstance(confidence, (int, float)) or not 0 < confidence < 1):
        raise ValueError('Need a positive independent trial count and confidence in (0,1)')
    return -math.expm1(math.log1p(-confidence) / population)


def prepare_known_protection(rows, protocol, reservation_metadata, input_sha256):
    """Build conservative exclusions from already verified metadata, never media.

    Caller must first load the pinned v2 bundle with verify_images=False. This
    extends exclusion to every observed source label in its graph, including
    unadopted IDs, while retaining unresolved physical/web-source limitations.
    """
    required = {'leakage_groups', 'reserved_source_labels', 'historical_development_source_labels',
                'reserved_leakage_groups', 'reserved_raw_sha256', 'reserved_pixel_sha256'}
    if (not rows or not required <= set(protocol) or not isinstance(protocol['leakage_groups'], dict)
            or not input_sha256 or any(not is_sha(value) for value in input_sha256.values())):
        raise ValueError('Known protection requires verified nonempty metadata and input pins')
    blocked = {key: set() for key in PROTECTED_KEYS}
    blocked['source_identity_id'].update(protocol['leakage_groups'])
    blocked['source_identity_id'].update(protocol['reserved_source_labels'])
    blocked['source_identity_id'].update(protocol['historical_development_source_labels'])
    blocked['source_component'].update(protocol['leakage_groups'].values())
    blocked['source_component'].update(protocol['reserved_leakage_groups'])
    blocked['raw_sha256'].update(protocol['reserved_raw_sha256'])
    blocked['pixel_sha256'].update(protocol['reserved_pixel_sha256'])
    for row in rows:
        blocked['source_identity_id'].add(row['source_label'])
        for target, source in (('source_component', 'leakage_group'), ('raw_sha256', 'raw_sha256'),
                               ('pixel_sha256', 'pixel_sha256'), ('view_group', 'view_group')):
            blocked[target].add(row[source])
    entries = reservation_metadata.get('entries', [])
    for entry in entries:
        for target, sources in {
                'physical_id': ('physical_instance_id',), 'source_identity_id': ('source_label',),
                'source_component': ('leakage_group_id', 'source_group_id', 'product_model_id'),
                'raw_sha256': ('sha256',), 'pixel_sha256': ('pixel_sha256', 'view_pixel_sha256'),
                'view_group': ('duplicate_view_group_id',)}.items():
            for source in sources:
                value = entry.get(source)
                if nonempty(value):
                    blocked[target].add(value)
    known_reserved = reservation_metadata.get('physical_final_evaluation', {}).get('known_source_labels', [])
    # Source labels are reserved aliases, not newly verified physical mappings.
    blocked['physical_id'].update(known_reserved)
    blocked['source_identity_id'].update(known_reserved)
    for key in ('raw_sha256', 'pixel_sha256'):
        if any(not is_sha(value) for value in blocked[key]):
            raise ValueError('Malformed known protected digest')
    receipt = {'schema': 'carrier-phase9-known-protection-derivation-v1',
               'method': 'v2 pinned metadata loader verify_images=False; union all observed labels, declared graph groups, v2 raw/pixel/view and prior reservation metadata',
               'input_file_sha256': dict(input_sha256), 'dataset_lock_sha256': V2_LOCK_SHA256,
               'v2_metadata_rows': len(rows), 'v2_metadata_ids': len({r['source_label'] for r in rows}),
               'observed_graph_source_labels': len(protocol['leakage_groups']),
               'known_exclusion_value_counts': {key: len(values) for key, values in blocked.items()},
               'all_v2_and_historical_declared_source_components_collected': True,
               'physical_identity_globally_verified': False, 'unknown_web_source_independence_verified': False,
               'physical_source_id_unmapped_reservations': protocol.get('auxiliary_unmapped_reservation_slots'),
               'test_image_reads': 0, 'test_features_or_results_read': False, 'model_execution': False,
               'limitation': 'Known metadata exclusion only. Three physical reservations remain unmapped; aliases and undiscovered internet provenance require human review.'}
    coverage = {key: key != 'all_five_physical_reservations' for key in PROTECTED_SCOPES}
    registry = {'schema': 'carrier-phase9-protected-registry-v1', 'v2_lock_sha256': V2_LOCK_SHA256,
                'coverage': coverage, 'coverage_review_sha256': json_digest(receipt),
                'coverage_scope': 'Known proxy/source labels and declared source graph only, not globally proven physical identities or original web provenance',
                'blocked_values': {key: sorted(values) for key, values in blocked.items()},
                'full_physical_reservation_exclusion_verified': False,
                'derivation_receipt_canonical_sha256': json_digest(receipt)}
    return registry, receipt


def prepare_known_main(argv):
    parser = argparse.ArgumentParser(description='Derive known protection from locked metadata only; never image/model I/O')
    parser.add_argument('--repository-root', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True, help='Passed to metadata loader; no image reads')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error('Use a fresh output directory')
    sys.path.insert(0, str(args.repository_root / 'dinov2-carrier-baseline'))
    from v2_data import load_v2_dataset, sha256_file
    dataset = load_v2_dataset(args.bundle, args.source_root, expected_lock_sha256=V2_LOCK_SHA256,
                              repository_root=args.repository_root, verify_images=False)
    lock_path = args.bundle / 'dataset-lock.json'
    lock = json.loads(lock_path.read_text())
    reservation_rel = 'audits/2026-11-18/evaluation-reservation-denylist.json'
    reservation_path = args.repository_root / reservation_rel
    expected = lock['external_files'][reservation_rel]
    raw_reservation = reservation_path.read_bytes()
    if hashlib.sha256(raw_reservation).hexdigest() != expected:
        parser.error('Reservation metadata differs from trusted v2 lock')
    inputs = {str(lock_path): sha256_file(lock_path),
              **{str(args.bundle / rel): digest for rel, digest in lock['files'].items()},
              **{str(args.repository_root / rel): digest for rel, digest in lock['external_files'].items()},
              str(Path(__file__).resolve()): sha256_file(Path(__file__))}
    registry, receipt = prepare_known_protection(dataset.rows, dataset.protocol, json.loads(raw_reservation), inputs)
    args.output_dir.mkdir(parents=True)
    for name, value in (('known-protected-registry.json', registry), ('derivation-receipt.json', receipt)):
        with (args.output_dir / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)
            stream.write('\n')
    print(json.dumps({'known_registry_canonical_sha256': json_digest(registry),
                      'complete_physical_protection': False, 'counts': receipt['known_exclusion_value_counts']}))
    return 0


def validate_preparation(manifest, protected_registry, holdout_mapping, *,
                         expected_registry_sha256, expected_holdout_sha256):
    """Fail closed on missing reviews, reserved provenance, or cohort leakage.

    Input digests are canonical JSON digests, explicitly pinned by the caller.
    A passed gate only means metadata is structurally complete. It never grants
    inference permission or proves that supplied evidence statements are true.
    """
    errors = []
    add = errors.append
    if not all(isinstance(v, dict) for v in (manifest, protected_registry, holdout_mapping)):
        raise ValueError('Preparation inputs must be JSON objects')
    registry_sha = json_digest(protected_registry)
    holdout_sha = json_digest(holdout_mapping)
    if not is_sha(expected_registry_sha256) or registry_sha != expected_registry_sha256:
        add('protected_registry_trusted_digest_mismatch')
    if not is_sha(expected_holdout_sha256) or holdout_sha != expected_holdout_sha256:
        add('holdout_mapping_trusted_digest_mismatch')
    if manifest.get('schema') != SCHEMA or manifest.get('stage') != 'preparation_only':
        add('preparation_schema_or_stage_invalid')
    model = manifest.get('model')
    if (model != {'checkpoint_sha256': CHECKPOINT_SHA256, 'seed': 42, 'epoch': 3, 'frozen': True}
            or type(model.get('seed')) is not int or type(model.get('epoch')) is not int
            or model.get('frozen') is not True):
        add('fixed_last2_model_binding_invalid')
    policy = manifest.get('policy')
    if (policy != {'primary': 'score_only', 'control': 'score_and_margin',
                                 'fpir_limits': [.05, .10], 'threshold_fit_split': 'calibration',
                                 'evaluation_threshold_retuning': False}
            or policy.get('evaluation_threshold_retuning') is not False):
        add('primary_policy_or_calibration_boundary_invalid')
    if not is_sha(manifest.get('preprocessing_sha256')):
        add('preprocessing_pin_missing')
    if manifest.get('protected_registry_sha256') != registry_sha:
        add('manifest_protection_binding_invalid')
    if manifest.get('holdout_mapping_sha256') != holdout_sha:
        add('manifest_holdout_binding_invalid')
    if protected_registry.get('schema') != 'carrier-phase9-protected-registry-v1':
        add('protected_registry_schema_invalid')
    coverage = protected_registry.get('coverage')
    if (protected_registry.get('v2_lock_sha256') != V2_LOCK_SHA256
            or not isinstance(coverage, dict) or set(coverage) != set(PROTECTED_SCOPES)
            or any(value is not True for value in coverage.values())
            or not is_sha(protected_registry.get('coverage_review_sha256'))):
        add('protected_registry_coverage_unverified')
    blocked = protected_registry.get('blocked_values', {})
    if (not isinstance(blocked, dict) or set(blocked) != set(PROTECTED_KEYS)
            or any(not isinstance(blocked.get(k), list) or not blocked[k]
                   or any(not nonempty(x) for x in blocked[k])
                   or (k.endswith('sha256') and any(not is_sha(x) for x in blocked[k]))
                   for k in PROTECTED_KEYS)):
        add('protected_registry_missing_or_empty_exclusion_dimensions')
        blocked = {k: [] for k in PROTECTED_KEYS}
    holds = holdout_mapping.get('reservations')
    if (holdout_mapping.get('schema') != 'carrier-phase9-physical-reservations-v1'
            or not isinstance(holds, list) or len(holds) != 5):
        add('physical_reservations_total_must_be_five')
        holds = []
    reserved_ids, reserved_labels, slots = set(), set(), set()
    for hold in holds:
        if not isinstance(hold, dict):
            add('physical_reservation_mapping_incomplete')
            continue
        slot, pid, sid = (hold.get(k) for k in ('reservation', 'physical_id', 'source_identity_id'))
        if (not all(nonempty(v) for v in (slot, pid, sid)) or hold.get('mapping_verified') is not True
                or not is_sha(hold.get('mapping_review_sha256'))):
            add('physical_reservation_mapping_incomplete')
            continue
        if slot in slots or pid in reserved_ids or sid in reserved_labels:
            add('physical_reservation_mapping_repeated')
        slots.add(slot); reserved_ids.add(pid); reserved_labels.add(sid)
    if not {'C09', 'C10'} <= reserved_labels:
        add('C09_C10_reservations_missing')
    rows = manifest.get('rows')
    if not isinstance(rows, list) or not rows:
        add('no_independent_media_manifest')
        rows = []
    elif any(not isinstance(r, dict) for r in rows):
        add('manifest_rows_not_objects')
        rows = []
    media_review = manifest.get('media_review', {})
    if (not isinstance(media_review, dict) or media_review.get('verified') is not True
            or media_review.get('rows_sha256') != json_digest(rows)
            or not is_sha(media_review.get('review_sha256'))):
        add('independent_media_readback_and_review_unverified')
    # Work on copies so invalid unhashable JSON values cannot escape validation
    # into cohort set operations, and caller-owned input remains unchanged.
    checked_rows = []
    by_cohort = defaultdict(list)
    for index, original in enumerate(rows):
        row = dict(original)
        prefix = f'row_{index}:'
        for key in ('sample_id', 'physical_id', 'source_identity_id', 'source_component', 'capture_session', 'view_group'):
            if not nonempty(row.get(key)):
                add(prefix + key + '_missing')
                row[key] = None
        for key in ('raw_sha256', 'pixel_sha256'):
            if not is_sha(row.get(key)):
                add(prefix + key + '_invalid')
                row[key] = None
        if (not nonempty(row.get('cohort')) or row['cohort'] not in {'calibration', 'evaluation'}
                or not nonempty(row.get('role')) or row['role'] not in {'gallery', 'query_known', 'query_unknown'}):
            add(prefix + 'cohort_or_role_invalid')
            row['cohort'] = row['role'] = None
        else:
            by_cohort[row['cohort']].append(row)
        if row.get('physical_id') in reserved_ids or row.get('source_identity_id') in reserved_labels:
            add(prefix + 'physical_reservation_overlap')
        for key in PROTECTED_KEYS:
            if row.get(key) in blocked[key]:
                add(prefix + 'protected_' + key + '_overlap')
        review = row.get('reviews', {})
        if not isinstance(review, dict):
            review = {}
        for key in REVIEW_GATES:
            evidence = review.get(key, {})
            if (not isinstance(evidence, dict) or evidence.get('approved') is not True
                    or not is_sha(evidence.get('evidence_sha256'))):
                add(prefix + key + '_review_missing')
        if row.get('role') == 'gallery':
            if type(row.get('gallery_order')) is not int or row['gallery_order'] not in {1, 2}:
                add(prefix + 'gallery_order_invalid')
                row['gallery_order'] = None
        elif row.get('gallery_order') is not None:
            add(prefix + 'query_cannot_be_gallery_candidate')
        checked_rows.append(row)
    rows = checked_rows
    for key in ('sample_id', 'raw_sha256', 'pixel_sha256'):
        vals = [r.get(key) for r in rows]
        if any(v > 1 for v in Counter(vals).values()):
            add('duplicate_' + key)
    # IDs and provenance components cannot cross calibration/evaluation. Gallery
    # and Known Query necessarily share physical identity within each cohort.
    for key in ('physical_id', 'source_identity_id', 'source_component', 'capture_session', 'view_group'):
        a = {r.get(key) for r in by_cohort['calibration']}
        b = {r.get(key) for r in by_cohort['evaluation']}
        if a & b:
            add('calibration_evaluation_' + key + '_leakage')
    counts = {}
    cohorts = {}
    for name in ('calibration', 'evaluation'):
        group = by_cohort[name]
        gallery = [r for r in group if r['role'] == 'gallery']
        known = [r for r in group if r['role'] == 'query_known']
        unknown = [r for r in group if r['role'] == 'query_unknown']
        enrolled = {r.get('physical_id') for r in gallery}
        known_ids = {r.get('physical_id') for r in known}
        unknown_ids = {r.get('physical_id') for r in unknown}
        if len(enrolled) < 2 or known_ids != enrolled or not unknown_ids or enrolled & unknown_ids:
            add(name + '_known_unknown_enrollment_invalid')
        labels_by_physical = defaultdict(set)
        for row in group:
            labels_by_physical[row.get('physical_id')].add(row.get('source_identity_id'))
        if any(len(labels) != 1 for labels in labels_by_physical.values()):
            add(name + '_physical_source_identity_mapping_inconsistent')
        inverse = defaultdict(set)
        for pid, labels in labels_by_physical.items():
            for label in labels:
                inverse[label].add(pid)
        if any(len(ids) != 1 for ids in inverse.values()):
            add(name + '_source_identity_physical_mapping_inconsistent')
        for pid in enrolled:
            registered = [r for r in gallery if r.get('physical_id') == pid]
            if (len(registered) != 2 or {r.get('gallery_order') for r in registered} != {1, 2}
                    or len({r.get('view_group') for r in registered}) != 2):
                add(name + '_requires_two_fixed_distinct_registration_views')
        query = known + unknown
        for key in ('capture_session', 'view_group'):
            if {r.get(key) for r in gallery} & {r.get(key) for r in query}:
                add(name + '_registration_query_' + key + '_leakage')
        # Same query list for both methods, with registration completely separate.
        query_binding = sorted(((r.get('sample_id'), r.get('raw_sha256'), r.get('pixel_sha256')) for r in query),
                               key=lambda value: json.dumps(value))
        cohorts[name] = {'single_query_sha256': json_digest(query_binding),
                         'mean2_query_sha256': json_digest(query_binding),
                         'enrollment_selection_uses_scores': False}
        counts[name] = {'gallery_photos': len(gallery), 'gallery_physical_ids': len(enrolled),
                        'known_queries': len(known), 'unknown_queries': len(unknown),
                        'unknown_physical_ids': len(unknown_ids)}
    if counts['calibration']['gallery_physical_ids'] != counts['evaluation']['gallery_physical_ids']:
        add('calibration_evaluation_gallery_population_size_mismatch')
    return {'schema': 'carrier-phase9-independent-preparation-result-v1',
            'status': 'metadata_preparation_complete' if not errors else 'blocked',
            'preparation_gate_passed': not errors, 'inference_authorized': False,
            'independent_test_executed': False, 'media_bytes_verified_by_this_gate': False,
            'truth_of_review_statements_verified_by_this_gate': False,
            'model_checkpoint_sha256': CHECKPOINT_SHA256,
            'manifest_sha256': json_digest(manifest), 'protected_registry_sha256': registry_sha,
            'holdout_mapping_sha256': holdout_sha,
            'blocking_reasons': sorted(set(errors)), 'counts': counts, 'paired_cohorts': cohorts}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'prepare-known-protection':
        return prepare_known_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--protected-registry', type=Path, required=True)
    parser.add_argument('--holdout-mapping', type=Path, required=True)
    parser.add_argument('--expected-registry-sha256', required=True, help='Trusted canonical JSON digest, not file-byte SHA')
    parser.add_argument('--expected-holdout-sha256', required=True, help='Trusted canonical JSON digest, not file-byte SHA')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; preserve previous receipts and use a fresh path')
    inputs = [args.manifest, args.protected_registry, args.holdout_mapping]
    raw_inputs = [p.read_bytes() for p in inputs]
    values = [json.loads(value) for value in raw_inputs]
    result = validate_preparation(*values, expected_registry_sha256=args.expected_registry_sha256,
                                  expected_holdout_sha256=args.expected_holdout_sha256)
    result['input_file_sha256'] = {str(p): hashlib.sha256(raw).hexdigest() for p, raw in zip(inputs, raw_inputs)}
    if any(p.read_bytes() != raw for p, raw in zip(inputs, raw_inputs)):
        parser.error('Preparation inputs changed during validation')
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'blocking_reasons': result['blocking_reasons']}, ensure_ascii=False))
    return 0 if result['preparation_gate_passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
