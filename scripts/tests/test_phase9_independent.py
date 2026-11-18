"""Synthetic preparation checks; no images, pretrained models, or Test data."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'phase9_independent.py'
spec = importlib.util.spec_from_file_location('phase9_independent', SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def valid_inputs():
    registry = {'schema': 'carrier-phase9-protected-registry-v1', 'v2_lock_sha256': mod.V2_LOCK_SHA256,
                'coverage': {key: True for key in mod.PROTECTED_SCOPES},
                'coverage_review_sha256': sha('synthetic-protection-review'),
                'blocked_values': {key: [sha('old') if 'sha256' in key else 'old'] for key in mod.PROTECTED_KEYS}}
    holds = {'schema': 'carrier-phase9-physical-reservations-v1',
             'reservations': [{'reservation': str(i), 'physical_id': f'held-{i}',
                               'source_identity_id': ['C09', 'C10', 'held-label2', 'held-label3', 'held-label4'][i],
                               'mapping_verified': True, 'mapping_review_sha256': sha(str(i))} for i in range(5)]}
    rows = []
    for cohort in ('calibration', 'evaluation'):
        for item in range(4):
            pid = f'{cohort}-{item}'
            roles = [('gallery', 1), ('gallery', 2), ('query_known', None)] if item < 2 else [('query_unknown', None)]
            for role, order in roles:
                sample = f'{pid}-{role}-{order}'
                rows.append({'sample_id': sample, 'physical_id': pid, 'source_identity_id': pid,
                             'source_component': f'{cohort}-source-{item}',
                             'capture_session': f'{cohort}-{"registration" if role == "gallery" else "query"}',
                             'view_group': sample, 'raw_sha256': sha('raw-' + sample),
                             'pixel_sha256': sha('pixel-' + sample), 'cohort': cohort, 'role': role,
                             'gallery_order': order,
                             'reviews': {k: {'approved': True, 'evidence_sha256': sha(k + sample)} for k in mod.REVIEW_GATES}})
    manifest = {'schema': mod.SCHEMA, 'stage': 'preparation_only',
                'model': {'checkpoint_sha256': mod.CHECKPOINT_SHA256, 'seed': 42, 'epoch': 3, 'frozen': True},
                'policy': {'primary': 'score_only', 'control': 'score_and_margin', 'fpir_limits': [.05, .10],
                           'threshold_fit_split': 'calibration', 'evaluation_threshold_retuning': False},
                'preprocessing_sha256': sha('preprocessing'), 'rows': rows}
    bind(manifest, registry, holds)
    return manifest, registry, holds


def bind(manifest, registry, holds):
    manifest['protected_registry_sha256'] = mod.json_digest(registry)
    manifest['holdout_mapping_sha256'] = mod.json_digest(holds)
    manifest['media_review'] = {'verified': True, 'rows_sha256': mod.json_digest(manifest['rows']),
                                'review_sha256': sha('synthetic-media-byte-review')}


def check(manifest, registry, holds):
    return mod.validate_preparation(manifest, registry, holds,
                                   expected_registry_sha256=mod.json_digest(registry),
                                   expected_holdout_sha256=mod.json_digest(holds))


def test_complete_metadata_pass_is_never_inference_permission_or_byte_proof():
    values = valid_inputs(); before = copy.deepcopy(values)
    result = check(*values)
    assert values == before
    assert result['preparation_gate_passed'] and result['status'] == 'metadata_preparation_complete'
    assert not result['inference_authorized'] and not result['independent_test_executed']
    assert not result['media_bytes_verified_by_this_gate'] and not result['truth_of_review_statements_verified_by_this_gate']
    for cohort in result['paired_cohorts'].values():
        assert cohort['single_query_sha256'] == cohort['mean2_query_sha256']


def test_empty_collection_and_three_unmapped_reservations_block():
    m, r, h = valid_inputs(); m['rows'] = []
    for row in h['reservations'][2:]:
        row.update(physical_id=None, source_identity_id=None, mapping_verified=False, mapping_review_sha256=None)
    bind(m, r, h)
    result = check(m, r, h)
    assert not result['preparation_gate_passed']
    assert 'no_independent_media_manifest' in result['blocking_reasons']
    assert 'physical_reservation_mapping_incomplete' in result['blocking_reasons']


@pytest.mark.parametrize('field', mod.PROTECTED_KEYS)
def test_each_protected_identity_hash_and_source_dimension_is_excluded(field):
    m, r, h = valid_inputs(); r['blocked_values'][field] = [m['rows'][0][field]]; bind(m, r, h)
    result = check(m, r, h)
    assert not result['preparation_gate_passed']
    assert f'row_0:protected_{field}_overlap' in result['blocking_reasons']


@pytest.mark.parametrize('gate', mod.REVIEW_GATES)
def test_rights_consent_privacy_identity_origin_are_separate_gates(gate):
    m, r, h = valid_inputs(); m['rows'][0]['reviews'][gate]['approved'] = False; bind(m, r, h)
    result = check(m, r, h)
    assert f'row_0:{gate}_review_missing' in result['blocking_reasons']


def test_two_views_cannot_be_one_repeated_view_or_query_registration():
    m, r, h = valid_inputs(); m['rows'][1]['view_group'] = m['rows'][0]['view_group']; bind(m, r, h)
    assert 'calibration_requires_two_fixed_distinct_registration_views' in check(m, r, h)['blocking_reasons']
    m, r, h = valid_inputs(); m['rows'][2]['gallery_order'] = 2; bind(m, r, h)
    assert 'row_2:query_cannot_be_gallery_candidate' in check(m, r, h)['blocking_reasons']


@pytest.mark.parametrize('field', ['capture_session', 'view_group'])
def test_registration_query_leakage_is_blocked(field):
    m, r, h = valid_inputs(); m['rows'][2][field] = m['rows'][0][field]; bind(m, r, h)
    assert f'calibration_registration_query_{field}_leakage' in check(m, r, h)['blocking_reasons']


@pytest.mark.parametrize('field', ['physical_id', 'source_identity_id', 'source_component', 'capture_session', 'view_group'])
def test_calibration_evaluation_components_must_be_disjoint(field):
    m, r, h = valid_inputs(); m['rows'][-1][field] = m['rows'][0][field]; bind(m, r, h)
    assert f'calibration_evaluation_{field}_leakage' in check(m, r, h)['blocking_reasons']


def test_duplicate_reencoded_media_and_unknown_known_identity_overlap_block():
    m, r, h = valid_inputs(); m['rows'][-1]['pixel_sha256'] = m['rows'][0]['pixel_sha256']; bind(m, r, h)
    assert 'duplicate_pixel_sha256' in check(m, r, h)['blocking_reasons']
    m, r, h = valid_inputs(); m['rows'][6]['physical_id'] = m['rows'][0]['physical_id']; bind(m, r, h)
    assert 'calibration_known_unknown_enrollment_invalid' in check(m, r, h)['blocking_reasons']


def test_claiming_coverage_without_all_dimensions_review_and_trusted_pins_blocks():
    m, r, h = valid_inputs(); r['coverage']['all_five_physical_reservations'] = False; bind(m, r, h)
    assert 'protected_registry_coverage_unverified' in check(m, r, h)['blocking_reasons']
    r['blocked_values']['raw_sha256'] = []; bind(m, r, h)
    assert 'protected_registry_missing_or_empty_exclusion_dimensions' in check(m, r, h)['blocking_reasons']
    result = mod.validate_preparation(m, r, h, expected_registry_sha256='0' * 64, expected_holdout_sha256='0' * 64)
    assert 'protected_registry_trusted_digest_mismatch' in result['blocking_reasons']
    assert 'holdout_mapping_trusted_digest_mismatch' in result['blocking_reasons']


def test_fixed_model_threshold_boundary_and_media_review_binding():
    m, r, h = valid_inputs(); m['model']['checkpoint_sha256'] = '0' * 64
    m['policy']['evaluation_threshold_retuning'] = True
    m['rows'][0]['raw_sha256'] = sha('changed-media')
    result = check(m, r, h)
    assert 'fixed_last2_model_binding_invalid' in result['blocking_reasons']
    assert 'primary_policy_or_calibration_boundary_invalid' in result['blocking_reasons']
    assert 'independent_media_readback_and_review_unverified' in result['blocking_reasons']


def test_reserved_labels_and_five_unique_mappings_required():
    m, r, h = valid_inputs(); m['rows'][0]['source_identity_id'] = 'C09'; bind(m, r, h)
    assert 'row_0:physical_reservation_overlap' in check(m, r, h)['blocking_reasons']
    h['reservations'][4] = copy.deepcopy(h['reservations'][0]); bind(m, r, h)
    assert 'physical_reservation_mapping_repeated' in check(m, r, h)['blocking_reasons']


def test_threshold_transfer_does_not_silently_change_gallery_population_size():
    m, r, h = valid_inputs()
    m['rows'] = [row for row in m['rows'] if row['physical_id'] != 'evaluation-1']
    bind(m, r, h)
    assert 'calibration_evaluation_gallery_population_size_mismatch' in check(m, r, h)['blocking_reasons']


@pytest.mark.parametrize('field', ['physical_id', 'source_component', 'role', 'raw_sha256', 'gallery_order'])
def test_malformed_unhashable_json_row_values_fail_closed(field):
    m, r, h = valid_inputs(); m['rows'][0][field] = {}; bind(m, r, h)
    assert not check(m, r, h)['preparation_gate_passed']


def test_zero_acceptances_bound_has_independent_trial_assumption_and_correct_boundary():
    assert mod.zero_error_upper_bound(59) < .05 < mod.zero_error_upper_bound(58)
    assert mod.zero_error_upper_bound(29) < .10 < mod.zero_error_upper_bound(28)
    with pytest.raises(ValueError):
        mod.zero_error_upper_bound(True)


def test_known_metadata_exclusion_derivation_is_conservative_and_keeps_physical_block():
    rows = [{'source_label': 'C300', 'leakage_group': 'new-group', 'raw_sha256': sha('new-raw'),
             'pixel_sha256': sha('new-pixel'), 'view_group': 'new-view'}]
    protocol = {'leakage_groups': {'C300': 'new-group', 'C301': 'unused-source-group'},
                'reserved_source_labels': ['C02', 'C09', 'C10'],
                'historical_development_source_labels': ['C01'], 'reserved_leakage_groups': ['old-group'],
                'reserved_raw_sha256': [sha('reserved-raw')], 'reserved_pixel_sha256': [sha('reserved-pixel')],
                'auxiliary_unmapped_reservation_slots': 3}
    reservations = {'entries': [{'source_label': 'C02', 'leakage_group_id': 'legacy-group',
                                  'duplicate_view_group_id': 'legacy-view', 'sha256': sha('legacy-raw'),
                                  'pixel_sha256': sha('legacy-pixel'), 'physical_instance_id': ''}],
                    'physical_final_evaluation': {'known_source_labels': ['C09', 'C10']}}
    before = copy.deepcopy((rows, protocol, reservations))
    registry, receipt = mod.prepare_known_protection(rows, protocol, reservations, {'lock': mod.V2_LOCK_SHA256})
    assert (rows, protocol, reservations) == before
    values = registry['blocked_values']
    assert set(values['source_identity_id']) == {'C01', 'C02', 'C09', 'C10', 'C300', 'C301'}
    assert set(values['source_component']) == {'new-group', 'unused-source-group', 'old-group', 'legacy-group'}
    assert values['physical_id'] == ['C09', 'C10']
    assert len(values['raw_sha256']) == 3 and len(values['pixel_sha256']) == 3
    assert set(values['view_group']) == {'new-view', 'legacy-view'}
    assert registry['coverage']['all_five_physical_reservations'] is False
    assert registry['coverage_review_sha256'] == mod.json_digest(receipt)
    assert receipt['test_image_reads'] == 0 and not receipt['test_features_or_results_read']


def test_known_protection_derivation_requires_input_pins_and_valid_digests():
    with pytest.raises(ValueError):
        mod.prepare_known_protection([], {}, {}, {})


def test_cli_only_json_preparation_and_no_overwrite(tmp_path):
    m, r, h = valid_inputs(); m['rows'] = []; bind(m, r, h)
    inputs = []
    for name, value in zip(('manifest', 'registry', 'holds'), (m, r, h)):
        p = tmp_path / (name + '.json'); p.write_text(json.dumps(value)); inputs.append(p)
    output = tmp_path / 'receipt.json'
    args = [sys.executable, str(SCRIPT), '--manifest', str(inputs[0]), '--protected-registry', str(inputs[1]),
            '--holdout-mapping', str(inputs[2]), '--expected-registry-sha256', mod.json_digest(r),
            '--expected-holdout-sha256', mod.json_digest(h), '--output', str(output)]
    first = subprocess.run(args, capture_output=True, text=True)
    assert first.returncode == 2 and json.loads(output.read_text())['status'] == 'blocked'
    before = output.read_bytes()
    second = subprocess.run(args, capture_output=True, text=True)
    assert second.returncode != 0 and output.read_bytes() == before
