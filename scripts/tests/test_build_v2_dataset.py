"""Split contracts use synthetic metadata, never a learned model or test scores."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'dinov2-carrier-baseline'))
import build_v2_dataset as builder
from v2_data import LEGACY_TEST_LABELS, V2DataError, validate_records


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def fixture_data(count=60):
    inventory, curation = [], []
    for index in range(176, 176 + count):
        label = f'C{index}'
        for view in range(3):
            path = f'{label}/session01/image{view}.webp'
            original = {'source_label': label, 'relative_path': path, 'sha256': sha(path),
                        'pixel_sha256': sha(path + ':pixel'), 'bytes': '1234', 'frame_count': '1',
                        'existing_frame0_review_reused': 'False'}
            inventory.append(original)
            curation.append({'source_label': label, 'relative_path': path, 'raw_sha256': original['sha256'],
                             'pixel_sha256': original['pixel_sha256'], 'decision': 'include', 'reason': 'reviewed proxy',
                             'cohort': 'new_id', 'label_scope': 'proxy', 'view_group': path + ':view',
                             'eligible_gallery_query': 'true', 'gallery_query_reviewed': 'true', 'frame0_approved': 'false'})
    deny = {'block_source_labels': sorted(LEGACY_TEST_LABELS | {'C09', 'C10'}), 'entries': [],
            'current_drive_reserved_entries': [],
            'historical_development': {'train_source_labels': [], 'validation_source_labels': []}}
    graph = {'groups': [], 'confirmed_distinct_identity_pairs': [], 'uncertain_direct_identity_pairs': []}
    relations = {'leakage_groups': [], 'confirmed_distinct_pairs': [], 'uncertain_identity_pairs': []}
    return curation, inventory, relations, deny, graph, []


def test_deterministic_membership_and_roles_when_all_input_orders_change():
    inputs = fixture_data()
    first = builder.build_records(*inputs)
    for seed in range(4):
        shuffled = deepcopy(inputs)
        for index in (0, 1):
            random.Random(seed).shuffle(shuffled[index])
        assert builder.build_records(*shuffled) == first
    rows, protocol, excluded = first
    assert protocol['partition_counts'] == {'train': {'ids': 36, 'images': 108},
                                             'validation': {'ids': 12, 'images': 36},
                                             'test': {'ids': 12, 'images': 36}}
    assert not excluded
    validate_records(rows, protocol)
    for partition in ('validation', 'test'):
        subset = [row for row in rows if row['partition'] == partition]
        assert len({row['source_label'] for row in subset if row['role'] == 'query_unknown'}) == 5
        for label in {row['source_label'] for row in subset if row['role'] == 'gallery'}:
            members = [row for row in subset if row['source_label'] == label]
            gallery = [row for row in members if row['role'] == 'gallery']
            assert len(gallery) == 1
            assert all(row['view_group'] != gallery[0]['view_group'] for row in members if row['role'] == 'query_known')


def test_atomic_components_also_keep_enrollment_role_atomic_without_merging_labels():
    inputs = fixture_data()
    inputs[2]['leakage_groups'] = [{'source_labels': ['C176', 'C177']}]
    inputs[2]['confirmed_distinct_pairs'] = [{'source_labels': ['C176', 'C177']}]
    rows, protocol, _ = builder.build_records(*inputs)
    pair = [row for row in rows if row['source_label'] in {'C176', 'C177'}]
    assert {row['source_label'] for row in pair} == {'C176', 'C177'}
    assert len({row['partition'] for row in pair}) == 1
    assert len({row['leakage_group'] for row in pair}) == 1
    assert len({row['role'] == 'query_unknown' for row in pair}) == 1
    assert ['C176', 'C177'] in protocol['confirmed_distinct_id_pairs']
    validate_records(rows, protocol)


def test_uncertain_identity_remains_masked_and_cannot_become_confirmed_distinct():
    inputs = fixture_data()
    inputs[2]['leakage_groups'] = [{'source_labels': ['C176', 'C177']}]
    inputs[2]['uncertain_identity_pairs'] = [{'source_labels': ['C176', 'C177']}]
    rows, protocol, _ = builder.build_records(*inputs)
    assert {row["partition"] for row in rows if row["source_label"] in {"C176", "C177"}} == {"train"}
    assert protocol['uncertain_id_pairs'] == [['C176', 'C177']]
    assert protocol['negative_policy'] == 'mask_uncertain'
    inputs[2]['confirmed_distinct_pairs'] = [{'source_labels': ['C176', 'C177']}]
    with pytest.raises(ValueError, match='simultaneously'):
        builder.build_records(*inputs)


def add_historical(inputs, label='C01'):
    curation, inventory, _, deny, _, history = inputs
    deny['historical_development']['train_source_labels'].append(label)
    for view in range(3):
        path = f'{label}/session01/old{view}.jpg'
        original = {'source_label': label, 'relative_path': path, 'sha256': sha(path),
                    'pixel_sha256': sha(path + ':pixel'), 'bytes': '777', 'frame_count': '1'}
        inventory.append(original)
        curation.append({'source_label': label, 'relative_path': path, 'raw_sha256': original['sha256'],
                         'pixel_sha256': original['pixel_sha256'], 'decision': 'include', 'reason': 'prior selected approval',
                         'cohort': 'historical_development', 'label_scope': 'proxy', 'view_group': path,
                         'eligible_gallery_query': 'true', 'gallery_query_reviewed': 'true', 'frame0_approved': 'false'})
        history.append({'source_label': label, 'relative_path': path, 'sha256': original['sha256'],
                        'view_pixel_sha256': original['pixel_sha256'], 'split': 'train'})


def test_historical_development_and_connected_new_ids_are_train_only():
    inputs = fixture_data()
    add_historical(inputs)
    inputs[2]['leakage_groups'] = [{'source_labels': ['C01', 'C176']}]
    rows, protocol, _ = builder.build_records(*inputs)
    assert {row['partition'] for row in rows if row['source_label'] in {'C01', 'C176'}} == {'train'}
    validate_records(rows, protocol)


def test_unselected_historical_image_cannot_be_silently_reapproved():
    inputs = fixture_data()
    add_historical(inputs)
    inputs[5].pop()
    with pytest.raises(ValueError, match='Historical unselected'):
        builder.build_records(*inputs)


@pytest.mark.parametrize('kind', ['id', 'raw', 'pixel', 'source'])
def test_reserved_id_future_photo_hash_and_source_descendant_are_blocked(kind):
    inputs = fixture_data()
    if kind == 'id':
        inputs[3]['block_source_labels'].append('C176')
    elif kind in ('raw', 'pixel'):
        field = 'sha256' if kind == 'raw' else 'pixel_sha256'
        inputs[3]['entries'].append({field: inputs[1][0][field]})
    else:
        inputs[3]['block_source_labels'].append('C176')
        inputs[2]['leakage_groups'] = [{'source_labels': ['C176', 'C177']}]
    with pytest.raises(ValueError, match='reserved'):
        builder.build_records(*inputs)


def test_partial_details_only_ids_cannot_enter_evaluation_and_one_total_view_is_excluded():
    inputs = fixture_data()
    for row in inputs[0]:
        if row['source_label'] in {'C176', 'C177'}:
            row['eligible_gallery_query'] = 'false'
        if row['source_label'] == 'C177':
            row['view_group'] = 'same-view'
    rows, protocol, excluded = builder.build_records(*inputs)
    assert {row['partition'] for row in rows if row['source_label'] == 'C176'} == {'train'}
    assert not [row for row in rows if row['source_label'] == 'C177']
    assert len([row for row in excluded if row['reason'] == 'insufficient_distinct_training_views']) == 3
    validate_records(rows, protocol)


def test_counts_conserve_curation_and_eval_ineligible_or_repeated_views():
    inputs = fixture_data()
    initial, _, _ = builder.build_records(*inputs)
    chosen = next(row['source_label'] for row in initial if row['partition'] == 'validation')
    # Give the chosen ID five photos: two valid distinct views, one repeat,
    # and two partial/detail images that remain usable only if assigned Train.
    members = [row for row in inputs[0] if row['source_label'] == chosen]
    members[2]['view_group'] = members[1]['view_group']
    original = next(row for row in inputs[1] if row['relative_path'] == members[0]['relative_path'])
    for number in (3, 4):
        row = deepcopy(original)
        row['relative_path'] = f'{chosen}/session01/detail{number}.webp'
        row['sha256'] = sha(row['relative_path'])
        row['pixel_sha256'] = sha(row['relative_path'] + ':pixel')
        inputs[1].append(row)
        inputs[0].append({**members[0], 'relative_path': row['relative_path'], 'raw_sha256': row['sha256'],
                          'pixel_sha256': row['pixel_sha256'], 'eligible_gallery_query': 'false',
                          'view_group': row['relative_path']})
    rows, protocol, excluded = builder.build_records(*inputs)
    summary = builder.summarize(rows, inputs[0], excluded)
    assert summary['curation_decisions']['include'] == len(rows) + len(excluded)
    assert summary['additional_split_selection_exclusions'] == {'evaluation_ineligible_partial_or_uncertain_view': 2,
                                                               'repeated_view_representative_not_selected': 1}
    validate_records(rows, protocol)


def test_curation_missing_path_duplicate_path_and_wrong_digest_rejected():
    for kind in ('missing', 'duplicate', 'hash'):
        inputs = fixture_data()
        if kind == 'missing':
            inputs[0].pop()
        elif kind == 'duplicate':
            inputs[0].append(deepcopy(inputs[0][0]))
        else:
            inputs[0][0]['raw_sha256'] = '0' * 64
        with pytest.raises(ValueError):
            builder.build_records(*inputs)


def test_protocol_preprocessing_exactly_matches_existing_processor_without_torch():
    import dinov2_features
    assert builder.PREPROCESSING == dinov2_features.Dinov2ImageProcessor().configuration


def test_write_once_refuses_changed_bytes_and_does_not_touch_original(tmp_path):
    path = tmp_path / 'dataset.csv'
    builder.write_once(path, b'original locked split\n')
    builder.write_once(path, b'original locked split\n')
    with pytest.raises(ValueError, match='Immutable output'):
        builder.write_once(path, b'new split\n')
    assert path.read_bytes() == b'original locked split\n'


def test_cli_verify_requires_explicit_independent_lock_pin(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['build_v2_dataset.py', '--verify', '--output', str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        builder.main()
    assert error.value.code == 2


def test_frozen_visual_rejections_drop_ids_without_reshuffling_or_unreviewed_replacements():
    inputs = fixture_data()
    plan, _, _ = builder.build_records(*inputs)
    original_train_ids = {row['source_label'] for row in plan if row['partition'] == 'train'}
    affected = next(row['source_label'] for row in plan if row['partition'] == 'validation' and row['role'] == 'gallery')
    members = [row for row in inputs[0] if row['source_label'] == affected]
    for row in inputs[0]:
        row['gallery_query_reviewed'] = 'true'
    for row in members[:2]:
        row['eligible_gallery_query'] = 'false'
    # A newly discovered image cannot refill this identity's frozen evaluation.
    original = deepcopy(next(row for row in inputs[1] if row['source_label'] == affected))
    original['relative_path'] = f'{affected}/session01/new-not-in-plan.webp'
    original['sha256'] = sha(original['relative_path'])
    original['pixel_sha256'] = sha(original['relative_path'] + ':pixel')
    inputs[1].append(original)
    inputs[0].append({**members[2], 'relative_path': original['relative_path'],
                      'raw_sha256': original['sha256'], 'pixel_sha256': original['pixel_sha256'],
                      'view_group': original['relative_path']})
    rows, protocol, excluded = builder.build_records(*inputs, assignment_plan=plan)
    assert {row['source_label'] for row in rows if row['partition'] == 'train'} == original_train_ids
    assert affected not in {row['source_label'] for row in rows}
    original_eval = {row['relative_path'] for row in plan if row['partition'] != 'train'}
    assert {row['relative_path'] for row in rows if row['partition'] != 'train'} <= original_eval
    assert len([row for row in excluded if row['source_label'] == affected]) == 4
    validate_records(rows, protocol)


def test_frozen_known_unknown_status_and_valid_gallery_replacement_do_not_change_ids():
    inputs = fixture_data()
    plan, _, _ = builder.build_records(*inputs)
    gallery = next(row for row in plan if row['role'] == 'gallery')
    for row in inputs[0]:
        row['gallery_query_reviewed'] = 'true'
        if row['relative_path'] == gallery['relative_path']:
            row['eligible_gallery_query'] = 'false'
    rows, protocol, _ = builder.build_records(*inputs, assignment_plan=plan)
    assert {row['source_label'] for row in rows} == {row['source_label'] for row in plan}
    for label in {row['source_label'] for row in plan}:
        before = [row for row in plan if row['source_label'] == label]
        after = [row for row in rows if row['source_label'] == label]
        assert {row['partition'] for row in before} == {row['partition'] for row in after}
        assert {row['role'] == 'query_unknown' for row in before} == {row['role'] == 'query_unknown' for row in after}
    replacement = [row for row in rows if row['source_label'] == gallery['source_label'] and row['role'] == 'gallery']
    assert len(replacement) == 1
    assert replacement[0]['relative_path'] != gallery['relative_path']
    validate_records(rows, protocol)


def test_only_explicit_user_confirmed_c435_can_be_added_to_frozen_train():
    inputs = fixture_data()
    plan, _, _ = builder.build_records(*inputs)
    for row in inputs[0]:
        row['gallery_query_reviewed'] = 'true'
    for number in (1, 2):
        path = f'C435/session01/user-confirmed{number}.webp'
        inputs[1].append({'source_label': 'C435', 'relative_path': path, 'sha256': sha(path),
                          'pixel_sha256': sha(path + ':pixel'), 'bytes': '1234', 'frame_count': '1'})
        inputs[0].append({'source_label': 'C435', 'relative_path': path, 'raw_sha256': sha(path),
                          'pixel_sha256': sha(path + ':pixel'), 'decision': 'include', 'reason': 'current user confirms same case',
                          'cohort': 'new_id', 'label_scope': 'proxy', 'view_group': path,
                          'eligible_gallery_query': 'false', 'frame0_approved': 'false'})
    rows, _, excluded = builder.build_records(*inputs, assignment_plan=plan)
    assert not [row for row in rows if row['source_label'] == 'C435']
    assert len([row for row in excluded if row['source_label'] == 'C435']) == 2
    rows, protocol, _ = builder.build_records(*inputs, assignment_plan=plan, approved_train_additions=['C435'])
    assert {row['partition'] for row in rows if row['source_label'] == 'C435'} == {'train'}
    assert len([row for row in rows if row['source_label'] == 'C435']) == 2
    validate_records(rows, protocol)
    with pytest.raises(ValueError, match='Only the explicitly'):
        builder.build_records(*inputs, assignment_plan=plan, approved_train_additions=['C436'])


def test_new_source_relation_conflicting_with_frozen_partitions_rejects_instead_of_moving_ids():
    inputs = fixture_data()
    plan, _, _ = builder.build_records(*inputs)
    train = next(row['source_label'] for row in plan if row['partition'] == 'train')
    validation = next(row['source_label'] for row in plan if row['partition'] == 'validation')
    inputs[2]['leakage_groups'] = [{'source_labels': [train, validation]}]
    with pytest.raises(ValueError, match='split a source component'):
        builder.build_records(*inputs, assignment_plan=plan)
