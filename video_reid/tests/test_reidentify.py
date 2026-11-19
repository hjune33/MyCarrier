"""Plan and fake-embedder integration tests; no pretrained or video inference."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from video_reid import reidentify as mod
from video_reid.protocol import CHECKPOINT_SHA256, THRESHOLDS, crop_fingerprints, duplicate_details


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True))


@pytest.fixture
def fixture_plan(tmp_path):
    video = tmp_path / 'V001.mp4'
    video.write_bytes(b'new synthetic source only; no video decoder used')
    source_sha = mod.sha256_file(video)
    crop_directory = tmp_path / 'crop-run' / 'crops'
    crop_directory.mkdir(parents=True)
    # Last query reuses track1 after a gap; track2 has no prior Query window.
    specification = [(0., 10, 1, 'A'), (.6, 11, 1, 'A'), (1., 12, 1, None),
        (1.4, 13, 1, None), (2., 20, 1, 'A'), (2.6, 21, 1, 'B'),
        (3.2, 22, 1, None), (3.8, 23, 2, 'A'), (4.4, 10, 1, 'A'),
        (5., 24, 1, 'A'), (5.6, 25, 1, 'B')]
    frames, observations, truth, by_code = [], [], {}, {}
    for timestamp, code, tracker, key in specification:
        frame_index = round(timestamp * 5)
        identity = f'V001:{frame_index}:0'
        image_path = crop_directory / f'{frame_index}.png'
        pixels = np.random.default_rng(code).integers(0, 256, (48, 40, 3), dtype=np.uint8)
        pixels[0, 0, 0] = code
        image = Image.fromarray(pixels)
        try:
            image.save(image_path)
            fingerprints = crop_fingerprints(image)
        finally:
            image.close()
        detection = {'track_id': tracker, 'xyxy': [0, 0, 40, 48], 'confidence': .9, 'class_id': 28}
        frames.append({'frame_index': frame_index, 'timestamp_seconds': timestamp,
                       'width': 64, 'height': 64, 'detections': [detection]})
        observations.append({'observation_id': identity, 'frame_index': frame_index, 'detection_index': 0,
            'timestamp_seconds': timestamp, 'frame_width': 64, 'frame_height': 64,
            'tracker_id': tracker, 'video_sha256': source_sha, 'bbox_xyxy': [0, 0, 40, 48],
            'source_bbox_xyxy': [0, 0, 40, 48], 'detector_confidence': .9,
            'crop_path': str(image_path), 'crop_raw_sha256': mod.sha256_file(image_path), **fingerprints})
        if key is not None:
            truth[identity] = {'physical_annotation_key': 'bag-' + key,
                'visual_features': 'Synthetic explicit visual evidence only',
                'continuity_evidence': 'Synthetic reviewed continuity, separate from tracker number',
                'review_evidence_frames': [frame_index]}
        by_code.setdefault(code, []).append(identity)
    detections = {'complete': True, 'schema_version': 1, 'video': {'sha256': source_sha},
                  'summary': {'decoded_frames': 29}, 'frames': frames}
    detection_path = tmp_path / 'detections.json'
    write_json(detection_path, detections)
    crops = {'schema': 'carrier-phase12-crop-observations-v1', 'complete': True,
        'video_sha256': source_sha, 'detections_sha256': mod.sha256_file(detection_path),
        'observations': observations, 'exclusions': []}
    crop_path = crop_directory.parent / 'observations.json'
    write_json(crop_path, crops)
    plan = {'schema': mod.SCHEMA, 'videos': [{'name': 'V001', 'video_path': str(video),
        'detections_path': str(detection_path), 'observations_path': str(crop_path),
        'registration_end_seconds': 1.}], 'gallery': [{'key': 'bag-A',
            'observation_ids': [by_code[10][0], by_code[11][0]]}],
        'reviewed_truth': truth, 'query_gap_seconds': 1., 'registration_gap_seconds': .5,
        'near_hash_distance': 4, 'multi_frames': 2, 'multi_min_gap_seconds': .5,
        'multi_max_span_seconds': 2., 'evaluation_min_endpoint_gap_seconds': 1.,
        'evaluation_disjoint_windows': True, 'evaluation_no_near_reuse': True}
    path = tmp_path / 'plan.json'
    write_json(path, plan)
    return SimpleNamespace(path=path, plan=plan, observations=observations, video=video,
        crop_path=crop_path, crops=crops, detection_path=detection_path, detections=detections,
        by_code=by_code, output=tmp_path / 'reid-run')


class FakeEmbedder:
    def __init__(self):
        self.calls = []
        self.metadata = {'model_state_sha256': mod.EXPECTED_MODEL_STATE_SHA256,
            'checkpoint_sha256': CHECKPOINT_SHA256, 'device': 'mps', 'dtype': 'float32',
            'dimension': 128, 'cpu_fallback': False, 'seed': 42, 'epoch': 3,
            'model_version': 'fixed-last2-test-double'}
        self.on_embed = None
        self.integrity_calls = 0

    def verify_unchanged(self):
        self.integrity_calls += 1
        return {'model_state_unchanged': True, 'checkpoint_sha256': CHECKPOINT_SHA256}

    def embed(self, image):
        assert image.mode == 'RGB'
        code = image.getpixel((0, 0))[0]
        self.calls.append(code)
        if self.on_embed:
            self.on_embed()
        value = np.zeros(128, dtype=np.float32)
        value[1 if code in (21, 25) else 2 if code == 22 else 0] = 1.
        return SimpleNamespace(vector=value, timings_ms={'queue_wait_ms': 0., 'preprocessing_ms': 1.,
            'inference_ms': 2., 'total_ms': 3.}, resources={'process_peak_rss_bytes': 1000 + len(self.calls),
            'mps_driver_bytes': 2000 + len(self.calls), 'swap_bytes': 500, 'swap_growth_bytes': 0})


def install_fake(monkeypatch, fixture):
    fake = FakeEmbedder()
    def create(root):
        # Cohort and every exclusion must already have been published before weights load.
        selected = json.loads((fixture.output / 'selection.json').read_text())
        assert 'metric_cohort_endpoint_ids' in selected
        assert selected['window_selection_uses_visual_truth'] is False
        return fake
    monkeypatch.setattr(mod, '_create_embedder', create)
    return fake


def test_preflight_roles_gallery_duplicates_and_nonoracle_windows(fixture_plan):
    fixture = fixture_plan
    result = mod.load_execution_plan(fixture.path)
    selection = result['selection']
    assert selection['phases']['V001:0:0'] == 'registration'
    assert selection['phases']['V001:7:0'] == 'gap'
    assert selection['phases']['V001:10:0'] == 'query'
    assert len(selection['query_observation_ids']) == 6
    assert selection['excluded_queries'][0]['observation_id'] == 'V001:22:0'
    assert selection['excluded_queries'][0]['reason'] == 'near_duplicate_registration'
    assert selection['windows']['V001:13:0'] == ['V001:10:0', 'V001:13:0']
    assert selection['windows']['V001:25:0'] == ['V001:16:0', 'V001:25:0']
    assert selection['metric_cohort_endpoint_ids'] == ['V001:13:0', 'V001:25:0']
    reasons = {item['observation_id']: item['reason'] for item in selection['metric_cohort_exclusions']}
    assert reasons['V001:16:0'] == 'endpoint_not_visually_reviewed'
    assert reasons['V001:28:0'] == 'evaluation_endpoint_time_gap'
    assert not fixture.output.exists()


def test_changing_truth_keys_does_not_change_windows_or_metric_endpoint_selection(fixture_plan):
    original = mod.load_execution_plan(fixture_plan.path)['selection']
    for identity, evidence in fixture_plan.plan['reviewed_truth'].items():
        if identity not in fixture_plan.plan['gallery'][0]['observation_ids']:
            evidence['physical_annotation_key'] = 'some-other-reviewed-key'
    write_json(fixture_plan.path, fixture_plan.plan)
    updated = mod.load_execution_plan(fixture_plan.path)['selection']
    for key in ('query_observation_ids', 'windows', 'metric_cohort_endpoint_ids', 'metric_cohort_exclusions'):
        assert original[key] == updated[key]


def test_fake_end_to_end_pairing_fixed_thresholds_and_no_mixed_window_filter(monkeypatch, fixture_plan):
    fixture = fixture_plan
    fake = install_fake(monkeypatch, fixture)
    result = mod.run_reidentification(fixture.path, fixture.output)
    assert fake.calls == [10, 11, 20, 21, 22, 23, 24, 25]
    assert fake.integrity_calls == 2
    summary = json.loads(Path(result['summary_path']).read_text())
    assert summary['complete'] and summary['counts']['model_inference_calls'] == 8
    assert summary['counts']['paired_reviewed_windows'] == 2
    assert summary['model_integrity']['max_abs_state_change'] == 0
    assert summary['resource_peaks']['mps_driver_bytes'] == 2008
    assert summary['protocol']['thresholds'] == dict(THRESHOLDS)
    paired = json.loads(Path(result['paired_results_path']).read_text())['operating_points']
    for point in THRESHOLDS:
        left, right = paired[point]['single'], paired[point]['mean']
        assert len(left) == len(right) == 2
        assert all(a['window_observation_ids'] == b['window_observation_ids'] for a, b in zip(left, right))
        assert all(a['used_observation_ids'] == [a['endpoint_observation_id']] for a in left)
        assert all(b['used_observation_ids'] == b['window_observation_ids'] for b in right)
        assert all(a['threshold'] == THRESHOLDS[point] for a in left + right)
        assert right[0]['mixed_reviewed_truth_window'] is True
        assert right[0]['physical_annotation_key'] == 'bag-B'
        assert paired[point]['summary']['single_frame']['known_windows'] == 1
        assert paired[point]['summary']['single_frame']['unknown_windows'] == 1
    assert paired['fpir5']['summary']['unit_embedding_mean']['fpir'] == 0
    assert paired['fpir10']['summary']['unit_embedding_mean']['fpir'] == 1
    video = json.loads(Path(result['video_results']['V001']).read_text())
    rows = {row['observation_id']: row for row in video['observations']}
    assert rows['V001:0:0']['single'] is rows['V001:0:0']['multi'] is None
    assert rows['V001:7:0']['single'] is None
    assert rows['V001:22:0']['single'] is None
    assert rows['V001:16:0']['single'] is not None and 'visual_truth' not in rows['V001:16:0']
    assert rows['V001:16:0']['evaluated_in_paired_metrics'] is False
    assert rows['V001:13:0']['evaluated_in_paired_metrics'] is True
    with np.load(fixture.output / 'embeddings.npz', allow_pickle=False) as saved:
        assert saved['embeddings'].shape == (8, 128)
        assert saved['embeddings'].dtype == np.float32 and saved['observation_ids'].dtype.kind == 'U'
    assert not (fixture.output / '.reid-in-progress.json').exists()
    before = Path(result['summary_path']).read_bytes()
    with pytest.raises(FileExistsError):
        mod.run_reidentification(fixture.path, fixture.output)
    assert Path(result['summary_path']).read_bytes() == before


@pytest.mark.parametrize('change', ['missing_review', 'wrong_key', 'duplicate_pair', 'too_early_pair'])
def test_invalid_gallery_is_rejected_before_model_load(monkeypatch, fixture_plan, change):
    fixture = fixture_plan
    first, second = fixture.plan['gallery'][0]['observation_ids']
    if change == 'missing_review': fixture.plan['reviewed_truth'].pop(first)
    elif change == 'wrong_key': fixture.plan['reviewed_truth'][second]['physical_annotation_key'] = 'bag-B'
    elif change == 'duplicate_pair': fixture.plan['gallery'][0]['observation_ids'] = [first, first]
    elif change == 'too_early_pair': fixture.plan['registration_gap_seconds'] = 1.
    write_json(fixture.path, fixture.plan)
    monkeypatch.setattr(mod, '_create_embedder', lambda root: pytest.fail('Model must not load'))
    with pytest.raises(ValueError):
        mod.run_reidentification(fixture.path, fixture.output)
    assert not fixture.output.exists()


@pytest.mark.parametrize('change', ['raw_bytes', 'pixel_hash', 'track', 'missing_row', 'outside_crop_directory'])
def test_crop_byte_pixel_and_source_binding_fail_closed(monkeypatch, fixture_plan, change):
    fixture = fixture_plan
    row = fixture.crops['observations'][0]
    if change == 'raw_bytes': Path(row['crop_path']).write_bytes(b'corrupt')
    elif change == 'pixel_hash': row['crop_pixel_sha256'] = '0' * 64
    elif change == 'track': row['tracker_id'] = 99
    elif change == 'missing_row': fixture.crops['observations'].pop()
    elif change == 'outside_crop_directory':
        outside = fixture.path.parent / 'outside.png'
        outside.write_bytes(Path(row['crop_path']).read_bytes())
        row['crop_path'] = str(outside)
    write_json(fixture.crop_path, fixture.crops)
    monkeypatch.setattr(mod, '_create_embedder', lambda root: pytest.fail('Model must not load'))
    with pytest.raises(ValueError):
        mod.run_reidentification(fixture.path, fixture.output)
    assert not fixture.output.exists()


@pytest.mark.parametrize('change', ['multi_count', 'short_gap', 'long_window', 'overlap_allowed', 'reuse_allowed', 'short_endpoint_gap'])
def test_invalid_query_evaluation_protocol_is_rejected(fixture_plan, change):
    fixture = fixture_plan
    key, value = {'multi_count': ('multi_frames', 3), 'short_gap': ('multi_min_gap_seconds', .1),
        'long_window': ('multi_max_span_seconds', 3.), 'overlap_allowed': ('evaluation_disjoint_windows', False),
        'reuse_allowed': ('evaluation_no_near_reuse', False),
        'short_endpoint_gap': ('evaluation_min_endpoint_gap_seconds', .5)}[change]
    fixture.plan[key] = value
    write_json(fixture.path, fixture.plan)
    with pytest.raises(ValueError):
        mod.load_execution_plan(fixture.path)


def test_tampered_model_state_stops_without_complete_results(monkeypatch, fixture_plan):
    fake = install_fake(monkeypatch, fixture_plan)
    fake.on_embed = lambda: fake.metadata.update(model_state_sha256='0' * 64)
    with pytest.raises(mod.ReidentificationError, match='exact frozen'):
        mod.run_reidentification(fixture_plan.path, fixture_plan.output)
    failure = json.loads((fixture_plan.output / 'failure.json').read_text())
    assert failure['complete'] is False and failure['completed_model_inference_calls'] == 8
    assert not (fixture_plan.output / 'summary.json').exists()
    assert not (fixture_plan.output / 'embeddings.npz').exists()


def test_source_change_during_model_execution_stops_publication(monkeypatch, fixture_plan):
    fake = install_fake(monkeypatch, fixture_plan)
    fake.on_embed = lambda: fixture_plan.video.write_bytes(b'changed source')
    with pytest.raises(mod.ReidentificationError, match='changed'):
        mod.run_reidentification(fixture_plan.path, fixture_plan.output)
    assert (fixture_plan.output / 'failure.json').exists()
    assert not (fixture_plan.output / 'summary.json').exists()


def test_evaluation_window_ids_cannot_be_reused_even_after_endpoint_gap(fixture_plan):
    fixture = fixture_plan
    prior = fixture.plan['reviewed_truth'].pop('V001:13:0')
    fixture.plan['reviewed_truth']['V001:16:0'] = {**prior, 'review_evidence_frames': [16]}
    write_json(fixture.path, fixture.plan)
    selection = mod.load_execution_plan(fixture.path)['selection']
    reasons = {item['observation_id']: item['reason'] for item in selection['metric_cohort_exclusions']}
    assert selection['metric_cohort_endpoint_ids'] == ['V001:16:0', 'V001:28:0']
    assert reasons['V001:25:0'] == 'evaluation_window_observation_reuse'


def copy_crop_identity(fixture, source_id, destination_id):
    by_id = {row['observation_id']: row for row in fixture.crops['observations']}
    source, destination = by_id[source_id], by_id[destination_id]
    Path(destination['crop_path']).write_bytes(Path(source['crop_path']).read_bytes())
    for key in ('crop_raw_sha256', 'crop_pixel_sha256', 'phash64', 'dhash64'):
        destination[key] = source[key]
    write_json(fixture.crop_path, fixture.crops)


def test_evaluation_rejects_near_reuse_with_distinct_observation_ids(fixture_plan):
    fixture = fixture_plan
    copy_crop_identity(fixture, 'V001:13:0', 'V001:25:0')
    selection = mod.load_execution_plan(fixture.path)['selection']
    reasons = {item['observation_id']: item['reason'] for item in selection['metric_cohort_exclusions']}
    assert selection['metric_cohort_endpoint_ids'] == ['V001:13:0']
    assert reasons['V001:25:0'] == 'evaluation_window_near_reuse'
    assert reasons['V001:28:0'] == 'evaluation_window_near_reuse'


def test_window_uses_latest_nonduplicate_history_without_truth_filter(fixture_plan):
    fixture = fixture_plan
    copy_crop_identity(fixture, 'V001:13:0', 'V001:16:0')
    selection = mod.load_execution_plan(fixture.path)['selection']
    assert selection['windows']['V001:16:0'] == ['V001:10:0', 'V001:16:0']
    assert 'V001:16:0' not in fixture.plan['reviewed_truth']


def test_no_reviewed_query_cohort_remains_explicitly_unevaluable(monkeypatch, fixture_plan):
    fixture = fixture_plan
    gallery_ids = set(fixture.plan['gallery'][0]['observation_ids'])
    fixture.plan['reviewed_truth'] = {key: value for key, value in fixture.plan['reviewed_truth'].items()
                                      if key in gallery_ids}
    write_json(fixture.path, fixture.plan)
    fake = install_fake(monkeypatch, fixture)
    result = mod.run_reidentification(fixture.path, fixture.output)
    summary = json.loads(Path(result['summary_path']).read_text())
    assert len(fake.calls) == 8 and summary['counts']['paired_reviewed_windows'] == 0
    for point in THRESHOLDS:
        assert summary['paired'][point]['evaluable'] is False
        assert summary['paired'][point]['single_frame']['fpir'] is None
        assert summary['paired'][point]['single_frame']['fnir'] is None


@pytest.mark.parametrize('change', [
    {'device': 'cpu'}, {'cpu_fallback': True}, {'epoch': 4},
    {'checkpoint_sha256': '0' * 64}, {'model_state_sha256': '0' * 64},
])
def test_wrong_model_contract_never_embeds(monkeypatch, fixture_plan, change):
    fake = install_fake(monkeypatch, fixture_plan)
    fake.metadata.update(change)
    with pytest.raises(mod.ReidentificationError, match='exact frozen'):
        mod.run_reidentification(fixture_plan.path, fixture_plan.output)
    assert fake.calls == []
    assert not (fixture_plan.output / 'summary.json').exists()
