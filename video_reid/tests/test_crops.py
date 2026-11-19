"""Synthetic decoder/crop tests; no actual video, model, or evaluation data."""
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from video_reid import crops as module
from video_reid.protocol import crop_fingerprints


class FakeCapture:
    def __init__(self, frames, *, timestamps=None, on_read=None):
        self.frames = frames
        self.timestamps = timestamps or [index / 10 for index in range(len(frames))]
        self.index = -1
        self.released = False
        self.on_read = on_read

    def read(self):
        self.index += 1
        if self.on_read:
            self.on_read(self.index)
        return ((True, self.frames[self.index]) if self.index < len(self.frames)
                else (False, None))

    def get(self, key):
        assert key == 'msec'
        return self.timestamps[self.index] * 1000

    def release(self):
        self.released = True


def setup(monkeypatch, tmp_path, *, mutate_payload=None, frames=None, timestamps=None, on_read=None):
    video = tmp_path / 'synthetic.mov'
    video.write_bytes(b'synthetic-source-not-a-video')
    detection_path = tmp_path / 'detections.json'
    metadata = {'backend': 'FFMPEG', 'orientation_auto': True,
                'rotation_metadata_degrees': 90., 'stored_width': 64, 'stored_height': 96,
                'reported_width': 96, 'reported_height': 64, 'source_fps_metadata': 10.,
                'frame_count_metadata': 5,
                'coordinate_space': 'display_oriented_full_frame_xyxy_pixels',
                'timestamp_source': 'opencv_CAP_PROP_POS_MSEC',
                'nominal_timestamp_source': 'frame_index/source_fps_metadata'}
    boxes = [
        [[.9, .9, 32.1, 32.1], [60, 0, 80, 20]],
        [[-2.2, 2.1, 40.2, 40.1]],
        [[120, 0, 160, 40]],
    ]
    payload = {'schema_version': 1, 'complete': True,
        'video': {'name': video.name, 'sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
                  'bytes': video.stat().st_size, **metadata, 'decoded_width': 96, 'decoded_height': 64},
        'summary': {'decoded_frames': 5, 'processed_frames': 3, 'detections': 4},
        'frames': [{'frame_index': index * 2, 'timestamp_seconds': index * .2,
                    'width': 96, 'height': 64,
                    'detections': [{'xyxy': xyxy, 'track_id': box_index + 1,
                                    'class_id': 28, 'confidence': .8}
                                   for box_index, xyxy in enumerate(frame_boxes)]}
                   for index, frame_boxes in enumerate(boxes)]}
    if mutate_payload:
        mutate_payload(payload)
    detection_path.write_text(json.dumps(payload), encoding='utf-8')
    if frames is None:
        pixels = np.indices((64, 96))
        frames = [np.stack([(pixels[0] + index) % 256, (pixels[1] + index * 2) % 256,
                            (pixels[0] + pixels[1] + index * 3) % 256], axis=-1).astype(np.uint8)
                  for index in range(5)]
    capture = FakeCapture(frames, timestamps=timestamps, on_read=on_read)
    monkeypatch.setitem(sys.modules, 'cv2', SimpleNamespace(CAP_PROP_POS_MSEC='msec'))
    monkeypatch.setattr(module, 'open_oriented_video', lambda path: (capture, copy.deepcopy(metadata)))
    return video, detection_path, capture, payload


def run(monkeypatch, tmp_path, **kwargs):
    video, detections, capture, payload = setup(monkeypatch, tmp_path, **kwargs)
    result = module.create_crops(video, detections, tmp_path / 'out')
    return result, json.loads(Path(result['observations_path']).read_text()), capture, payload


@pytest.mark.parametrize('xyxy,expected', [
    ([.9, .9, 32.1, 32.1], [0, 0, 33, 33]),
    ([-2.2, 2.1, 100.3, 65.2], [0, 2, 96, 64]),
    ([0, 0, 32, 32], [0, 0, 32, 32]),
    ([120, 0, 160, 40], [96, 0, 96, 40]),
])
def test_floor_ceil_then_clip_without_resize(xyxy, expected):
    assert module.crop_bounds(xyxy, 96, 64) == expected


@pytest.mark.parametrize('xyxy,width,height', [
    ([0, 0, 0, 32], 96, 64), ([0, 0, 32, float('nan')], 96, 64),
    ([0, False, 32, 32], 96, 64), ([0, 0, 32], 96, 64),
    ([0, 0, 32, 32], True, 64), ([0, 0, 32, 32], 96, 0),
])
def test_invalid_box_is_not_silently_repaired(xyxy, width, height):
    with pytest.raises(module.CropError):
        module.crop_bounds(xyxy, width, height)


def test_all_detections_bound_to_original_frame_index_track_and_lossless_pixels(monkeypatch, tmp_path):
    video, detections, capture, _ = setup(monkeypatch, tmp_path)
    originals = {path: path.read_bytes() for path in (video, detections)}
    result = module.create_crops(video, detections, tmp_path / 'out',
        expected_video_sha256=module.sha256_file(video),
        expected_detections_sha256=module.sha256_file(detections))
    payload = json.loads(Path(result['observations_path']).read_text())
    assert capture.released and capture.index == 5 and payload['complete'] is True
    assert payload['schema'] == module.SCHEMA
    assert result['observations_sha256'] == module.sha256_file(result['observations_path'])
    assert payload['detections_sha256'] == module.sha256_file(detections)
    assert payload['summary'] == json.loads(Path(result['summary_path']).read_text())
    assert payload['summary']['written_crops'] == 2
    assert payload['summary']['input_detections'] == 4
    assert payload['summary']['excluded_detections'] == 2
    assert payload['summary']['exclusions_by_reason'] == {
        'minimum_crop_edge_below_32': 1, 'empty_after_clipping': 1}
    assert payload['summary']['track_ids_are_ground_truth'] is False
    assert payload['summary']['model_inference_calls'] == 0
    assert [row['observation_id'] for row in payload['observations']] == ['synthetic:0:0', 'synthetic:2:0']
    assert [row['observation_id'] for row in payload['exclusions']] == ['synthetic:0:1', 'synthetic:4:0']
    assert payload['observations'][0]['bbox_xyxy'] == [0, 0, 33, 33]
    assert payload['observations'][1]['bbox_xyxy'] == [0, 2, 41, 41]
    assert payload['observations'][1]['source_bbox_xyxy'] == [-2.2, 2.1, 40.2, 40.1]
    for row in payload['observations']:
        assert row['tracker_id'] == 1 and row['detection_index'] == 0
        assert row['detector_confidence'] == .8
        assert not {'physical_annotation_key', 'visual_features', 'continuity_evidence'} & row.keys()
        path = Path(row['crop_path'])
        assert path.is_absolute() and path.suffix == '.png'
        assert row['crop_raw_sha256'] == module.sha256_file(path)
        left, top, right, bottom = row['bbox_xyxy']
        with Image.open(path) as image:
            assert image.format == 'PNG' and image.mode == 'RGB'
            assert image.size == (right - left, bottom - top)
            assert np.array_equal(np.asarray(image), capture.frames[row['frame_index']][top:bottom, left:right, ::-1])
            assert crop_fingerprints(image) == {key: row[key] for key in
                ('crop_pixel_sha256', 'phash64', 'dhash64')}
    assert all(path.read_bytes() == original for path, original in originals.items())
    assert not (tmp_path / 'out' / '.crop-in-progress.json').exists()


def test_exactly_32_pixels_is_eligible(monkeypatch, tmp_path):
    def update(payload):
        payload['frames'][0]['detections'][0]['xyxy'] = [0, 0, 32, 32]
    _, payload, _, _ = run(monkeypatch, tmp_path, mutate_payload=update)
    assert payload['observations'][0]['bbox_xyxy'] == [0, 0, 32, 32]
    assert payload['summary']['minimum_saved_width'] == 32


def test_existing_even_empty_directory_is_never_overwritten(monkeypatch, tmp_path):
    video, detections, capture, _ = setup(monkeypatch, tmp_path)
    output = tmp_path / 'out'
    output.mkdir()
    with pytest.raises(FileExistsError, match='existing crop output'):
        module.create_crops(video, detections, output)
    assert not list(output.iterdir()) and capture.index == -1


@pytest.mark.parametrize('field', ['expected_video_sha256', 'expected_detections_sha256'])
def test_trusted_pin_mismatch_fails_before_decode_or_output(monkeypatch, tmp_path, field):
    video, detections, capture, _ = setup(monkeypatch, tmp_path)
    with pytest.raises(module.CropError, match='trusted SHA-256'):
        module.create_crops(video, detections, tmp_path / 'out', **{field: '0' * 64})
    assert capture.index == -1 and not (tmp_path / 'out').exists()


@pytest.mark.parametrize('mutate', [
    lambda p: p.update(complete=False),
    lambda p: p['video'].update(sha256='0' * 64),
    lambda p: p['video'].update(bytes=1),
    lambda p: p['video'].update(coordinate_space='raw_landscape'),
    lambda p: p['video'].update(decoded_width=64),
    lambda p: p['frames'][1].update(frame_index=0),
    lambda p: p['frames'][1].update(timestamp_seconds=0),
    lambda p: p['frames'][0].update(width=True),
    lambda p: p['frames'][0]['detections'][0].update(track_id=True),
    lambda p: p['frames'][0]['detections'][0].update(confidence=1.1),
    lambda p: p['frames'][0]['detections'][0].update(class_id=27),
    lambda p: p['frames'][0]['detections'][1].update(track_id=1),
    lambda p: p['summary'].update(detections=3),
])
def test_invalid_source_detection_reference_never_creates_output(monkeypatch, tmp_path, mutate):
    video, detections, capture, _ = setup(monkeypatch, tmp_path, mutate_payload=mutate)
    with pytest.raises(module.CropError):
        module.create_crops(video, detections, tmp_path / 'out')
    assert capture.index == -1 and not (tmp_path / 'out').exists()


@pytest.mark.parametrize('kind', ['nan', 'duplicate_keys', 'not_object'])
def test_ambiguous_json_is_rejected(monkeypatch, tmp_path, kind):
    video, detections, _, _ = setup(monkeypatch, tmp_path)
    detections.write_text({'nan': '{"x": NaN}', 'duplicate_keys': '{"x":1,"x":2}',
                          'not_object': '[]'}[kind])
    with pytest.raises(module.CropError):
        module.create_crops(video, detections, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('kind', ['timestamp', 'nonmonotonic', 'dimensions', 'short', 'long'])
def test_decoder_disagreement_fails_closed_and_releases(monkeypatch, tmp_path, kind):
    kwargs = {}
    if kind == 'timestamp':
        kwargs['timestamps'] = [0, .1, .21, .3, .4]
    if kind == 'nonmonotonic':
        kwargs['timestamps'] = [0, .1, .1, .3, .4]
    if kind in {'dimensions', 'short', 'long'}:
        count = 4 if kind == 'short' else 6 if kind == 'long' else 5
        kwargs['frames'] = [np.zeros((64, 96, 3), dtype=np.uint8) for _ in range(count)]
        if kind == 'dimensions':
            kwargs['frames'][1] = np.zeros((96, 64, 3), dtype=np.uint8)
    video, detections, capture, _ = setup(monkeypatch, tmp_path, **kwargs)
    with pytest.raises(module.CropError):
        module.create_crops(video, detections, tmp_path / 'out')
    assert capture.released and not (tmp_path / 'out' / 'observations.json').exists()
    assert (tmp_path / 'out' / '.crop-in-progress.json').exists()


@pytest.mark.parametrize('which', ['video', 'detection'])
def test_source_mutation_during_decoding_prevents_publication(monkeypatch, tmp_path, which):
    video, detections, capture, _ = setup(monkeypatch, tmp_path)
    path = video if which == 'video' else detections
    capture.on_read = lambda index: path.write_bytes(b'changed') if index == 1 else None
    with pytest.raises(module.CropError, match='changed during crop extraction'):
        module.create_crops(video, detections, tmp_path / 'out')
    assert capture.released and not (tmp_path / 'out' / 'observations.json').exists()


def test_saved_crop_mutation_prevents_publication(monkeypatch, tmp_path):
    video, detections, capture, _ = setup(monkeypatch, tmp_path)
    original = module._write_crop

    def corrupt(frame, bounds, path):
        result = original(frame, bounds, path)
        path.write_bytes(b'changed PNG')
        return result

    monkeypatch.setattr(module, '_write_crop', corrupt)
    with pytest.raises(module.CropError, match='saved PNG crop changed'):
        module.create_crops(video, detections, tmp_path / 'out')
    assert capture.released and not (tmp_path / 'out' / 'observations.json').exists()


def test_completed_empty_detection_result_is_not_treated_as_accuracy(monkeypatch, tmp_path):
    def update(payload):
        for frame in payload['frames']:
            frame['detections'] = []
        payload['summary']['detections'] = 0
    _, payload, _, _ = run(monkeypatch, tmp_path, mutate_payload=update)
    assert payload['observations'] == [] and payload['exclusions'] == []
    assert payload['summary']['written_crops'] == 0
    assert payload['summary']['minimum_saved_width'] is None
    assert 'accuracy' not in payload['summary']
