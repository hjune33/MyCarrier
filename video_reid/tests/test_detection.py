"""Synthetic detector/track regression tests; no video or pretrained inference."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from video_reid import detection as module
from video_reid.detection import Detection, IoUTracker, box_iou, filter_suitcase_detections


def box(x=0, y=0, size=10, *, score=0.8, class_id=28):
    return Detection((x, y, x + size, y + size), score, class_id)


def step(tracker, detections, index=0, **kwargs):
    return tracker.update(detections, frame_index=index, timestamp_seconds=index / 5,
                          width=100, height=100, **kwargs)


def test_box_iou_geometry():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert box_iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_tracker_lifecycle_and_gap_recovery():
    tracker = IoUTracker(max_missed=2, min_hits=2)
    assert step(tracker, [box()])[0]['track_state'] == 'tentative'
    assert step(tracker, [box(1)], 1)[0]['track_state'] == 'confirmed'
    step(tracker, [], 2)
    step(tracker, [], 3)
    assert tracker.summaries()[0]['state'] == 'lost'
    assert step(tracker, [box(2)], 4)[0]['track_id'] == 1
    assert tracker.summaries()[0]['missed_processed_frames'] == 0
    ended = tracker.finish()[0]
    assert ended['observations'] == 3
    assert ended['first_frame_index'] == 0 and ended['last_frame_index'] == 4
    assert ended['state'] == 'ended' and ended['end_reason'] == 'end_of_video'
    with pytest.raises(RuntimeError, match='cannot be reused'):
        step(tracker, [box()], 5)


def test_expiration_creates_new_monotonic_id_and_new_run_restarts_ids():
    tracker = IoUTracker(max_missed=1)
    assert step(tracker, [box()])[0]['track_id'] == 1
    step(tracker, [], 1)
    step(tracker, [], 2)
    assert tracker.summaries()[0]['end_reason'] == 'max_missed_exceeded'
    assert step(tracker, [box()], 3)[0]['track_id'] == 2
    assert step(IoUTracker(), [box()])[0]['track_id'] == 1


def test_max_missed_zero_and_original_frame_gaps():
    tracker = IoUTracker(max_missed=0, min_hits=1)
    assert step(tracker, [box()])[0]['track_state'] == 'confirmed'
    assert step(tracker, [box()], 100)[0]['track_id'] == 1
    step(tracker, [], 101)
    assert step(tracker, [box()], 102)[0]['track_id'] == 2


def test_matching_is_class_aware():
    tracker = IoUTracker()
    first = step(tracker, [box(class_id=26), box(class_id=28)])
    second = step(tracker, [box(class_id=28)], 1)
    assert first[0]['class_id'] == 26
    assert second[0]['track_id'] == 2


def test_hungarian_gating_preserves_two_matches_when_greedy_would_lose_one():
    tracker = IoUTracker(iou_threshold=0.3)
    step(tracker, [box(0), box(6)])
    detections = [Detection((2, 0, 12, 10), .9), Detection((0, 0, 6, 10), .9)]
    matched = step(tracker, detections, 1)
    assert [(r['xyxy'], r['track_id']) for r in matched] == [
        ([0., 0., 6., 10.], 1), ([2., 0., 12., 10.], 2)]
    assert len(tracker.summaries()) == 2


def test_detection_order_and_exact_ties_are_deterministic():
    def run(reverse):
        tracker = IoUTracker()
        initial = [box(0), box(30), box(0, score=.7)]
        later = [box(1), box(31), box(1, score=.7)]
        return [step(tracker, list(reversed(initial)) if reverse else initial),
                step(tracker, list(reversed(later)) if reverse else later, 1)]
    assert run(False) == run(True)
    assert [r['track_id'] for r in run(False)[1]] == [1, 2, 3]


def test_iou_exact_boundary_matches_and_below_boundary_does_not():
    tracker = IoUTracker(iou_threshold=1 / 3)
    step(tracker, [box()])
    assert step(tracker, [box(5)], 1)[0]['track_id'] == 1
    tracker = IoUTracker(iou_threshold=1 / 3 + 1e-9)
    step(tracker, [box()])
    assert step(tracker, [box(5)], 1)[0]['track_id'] == 2


@pytest.mark.parametrize('kwargs', [
    {'iou_threshold': 0}, {'iou_threshold': 1.1}, {'iou_threshold': float('nan')},
    {'max_missed': -1}, {'max_missed': True}, {'min_hits': 0}, {'min_hits': 1.5},
])
def test_invalid_tracker_configuration(kwargs):
    with pytest.raises(ValueError):
        IoUTracker(**kwargs)


@pytest.mark.parametrize('detection', [
    Detection((-1, 0, 10, 10), .9), Detection((0, 0, 101, 10), .9),
    Detection((0, 0, 0, 10), .9), Detection((10, 0, 0, 10), .9),
    Detection((0, 0, float('nan'), 10), .9), Detection((0, 0, 10, 10), float('inf')),
    Detection((0, 0, 10, 10), 1.01), Detection((0, 0, 10, 10), .9, True),
    Detection((0, 0, 10), .9), Detection(None, .9), Detection(1, .9),
    {'xyxy': (0, 0, 10, 10)},
])
def test_invalid_detection_batch_does_not_mutate_state(detection):
    tracker = IoUTracker()
    step(tracker, [box()])
    original = tracker.summaries()
    with pytest.raises(ValueError):
        step(tracker, [box(2), detection], 1)
    assert tracker.summaries() == original
    assert step(tracker, [box(1)], 1)[0]['track_id'] == 1


@pytest.mark.parametrize('changes', [
    {'frame_index': 0, 'timestamp_seconds': .1},
    {'frame_index': 1, 'timestamp_seconds': 0},
    {'frame_index': True, 'timestamp_seconds': .1},
    {'frame_index': 1, 'timestamp_seconds': float('nan')},
    {'frame_index': 1, 'timestamp_seconds': .1, 'width': 101},
    {'frame_index': 1, 'timestamp_seconds': .1, 'height': False},
])
def test_invalid_frame_metadata_does_not_mutate_state(changes):
    tracker = IoUTracker()
    step(tracker, [box()])
    original = tracker.summaries()
    args = {'frame_index': 1, 'timestamp_seconds': .1, 'width': 100, 'height': 100}
    args.update(changes)
    with pytest.raises(ValueError):
        tracker.update([box()], **args)
    assert tracker.summaries() == original


def test_class_confidence_and_bounds_filter_records_rejections():
    boxes = [[0, 0, 10, 10]] * 5 + [[-1, 0, 10, 10]]
    accepted, rejected = filter_suitcase_detections(boxes,
        [.25, .24999, .99, float('nan'), .9, .9], [28, 28, 26, 28, 28.1, 28],
        width=100, height=100, conf=.25)
    assert accepted == [box(score=.25)]
    assert [r['reason'] for r in rejected] == ['below_confidence', 'non_suitcase_class',
        'invalid_numeric_or_bounds', 'invalid_numeric_or_bounds', 'invalid_numeric_or_bounds']
    with pytest.raises(ValueError, match='row counts'):
        filter_suitcase_detections([[0, 0, 1, 1]], [], [], width=100, height=100)


class FakeCapture:
    def __init__(self, *, frame_count=5, backend='FFMPEG', rotation=90, orientation_auto=True,
                 bad_timestamp=False, reported_count=None):
        self.frames = [np.zeros((64, 96, 3), dtype=np.uint8) for _ in range(frame_count)]
        self.index, self.released = -1, False
        self.backend, self.rotation = backend, rotation
        self.orientation_auto = orientation_auto
        self.auto_enabled = 1
        self.bad_timestamp = bad_timestamp
        self.reported_count = frame_count if reported_count is None else reported_count

    def isOpened(self):
        return True

    def getBackendName(self):
        return self.backend

    def set(self, key, value):
        if self.orientation_auto:
            self.auto_enabled = value
        return self.orientation_auto

    def get(self, key):
        return {'orientation_auto': self.auto_enabled, 'rotation': self.rotation,
                'fps': 10, 'width': 96 if self.auto_enabled else 64,
                'height': 64 if self.auto_enabled else 96, 'count': self.reported_count,
                'msec': 0 if self.bad_timestamp else max(0, self.index) * 100}[key]

    def read(self):
        self.index += 1
        return (True, self.frames[self.index]) if self.index < len(self.frames) else (False, None)

    def release(self):
        self.released = True


def install_fake_cv2(monkeypatch, capture):
    fake = SimpleNamespace(VideoCapture=lambda *args: capture, CAP_FFMPEG=1900,
        CAP_PROP_ORIENTATION_AUTO='orientation_auto', CAP_PROP_ORIENTATION_META='rotation',
        CAP_PROP_FPS='fps', CAP_PROP_FRAME_WIDTH='width', CAP_PROP_FRAME_HEIGHT='height',
        CAP_PROP_FRAME_COUNT='count', CAP_PROP_POS_MSEC='msec')
    monkeypatch.setitem(sys.modules, 'cv2', fake)


def test_orientation_contract_and_source_preservation(monkeypatch, tmp_path):
    source = tmp_path / 'source.mov'
    source.write_bytes(b'untouched source')
    capture = FakeCapture()
    install_fake_cv2(monkeypatch, capture)
    actual, metadata = module.open_oriented_video(source)
    try:
        assert actual is capture and metadata['orientation_auto'] is True
        assert metadata['rotation_metadata_degrees'] == 90
        assert (metadata['stored_width'], metadata['stored_height']) == (64, 96)
        assert (metadata['reported_width'], metadata['reported_height']) == (96, 64)
        assert metadata['coordinate_space'] == 'display_oriented_full_frame_xyxy_pixels'
        assert source.read_bytes() == b'untouched source'
    finally:
        actual.release()


@pytest.mark.parametrize('kwargs', [{'backend': 'OTHER'}, {'orientation_auto': False}, {'rotation': 45}])
def test_unsupported_orientation_fails_closed_and_releases(monkeypatch, tmp_path, kwargs):
    source = tmp_path / 'source.mov'
    source.write_bytes(b'video')
    capture = FakeCapture(**kwargs)
    install_fake_cv2(monkeypatch, capture)
    with pytest.raises(ValueError):
        module.open_oriented_video(source)
    assert capture.released


def test_explicit_device_does_not_fallback(monkeypatch):
    import torch
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='no fallback'):
        module._selected_device('mps')
    for device in ('cuda', 'auto', '0'):
        with pytest.raises(ValueError, match='explicit local'):
            module._selected_device(device)
    assert module._selected_device('cpu') == 'cpu'
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    with pytest.raises(RuntimeError, match='fallback'):
        module._selected_device('mps')


class FakeTensor:
    def __init__(self, data):
        self.data = np.array(data)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.data


def install_fake_detector(monkeypatch, *, on_predict=None, device='cpu', empty=False):
    import torch
    parameter = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
    backend = SimpleNamespace(parameters=lambda: [parameter], training=False)

    class FakeYOLO:
        names = {28: 'suitcase'}
        calls = []

        def __init__(self, *args, **kwargs):
            self.model = SimpleNamespace(eval=lambda: None, parameters=lambda: [parameter])
            self.predictor = SimpleNamespace(device=device, model=SimpleNamespace(backend=SimpleNamespace(model=backend)))

        def to(self, selected):
            assert selected == 'cpu'

        def predict(self, **kwargs):
            self.calls.append(kwargs)
            if on_predict:
                on_predict()
            boxes = SimpleNamespace(xyxy=FakeTensor([] if empty else [[1, 2, 20, 30]]),
                                    conf=FakeTensor([] if empty else [.75]),
                                    cls=FakeTensor([] if empty else [28]))
            return [SimpleNamespace(orig_shape=kwargs['source'].shape[:2], boxes=boxes,
                                    speed={'preprocess': .2, 'inference': .3, 'postprocess': .1})]

    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=FakeYOLO))
    return FakeYOLO


def setup_fake_run(monkeypatch, tmp_path, **capture_kwargs):
    video, weights = tmp_path / 'input.mov', tmp_path / 'yolo11n.pt'
    video.write_bytes(b'synthetic-not-a-video')
    weights.write_bytes(b'synthetic-not-model-weights')
    capture = FakeCapture(**capture_kwargs)
    install_fake_cv2(monkeypatch, capture)
    detector = install_fake_detector(monkeypatch)
    return video, weights, capture, detector


def test_synthetic_runner_preserves_all_frame_boxes_timing_and_hashes(monkeypatch, tmp_path):
    video, weights, capture, detector = setup_fake_run(monkeypatch, tmp_path)
    model_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    result = module.run_detection(video, weights, tmp_path / 'out', device='cpu',
                                  expected_model_sha256=model_sha)
    payload = json.loads(Path(result['detections_path']).read_text())
    assert capture.released and payload['complete']
    assert [f['frame_index'] for f in payload['frames']] == [0, 2, 4]
    assert [f['timestamp_seconds'] for f in payload['frames']] == [0, .2, .4]
    assert all(f['width'] == 96 and f['height'] == 64 for f in payload['frames'])
    assert all(f['detections'][0]['xyxy'] == [1., 2., 20., 30.] for f in payload['frames'])
    assert all(f['detections'][0]['track_id'] == 1 for f in payload['frames'])
    assert payload['tracks'][0]['observations'] == 3
    assert payload['summary']['frame_count_matches_metadata']
    assert payload['summary']['actual_detector_device'] == 'cpu'
    assert payload['model']['sha256'] == model_sha
    assert all(call['classes'] == [28] and call['quantize'] == 32 and not call['save']
               for call in detector.calls)
    assert video.read_bytes() == b'synthetic-not-a-video'
    assert weights.read_bytes() == b'synthetic-not-model-weights'
    assert set(p.name for p in (tmp_path / 'out').iterdir()) == {'detections.json'}
    before = Path(result['detections_path']).read_bytes()
    with pytest.raises(FileExistsError):
        module.run_detection(video, weights, tmp_path / 'out', device='cpu')
    assert Path(result['detections_path']).read_bytes() == before


@pytest.mark.parametrize('capture_kwargs, message', [
    ({'bad_timestamp': True}, 'timestamps'),
    ({'reported_count': 6}, 'coverage'),
    ({'frame_count': 0}, 'No video frames'),
])
def test_invalid_decode_never_publishes_complete_result(monkeypatch, tmp_path, capture_kwargs, message):
    video, weights, capture, _ = setup_fake_run(monkeypatch, tmp_path, **capture_kwargs)
    with pytest.raises(ValueError, match=message):
        module.run_detection(video, weights, tmp_path / 'out', device='cpu')
    assert capture.released
    assert not (tmp_path / 'out' / 'detections.json').exists()


def test_input_change_during_prediction_rejects_result(monkeypatch, tmp_path):
    video, weights, capture, _ = setup_fake_run(monkeypatch, tmp_path)
    install_fake_detector(monkeypatch, on_predict=lambda: video.write_bytes(b'changed'))
    with pytest.raises(ValueError, match='changed during'):
        module.run_detection(video, weights, tmp_path / 'out', device='cpu')
    assert capture.released
    assert not (tmp_path / 'out' / 'detections.json').exists()


def test_empty_detection_frames_remain_in_complete_result(monkeypatch, tmp_path):
    video, weights, _, _ = setup_fake_run(monkeypatch, tmp_path)
    install_fake_detector(monkeypatch, empty=True)
    result = module.run_detection(video, weights, tmp_path / 'out', device='cpu')
    payload = json.loads(Path(result['detections_path']).read_text())
    assert len(payload['frames']) == 3
    assert all(frame['detections'] == [] for frame in payload['frames'])
    assert payload['tracks'] == []
    assert payload['summary']['tracks'] == payload['summary']['detections'] == 0


def test_wrong_weight_sha_rejects_before_loading_detector(monkeypatch, tmp_path):
    video, weights, capture, detector = setup_fake_run(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match='SHA-256'):
        module.run_detection(video, weights, tmp_path / 'out', device='cpu', expected_model_sha256='0' * 64)
    assert not detector.calls


def test_backend_silent_device_change_is_rejected(monkeypatch, tmp_path):
    video, weights, capture, _ = setup_fake_run(monkeypatch, tmp_path)
    install_fake_detector(monkeypatch, device='mps:0')
    with pytest.raises(RuntimeError, match='device/FP32/frozen-eval'):
        module.run_detection(video, weights, tmp_path / 'out', device='cpu')
    assert capture.released
    assert not (tmp_path / 'out' / 'detections.json').exists()


def test_json_publication_refuses_overwrite_and_cleans_temp(tmp_path):
    target = tmp_path / 'result.json'
    module._write_json_exclusive(target, {'first': True})
    original = target.read_bytes()
    with pytest.raises(FileExistsError):
        module._write_json_exclusive(target, {'first': False})
    assert target.read_bytes() == original
    assert list(tmp_path.iterdir()) == [target]
