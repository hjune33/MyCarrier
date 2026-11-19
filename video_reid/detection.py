"""Local COCO suitcase detection and deterministic, geometry-only tracking.

Track IDs are algorithm outputs, never ground-truth or physical carrier IDs.
Coordinates refer to the complete display-oriented decoded frame, before YOLO
letterboxing. No photographs, frames, crops, or model weights are written here.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time
import uuid

import numpy as np


SUITCASE_CLASS_ID = 28
COCO_CLASS_SOURCE = 'https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/coco.yaml'


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int = SUITCASE_CLASS_ID


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def _finite_number(value, name):
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f'{name} must be finite')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be finite') from exc
    if not math.isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _validated_detection(detection, width, height):
    if not isinstance(detection, Detection):
        raise ValueError('Every detection must be a Detection')
    if type(detection.class_id) is not int or detection.class_id < 0:
        raise ValueError('class_id must be a nonnegative integer')
    try:
        coordinates = tuple(detection.xyxy)
    except TypeError as exc:
        raise ValueError('xyxy must have four coordinates') from exc
    if len(coordinates) != 4:
        raise ValueError('xyxy must have four coordinates')
    x1, y1, x2, y2 = tuple(_finite_number(v, 'xyxy') for v in coordinates)
    confidence = _finite_number(detection.confidence, 'confidence')
    if not (0 <= confidence <= 1 and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError('Detection confidence or bounds are invalid')
    return Detection((x1, y1, x2, y2), confidence, detection.class_id)


def box_iou(first, second):
    """IoU for validated xyxy boxes; touching edges have zero intersection."""
    overlap_w = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    overlap_h = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = overlap_w * overlap_h
    union = ((first[2] - first[0]) * (first[3] - first[1])
             + (second[2] - second[0]) * (second[3] - second[1]) - intersection)
    return intersection / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    detection: Detection
    first_frame: int
    last_frame: int
    first_time: float
    last_time: float
    observations: int = 1
    missed: int = 0
    state: str = 'tentative'
    confirmed_once: bool = False
    end_reason: str | None = None

    def summary(self):
        return {'track_id': self.track_id, 'class_id': self.detection.class_id,
                'first_frame_index': self.first_frame, 'last_frame_index': self.last_frame,
                'first_timestamp_seconds': self.first_time, 'last_timestamp_seconds': self.last_time,
                'observations': self.observations, 'missed_processed_frames': self.missed,
                'last_xyxy': list(self.detection.xyxy), 'state': self.state,
                'confirmed_once': self.confirmed_once, 'end_reason': self.end_reason}


class IoUTracker:
    """Class-aware gated Hungarian matching, with no appearance/GT input.

    Assignment maximizes the number of valid matches before their total IoU.
    Canonical box ordering and increasing track ID ordering resolve exact ties
    deterministically in the pinned SciPy runtime. ``max_missed`` counts calls
    with no observation (sampled frames), not original video frame numbers.
    Tracks retain their last observed box across gaps; there is no motion model.
    """

    def __init__(self, *, iou_threshold=0.30, max_missed=5, min_hits=2):
        threshold = _finite_number(iou_threshold, 'iou_threshold')
        if not 0 < threshold <= 1:
            raise ValueError('iou_threshold must be in (0, 1]')
        if type(max_missed) is not int or max_missed < 0:
            raise ValueError('max_missed must be a nonnegative integer')
        _positive_integer(min_hits, 'min_hits')
        self.iou_threshold, self.max_missed, self.min_hits = threshold, max_missed, min_hits
        self._tracks = {}
        self._next_id = 1
        self._last_frame = -1
        self._last_time = -1.0
        self._size = None
        self._finished = False

    def update(self, detections, *, frame_index, timestamp_seconds, width, height):
        if self._finished:
            raise RuntimeError('A finished tracker cannot be reused; start a new instance')
        _positive_integer(width, 'width')
        _positive_integer(height, 'height')
        timestamp = _finite_number(timestamp_seconds, 'timestamp_seconds')
        if (type(frame_index) is not int or frame_index <= self._last_frame
                or timestamp < 0 or timestamp <= self._last_time):
            raise ValueError('Frame indexes and timestamps must strictly increase')
        if self._size is not None and self._size != (width, height):
            raise ValueError('Frame dimensions changed during tracking')
        # Validate the complete batch before mutating any tracker state.
        boxes = [_validated_detection(d, width, height) for d in detections]
        boxes.sort(key=lambda d: (d.class_id, *d.xyxy, -d.confidence))
        active = sorted((t for t in self._tracks.values() if t.state != 'ended'), key=lambda t: t.track_id)
        matches = {}
        if active and boxes:
            from scipy.optimize import linear_sum_assignment
            # Dummy columns make leaving each track unmatched a legal choice.
            costs = np.zeros((len(active), len(boxes) + len(active)), dtype=np.float64)
            costs[:, :len(boxes)] = 1e6
            valid = {}
            cardinality_bonus = min(len(active), len(boxes)) + 1.0
            for row, track in enumerate(active):
                for col, box in enumerate(boxes):
                    overlap = box_iou(track.detection.xyxy, box.xyxy)
                    if track.detection.class_id == box.class_id and overlap >= self.iou_threshold:
                        valid[row, col] = overlap
                        costs[row, col] = -cardinality_bonus - overlap
            rows, cols = linear_sum_assignment(costs)
            matches = {int(col): active[int(row)] for row, col in zip(rows, cols)
                       if (int(row), int(col)) in valid}
        matched_ids = {t.track_id for t in matches.values()}
        for track in active:
            if track.track_id not in matched_ids:
                track.missed += 1
                if track.missed > self.max_missed:
                    track.state, track.end_reason = 'ended', 'max_missed_exceeded'
                else:
                    track.state = 'lost'
        results = []
        for index, box in enumerate(boxes):
            track = matches.get(index)
            if track is None:
                track = _Track(self._next_id, box, frame_index, frame_index, timestamp, timestamp)
                self._tracks[track.track_id] = track
                self._next_id += 1
            else:
                track.detection, track.last_frame, track.last_time = box, frame_index, timestamp
                track.observations += 1
                track.missed = 0
            if track.observations >= self.min_hits:
                track.confirmed_once = True
            track.state = 'confirmed' if track.confirmed_once else 'tentative'
            results.append({'track_id': track.track_id, 'class_id': box.class_id,
                            'class_name': 'suitcase' if box.class_id == SUITCASE_CLASS_ID else str(box.class_id),
                            'confidence': box.confidence, 'xyxy': list(box.xyxy),
                            'track_state': track.state, 'observations': track.observations})
        self._last_frame, self._last_time, self._size = frame_index, timestamp, (width, height)
        return results

    def summaries(self):
        return [t.summary() for t in sorted(self._tracks.values(), key=lambda t: t.track_id)]

    def finish(self):
        for track in self._tracks.values():
            if track.state != 'ended':
                track.state, track.end_reason = 'ended', 'end_of_video'
        self._finished = True
        return self.summaries()


def filter_suitcase_detections(xyxy, confidences, class_ids, *, width, height, conf=0.25):
    """Retain all valid suitcase boxes, recording every rejected detector row.

    Out-of-frame coordinates are rejected rather than silently changed. YOLO's
    normal postprocessing already clips its pixel boxes to the source image.
    """
    _positive_integer(width, 'width')
    _positive_integer(height, 'height')
    threshold = _finite_number(conf, 'conf')
    if not 0 <= threshold <= 1:
        raise ValueError('conf must be in [0, 1]')
    if not (len(xyxy) == len(confidences) == len(class_ids)):
        raise ValueError('Detector output row counts disagree')
    accepted, rejected = [], []
    for index, (box, score, class_id) in enumerate(zip(xyxy, confidences, class_ids)):
        try:
            number = _finite_number(class_id, 'class_id')
            if not number.is_integer() or number < 0:
                raise ValueError('class_id must be a nonnegative integer')
            value = _validated_detection(Detection(tuple(box), score, int(number)), width, height)
            reason = ('non_suitcase_class' if value.class_id != SUITCASE_CLASS_ID
                      else 'below_confidence' if value.confidence < threshold else None)
            if reason:
                rejected.append({'detector_row': index, 'reason': reason})
            else:
                accepted.append(value)
        except (TypeError, ValueError, OverflowError):
            rejected.append({'detector_row': index, 'reason': 'invalid_numeric_or_bounds'})
    return accepted, rejected


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def open_oriented_video(video_path):
    """Return (capture, metadata); caller must release the capture.

    FFmpeg/AVFoundation applies container rotation exactly once. Other backends
    are refused because their orientation behavior is not part of this protocol.
    Frame arrays are OpenCV uint8 BGR, in display-oriented full-frame coordinates.
    """
    import cv2
    path = Path(video_path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError('video_path must be a local regular file')
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise ValueError('FFmpeg could not open the local video')
        backend = capture.getBackendName()
        if backend.upper() not in {'FFMPEG', 'AVFOUNDATION'}:
            raise ValueError('Video backend does not have an approved orientation policy')
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        if capture.get(cv2.CAP_PROP_ORIENTATION_AUTO) != 0:
            raise ValueError('Video decoder did not expose its unrotated dimensions')
        stored_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        stored_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        _positive_integer(stored_width, 'stored_width')
        _positive_integer(stored_height, 'stored_height')
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        if capture.get(cv2.CAP_PROP_ORIENTATION_AUTO) != 1:
            raise ValueError('Video decoder did not enable metadata rotation')
        orientation = _finite_number(capture.get(cv2.CAP_PROP_ORIENTATION_META), 'rotation')
        if orientation % 90 != 0:
            raise ValueError('Only orthogonal container rotations are supported')
        fps = _finite_number(capture.get(cv2.CAP_PROP_FPS), 'source_fps')
        if fps <= 0 or fps > 1000:
            raise ValueError('Invalid source frame rate')
        return capture, {'backend': backend, 'orientation_auto': True,
                         'rotation_metadata_degrees': orientation,
                         'stored_width': stored_width, 'stored_height': stored_height,
                         'reported_width': int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         'reported_height': int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         'source_fps_metadata': fps,
                         'frame_count_metadata': int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                         'coordinate_space': 'display_oriented_full_frame_xyxy_pixels',
                         'timestamp_source': 'opencv_CAP_PROP_POS_MSEC',
                         'nominal_timestamp_source': 'frame_index/source_fps_metadata'}
    except BaseException:
        capture.release()
        raise


def _selected_device(device):
    import torch
    if device not in {'cpu', 'mps'}:
        raise ValueError('Phase12 permits only explicit local cpu or mps')
    if device == 'mps':
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS is unavailable; no fallback was performed')
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') not in {'0', ''}:
            raise RuntimeError('Disable MPS CPU fallback before this experiment')
    return device


def _write_json_exclusive(path, payload):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        # Atomic publication without replacing any existing experiment result.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_detection(video_path, model_path, output_dir, *, sample_fps=5, device='mps',
                  imgsz=960, conf=0.25, iou_threshold=0.30, max_missed=5,
                  min_hits=2, expected_model_sha256=None):
    """Run one fixed local detector/tracker pass, returning small result metadata.

    Sampling uses monotonic decoded timestamps, includes frame zero, and retains
    the first decoded frame at/after each 1/sample_fps boundary. No seeking or
    frame interpolation occurs. All detection boxes (not only a representative)
    are preserved. No threshold is selected from this video's results.
    """
    rate = _finite_number(sample_fps, 'sample_fps')
    confidence = _finite_number(conf, 'conf')
    if not 0 < rate <= 120 or not 0 < confidence <= 1:
        raise ValueError('Invalid sampling rate or detector confidence')
    _positive_integer(imgsz, 'imgsz')
    if imgsz % 32 or not 32 <= imgsz <= 1920:
        raise ValueError('imgsz must be a multiple of 32 within [32, 1920]')
    tracker = IoUTracker(iou_threshold=iou_threshold, max_missed=max_missed, min_hits=min_hits)
    video = Path(video_path).expanduser().resolve(strict=True)
    weights = Path(model_path).expanduser().resolve(strict=True)
    if not video.is_file() or not weights.is_file() or weights.suffix != '.pt':
        raise ValueError('Video and .pt model must be existing local regular files')
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    result_path = destination / 'detections.json'
    if result_path.exists():
        raise FileExistsError('Refusing to replace existing detections.json')
    video_sha, model_sha = sha256_file(video), sha256_file(weights)
    code_sha = sha256_file(__file__)
    if expected_model_sha256 is not None and model_sha != expected_model_sha256:
        raise ValueError('Detector model SHA-256 does not match the fixed protocol')
    selected = _selected_device(device)
    import cv2
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    started = time.perf_counter()
    detector = YOLO(str(weights), task='detect')
    if detector.names.get(SUITCASE_CLASS_ID) != 'suitcase':
        raise ValueError('Detector does not use the approved COCO suitcase class 28')
    detector.model.eval()
    for parameter in detector.model.parameters():
        parameter.requires_grad_(False)
    detector.to(selected)
    model_load_ms = (time.perf_counter() - started) * 1000
    capture, metadata = open_oriented_video(video)
    frames = []
    frame_index, next_sample, last_timestamp = 0, 0.0, -1.0
    decode_total_ms, prediction_total_ms, tracking_total_ms = 0.0, 0.0, 0.0
    dimensions = None
    try:
        while True:
            decode_started = time.perf_counter()
            ok, frame = capture.read()
            decode_ms = (time.perf_counter() - decode_started) * 1000
            decode_total_ms += decode_ms
            if not ok:
                break
            if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
                    or frame.dtype != np.uint8 or frame.size == 0):
                raise ValueError('Video decoder returned an invalid BGR frame')
            height, width = map(int, frame.shape[:2])
            if max(width, height) > 8192 or width * height > 25_000_000:
                raise ValueError('Decoded frame exceeds approved dimension limits')
            if dimensions is None:
                dimensions = (width, height)
                expected_dimensions = (metadata['stored_width'], metadata['stored_height'])
                if metadata['rotation_metadata_degrees'] % 180:
                    expected_dimensions = expected_dimensions[::-1]
                if dimensions != expected_dimensions:
                    raise ValueError('Decoded frame dimensions disagree with the metadata rotation policy')
            if dimensions != (width, height):
                raise ValueError('Video dimensions changed during decoding')
            timestamp = _finite_number(capture.get(cv2.CAP_PROP_POS_MSEC), 'frame timestamp') / 1000
            if timestamp < 0 or timestamp <= last_timestamp:
                raise ValueError('Decoded timestamps are not strictly increasing; no nominal fallback used')
            last_timestamp = timestamp
            if timestamp + 1e-9 >= next_sample:
                if selected == 'mps':
                    torch.mps.synchronize()
                predict_started = time.perf_counter()
                with torch.inference_mode():
                    predictions = detector.predict(source=frame, classes=[SUITCASE_CLASS_ID],
                        conf=confidence, imgsz=imgsz, device=selected, quantize=32, iou=0.7,
                        max_det=100, agnostic_nms=False, augment=False, verbose=False,
                        save=False, save_crop=False, save_txt=False, stream=False)
                if selected == 'mps':
                    torch.mps.synchronize()
                prediction_ms = (time.perf_counter() - predict_started) * 1000
                actual_device = str(detector.predictor.device)
                backend_model = detector.predictor.model.backend.model
                model_parameters = list(backend_model.parameters())
                if (not model_parameters or actual_device.split(':')[0] != selected
                        or any(p.device.type != selected or p.dtype != torch.float32
                               or p.requires_grad for p in model_parameters)
                        or backend_model.training):
                    raise RuntimeError('Detector runtime device/FP32/frozen-eval contract changed')
                if len(predictions) != 1 or tuple(predictions[0].orig_shape) != (height, width):
                    raise ValueError('Detector source coordinate shape mismatch')
                boxes = predictions[0].boxes
                accepted, rejected = filter_suitcase_detections(
                    boxes.xyxy.detach().cpu().numpy(), boxes.conf.detach().cpu().numpy(),
                    boxes.cls.detach().cpu().numpy(), width=width, height=height, conf=confidence)
                track_started = time.perf_counter()
                tracked = tracker.update(accepted, frame_index=frame_index, timestamp_seconds=timestamp,
                                         width=width, height=height)
                tracking_ms = (time.perf_counter() - track_started) * 1000
                prediction_total_ms += prediction_ms
                tracking_total_ms += tracking_ms
                frames.append({'frame_index': frame_index, 'timestamp_seconds': timestamp,
                    'nominal_timestamp_seconds': frame_index / metadata['source_fps_metadata'],
                    'width': width, 'height': height, 'detections': tracked,
                    'rejected_detector_rows': rejected, 'decode_ms': decode_ms,
                    'detection_wall_ms': prediction_ms, 'tracking_ms': tracking_ms,
                    'detector_reported_speed_ms': {k: float(v) for k, v in predictions[0].speed.items()}})
                next_sample = (math.floor((timestamp + 1e-9) * rate) + 1) / rate
            frame_index += 1
    finally:
        capture.release()
    if not frames:
        raise ValueError('No video frames were decoded and sampled')
    if metadata['frame_count_metadata'] > 0 and frame_index != metadata['frame_count_metadata']:
        raise ValueError('Decoded frame coverage disagrees with container frame-count metadata')
    if video_sha != sha256_file(video) or model_sha != sha256_file(weights):
        raise ValueError('Video or detector weights changed during the experiment')
    if code_sha != sha256_file(__file__):
        raise ValueError('Detector/tracker code changed during the experiment')
    tracks = tracker.finish()
    wall_ms = (time.perf_counter() - started) * 1000
    config = {'sample_fps': rate, 'device': selected, 'imgsz': imgsz, 'conf': confidence,
              'class_ids': [SUITCASE_CLASS_ID], 'nms_iou': 0.7, 'max_det': 100,
              'quantize': 32, 'cpu_threads': 4, 'augment': False, 'tracker': 'class_aware_iou_hungarian',
              'tracker_iou_threshold': tracker.iou_threshold, 'max_missed_processed_frames': max_missed,
              'min_hits': min_hits, 'track_ids_are_ground_truth': False,
              'sampling': 'first_decoded_timestamp_at_or_after_grid_boundary_no_seek'}
    summary = {'decoded_frames': frame_index, 'processed_frames': len(frames),
               'detections': sum(len(f['detections']) for f in frames), 'tracks': len(tracks),
               'confirmed_tracks': sum(t['confirmed_once'] for t in tracks),
               'observed_last_timestamp_seconds': last_timestamp,
               'frame_count_matches_metadata': frame_index == metadata['frame_count_metadata'],
               'actual_detector_device': actual_device,
               'model_load_ms': model_load_ms, 'decode_total_ms': decode_total_ms,
               'detection_wall_total_ms': prediction_total_ms, 'tracking_total_ms': tracking_total_ms,
               'wall_total_ms_including_model_load': wall_ms,
               'detection_wall_median_ms': float(np.median([f['detection_wall_ms'] for f in frames])),
               'detection_wall_p95_ms': float(np.percentile([f['detection_wall_ms'] for f in frames], 95)),
               'includes_first_prediction_warmup': True}
    payload = {'schema_version': 1, 'complete': True, 'source_code_sha256': code_sha,
               'video': {'name': video.name,
               'sha256': video_sha, 'bytes': video.stat().st_size, **metadata,
               'decoded_width': dimensions[0], 'decoded_height': dimensions[1]},
               'model': {'name': weights.name, 'sha256': model_sha,
                         'expected_sha256_verified': expected_model_sha256 is not None,
                         'coco_class_source': COCO_CLASS_SOURCE},
               'runtime': {name: importlib.metadata.version(name)
                           for name in ('torch', 'ultralytics', 'opencv-python', 'numpy', 'scipy')},
               'config': config, 'summary': summary, 'frames': frames, 'tracks': tracks,
               'limitations': ['Geometry-only IDs can switch on crossing/occlusion.',
                              'Detector confidence is not carrier identity probability.',
                              'No ground-truth detection, tracking, or Re-ID accuracy is inferred.',
                              'Decoder timestamps and frame-count metadata require source-level verification.']}
    _write_json_exclusive(result_path, payload)
    return {'detections_path': str(result_path), 'detections_sha256': sha256_file(result_path),
            'video_sha256': video_sha, 'model_sha256': model_sha, 'summary': summary}
