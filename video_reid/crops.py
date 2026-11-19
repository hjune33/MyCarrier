"""Lossless, hash-bound crops from saved detector boxes; no model or GT labels.

Coordinates and timestamps are checked by sequentially decoding the same upright
source again. Tracker IDs remain algorithm output and never become identity
annotations. A failed run has no completed observations.json and is not resumed
or overwritten; use a new output directory after investigating the failure.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from . import detection, protocol
from .detection import open_oriented_video, sha256_file
from .protocol import crop_fingerprints


SCHEMA = 'carrier-phase12-crop-observations-v1'
MIN_CROP_EDGE = 32
TIMESTAMP_TOLERANCE_SECONDS = 1e-6


class CropError(ValueError):
    pass


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _read_detection(path):
    def reject_constant(value):
        raise CropError('Nonfinite JSON numbers are not supported')

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise CropError('Duplicate JSON keys are not supported')
            result[key] = value
        return result

    raw = path.read_bytes()
    try:
        payload = json.loads(raw, parse_constant=reject_constant, object_pairs_hook=unique_pairs)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise CropError('Detection input must be a valid JSON object') from exc
    if not isinstance(payload, dict):
        raise CropError('Detection input must be a JSON object')
    return payload, hashlib.sha256(raw).hexdigest()


def crop_bounds(xyxy, width, height):
    """Floor left/top, ceil right/bottom, then clip; never resize or pad."""
    if (not _integer(width, 1) or not _integer(height, 1)
            or not isinstance(xyxy, (list, tuple)) or len(xyxy) != 4
            or any(not _finite(value) for value in xyxy)
            or xyxy[0] >= xyxy[2] or xyxy[1] >= xyxy[3]):
        raise CropError('Invalid source box or frame dimensions')
    return [min(width, max(0, math.floor(xyxy[0]))),
            min(height, max(0, math.floor(xyxy[1]))),
            min(width, max(0, math.ceil(xyxy[2]))),
            min(height, max(0, math.ceil(xyxy[3])))]


def _validate_detection(payload, video, source_sha):
    if payload.get('schema_version') != 1 or payload.get('complete') is not True:
        raise CropError('Cropping requires a completed detection result')
    source, summary = payload.get('video'), payload.get('summary')
    if not isinstance(source, dict) or not isinstance(summary, dict):
        raise CropError('Detection source and coverage metadata are required')
    if source.get('sha256') != source_sha or source.get('bytes') != video.stat().st_size:
        raise CropError('Detection source video SHA-256 or byte-size mismatch')
    if (source.get('coordinate_space') != 'display_oriented_full_frame_xyxy_pixels'
            or source.get('orientation_auto') is not True
            or not _finite(source.get('rotation_metadata_degrees'))
            or source['rotation_metadata_degrees'] % 90
            or not _finite(source.get('source_fps_metadata')) or source['source_fps_metadata'] <= 0
            or any(not _integer(source.get(key), 1) for key in
                   ('stored_width', 'stored_height', 'decoded_width', 'decoded_height'))
            or not _integer(source.get('frame_count_metadata'))
            or not _integer(summary.get('decoded_frames'), 1)):
        raise CropError('Invalid source orientation, dimensions, rate or frame coverage')
    dimensions = (source['decoded_width'], source['decoded_height'])
    expected = (source['stored_width'], source['stored_height'])
    if source['rotation_metadata_degrees'] % 180:
        expected = expected[::-1]
    if (dimensions != expected or max(dimensions) > 8192
            or dimensions[0] * dimensions[1] > 25_000_000
            or (source['frame_count_metadata'] > 0
                and source['frame_count_metadata'] != summary['decoded_frames'])):
        raise CropError('Detection dimensions or decoded coverage disagree with source metadata')
    frames = payload.get('frames')
    if not isinstance(frames, list) or not frames:
        raise CropError('Detection result must retain its sampled frames')
    previous_frame, previous_time, count = -1, -1., 0
    for frame in frames:
        if (not isinstance(frame, dict) or not _integer(frame.get('frame_index'))
                or not previous_frame < frame['frame_index'] < summary['decoded_frames']
                or not _finite(frame.get('timestamp_seconds'))
                or frame['timestamp_seconds'] < 0 or frame['timestamp_seconds'] <= previous_time
                or not _integer(frame.get('width'), 1) or not _integer(frame.get('height'), 1)
                or (frame['width'], frame['height']) != dimensions
                or not isinstance(frame.get('detections'), list)):
            raise CropError('Invalid sampled frame order, timestamp, dimensions or detections')
        track_ids = set()
        for box in frame['detections']:
            if (not isinstance(box, dict) or box.get('class_id') != detection.SUITCASE_CLASS_ID
                    or type(box.get('class_id')) is not int
                    or not _integer(box.get('track_id'), 1) or box['track_id'] in track_ids
                    or not _finite(box.get('confidence')) or not 0 <= box['confidence'] <= 1):
                raise CropError('Invalid suitcase detection class, confidence or track reference')
            crop_bounds(box.get('xyxy'), *dimensions)
            track_ids.add(box['track_id'])
            count += 1
        previous_frame, previous_time = frame['frame_index'], frame['timestamp_seconds']
    if (type(summary.get('processed_frames')) is not int or summary['processed_frames'] != len(frames)
            or type(summary.get('detections')) is not int or summary['detections'] != count):
        raise CropError('Detection summary disagrees with the exact frame/box coverage')
    return frames, dimensions


def _json_write(path, payload):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def _write_crop(frame, bounds, path):
    x1, y1, x2, y2 = bounds
    # OpenCV upright BGR -> RGB is the only colour/geometry operation here.
    rgb = np.ascontiguousarray(frame[y1:y2, x1:x2, ::-1])
    image = Image.fromarray(rgb)
    try:
        expected = crop_fingerprints(image)
        with path.open('xb') as stream:
            image.save(stream, format='PNG', optimize=False, compress_level=6)
            stream.flush()
            os.fsync(stream.fileno())
        with Image.open(path) as restored:
            restored.load()
            if (restored.format != 'PNG' or restored.mode != 'RGB' or restored.size != image.size
                    or restored.tobytes() != image.tobytes()
                    or crop_fingerprints(restored) != expected):
                raise CropError('Lossless PNG crop readback failed')
        return {'crop_raw_sha256': sha256_file(path), **expected}
    finally:
        image.close()


def create_crops(video_path, detections_path, output_dir, *, expected_video_sha256=None,
                 expected_detections_sha256=None):
    """Create every eligible crop, preserving exact detection indexes and IDs.

    Optional trusted pins are checked before decoding. Crops under 32 pixels on
    either edge (after clipping) are explicitly excluded. Both inputs and saved
    PNGs are checked again before publishing the completed observation manifest.
    No embeddings, predictions, visual identity labels or GT are created.
    """
    video = Path(video_path).expanduser().resolve(strict=True)
    detection_path = Path(detections_path).expanduser().resolve(strict=True)
    if not video.is_file() or not detection_path.is_file():
        raise CropError('Video and detection JSON must be existing local regular files')
    output = Path(output_dir).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError('Refusing to overwrite an existing crop output directory')
    output = output.resolve()
    source_sha = sha256_file(video)
    payload, detection_sha = _read_detection(detection_path)
    if ((expected_video_sha256 is not None and expected_video_sha256 != source_sha)
            or (expected_detections_sha256 is not None and expected_detections_sha256 != detection_sha)):
        raise CropError('Video or detection input does not match its trusted SHA-256')
    frames, dimensions = _validate_detection(payload, video, source_sha)
    code_paths = {'crops': Path(__file__), 'decoding': Path(detection.__file__),
                  'fingerprinting': Path(protocol.__file__)}
    code_hashes = {name: sha256_file(path) for name, path in code_paths.items()}
    output.mkdir(parents=True, exist_ok=False)
    crop_dir = output / 'crops'
    crop_dir.mkdir()
    marker = output / '.crop-in-progress.json'
    _json_write(marker, {'complete': False, 'video_sha256': source_sha,
                         'detections_sha256': detection_sha})
    capture = None
    observations, exclusions = [], []
    by_index = {frame['frame_index']: frame for frame in frames}
    verified_frames = set()
    frame_index, last_timestamp = 0, -1.
    started = time.perf_counter()
    try:
        import cv2
        capture, metadata = open_oriented_video(video)
        for key in ('backend', 'orientation_auto', 'rotation_metadata_degrees', 'stored_width',
                    'stored_height', 'frame_count_metadata', 'coordinate_space', 'timestamp_source'):
            if metadata.get(key) != payload['video'].get(key):
                raise CropError('Crop decoder metadata differs from original detection coordinates')
        if not math.isclose(metadata['source_fps_metadata'], payload['video']['source_fps_metadata'],
                            rel_tol=1e-12, abs_tol=1e-12):
            raise CropError('Crop decoder frame-rate metadata differs from detection')
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                    or frame.shape != (dimensions[1], dimensions[0], 3)):
                raise CropError('Decoded crop frame shape differs from detection coordinates')
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not _finite(timestamp) or timestamp < 0 or timestamp <= last_timestamp:
                raise CropError('Crop decoder timestamps are not strictly increasing')
            last_timestamp = timestamp
            record = by_index.get(frame_index)
            if record is not None:
                if not math.isclose(timestamp, record['timestamp_seconds'], rel_tol=0,
                                    abs_tol=TIMESTAMP_TOLERANCE_SECONDS):
                    raise CropError('Decoded crop timestamp differs from saved detection frame')
                verified_frames.add(frame_index)
                for index, box in enumerate(record['detections']):
                    bounds = crop_bounds(box['xyxy'], *dimensions)
                    row = {'observation_id': f'{video.stem}:{frame_index}:{index}',
                           'video_sha256': source_sha, 'frame_index': frame_index,
                           'timestamp_seconds': record['timestamp_seconds'],
                           'frame_width': dimensions[0], 'frame_height': dimensions[1],
                           'bbox_xyxy': bounds, 'source_bbox_xyxy': list(box['xyxy']),
                           'detection_index': index, 'tracker_id': box['track_id'],
                           'detector_confidence': box['confidence']}
                    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
                    if min(width, height) < MIN_CROP_EDGE:
                        exclusions.append({**row, 'crop_width': width, 'crop_height': height,
                            'reason': 'empty_after_clipping' if min(width, height) <= 0
                                      else 'minimum_crop_edge_below_32'})
                        continue
                    crop = crop_dir / f'frame-{frame_index:08d}-detection-{index:03d}.png'
                    observations.append({**row, 'crop_path': str(crop),
                                         **_write_crop(frame, bounds, crop)})
            frame_index += 1
    finally:
        if capture is not None:
            capture.release()
    if (verified_frames != set(by_index) or frame_index != payload['summary']['decoded_frames']
            or (metadata['frame_count_metadata'] > 0 and frame_index != metadata['frame_count_metadata'])):
        raise CropError('Reconstructed source frame coverage differs from detection')
    if sha256_file(video) != source_sha or sha256_file(detection_path) != detection_sha:
        raise CropError('Video or detection JSON changed during crop extraction')
    if any(sha256_file(code_paths[key]) != value for key, value in code_hashes.items()):
        raise CropError('Crop, decoder or fingerprint code changed during extraction')
    for row in observations:
        if sha256_file(row['crop_path']) != row['crop_raw_sha256']:
            raise CropError('A saved PNG crop changed before publication')
    widths = [row['bbox_xyxy'][2] - row['bbox_xyxy'][0] for row in observations]
    heights = [row['bbox_xyxy'][3] - row['bbox_xyxy'][1] for row in observations]
    summary = {'decoded_frames': frame_index, 'verified_detection_frames': len(verified_frames),
               'input_detections': payload['summary']['detections'],
               'written_crops': len(observations), 'excluded_detections': len(exclusions),
               'exclusions_by_reason': dict(sorted(Counter(row['reason'] for row in exclusions).items())),
               'minimum_saved_width': min(widths, default=None),
               'minimum_saved_height': min(heights, default=None),
               'unique_raw_sha256': len({row['crop_raw_sha256'] for row in observations}),
               'unique_pixel_sha256': len({row['crop_pixel_sha256'] for row in observations}),
               'source_inputs_unchanged': True, 'png_readback_verified': True,
               'model_inference_calls': 0, 'track_ids_are_ground_truth': False,
               'wall_seconds': time.perf_counter() - started}
    result = {'schema': SCHEMA, 'schema_version': 1, 'complete': True,
              'video_sha256': source_sha, 'video_name': video.name,
              'detections_sha256': detection_sha, 'source_code_sha256': code_hashes,
              'video': payload['video'], 'summary': summary,
              'protocol': {'minimum_crop_edge': MIN_CROP_EDGE,
                  'bbox_rounding': 'floor_left_top_ceil_right_bottom_then_clip',
                  'coordinate_space': 'display_oriented_full_frame_xyxy_pixels',
                  'timestamp_tolerance_seconds': TIMESTAMP_TOLERANCE_SECONDS,
                  'colour_conversion': 'BGR_to_RGB_only', 'resize': False, 'padding': False,
                  'png_lossless_readback': True, 'track_ids_are_ground_truth': False},
              'observations': observations, 'exclusions': exclusions,
              'limitations': ['No visual identity or ground truth is assigned by this module.',
                  'Tracker IDs can switch between different observed objects.',
                  'Perceptual hashes are duplicate heuristics, not physical identity evidence.']}
    summary_path = output / 'crop-summary.json'
    result_path = output / 'observations.json'
    _json_write(summary_path, summary)
    _json_write(result_path, result)
    marker.unlink()
    return {'observations_path': str(result_path), 'observations_sha256': sha256_file(result_path),
            'summary_path': str(summary_path), 'video_sha256': source_sha,
            'detections_sha256': detection_sha, 'summary': summary}
