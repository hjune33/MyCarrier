"""Execute a sealed same-video pilot plan with the existing frozen MPS model.

Selection uses time, geometry tracker IDs and duplicate fingerprints. Reviewed
visual keys are used for enrollment and evaluation, never for Query windows.
No training, threshold optimization, original evaluation data, or API is used.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image

from .crops import SCHEMA as CROP_SCHEMA, crop_bounds
from .detection import sha256_file
from . import crops as crop_module, protocol
from .protocol import (CHECKPOINT_SHA256, THRESHOLDS, TemporalProtocol, aggregate_vectors,
                       compute_decision, crop_fingerprints, duplicate_details, summarize_paired)


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MODEL_STATE_SHA256 = 'e36719f95d8ea80207e377f568510fe2ddf44a66bcbd824aa8c55897976430d0'
SCHEMA = 'phase12-reid-execution-plan-v1'


class ReidentificationError(ValueError):
    pass


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _text(value):
    return isinstance(value, str) and value == value.strip() and bool(value)


def _read_json(path):
    def no_constant(value):
        raise ReidentificationError('Nonfinite JSON is prohibited')
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ReidentificationError('Duplicate JSON keys are prohibited')
            result[key] = value
        return result
    value = json.loads(Path(path).read_bytes(), parse_constant=no_constant, object_pairs_hook=unique_pairs)
    if not isinstance(value, dict):
        raise ReidentificationError('Expected a JSON object')
    return value


def _json_write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def _local_path(value, relative_to):
    if not _text(value):
        raise ReidentificationError('Expected an explicit local input path')
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = relative_to / path
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ReidentificationError('Input must be an existing local regular file')
    return path


def _validated_crop(row):
    """Return an owned RGB PNG after exact byte and decoded fingerprint checks."""
    path = Path(row['crop_path'])
    if sha256_file(path) != row['crop_raw_sha256']:
        raise ReidentificationError('Crop raw SHA-256 mismatch: ' + row['observation_id'])
    with Image.open(path) as image:
        if (image.format != 'PNG' or image.mode != 'RGB' or getattr(image, 'n_frames', 1) != 1
                or min(image.size) < 32 or max(image.size) > 8192
                or image.width * image.height > 25_000_000):
            raise ReidentificationError('Expected an unmodified bounded single-frame RGB PNG crop')
        image.load()
        box = row['bbox_xyxy']
        if image.size != (box[2] - box[0], box[3] - box[1]):
            raise ReidentificationError('Crop dimensions disagree with detector-derived bounds')
        fingerprints = crop_fingerprints(image)
        if any(fingerprints.get(key) != row.get(key) for key in fingerprints):
            raise ReidentificationError('Crop decoded fingerprints mismatch: ' + row['observation_id'])
        return image.copy()


def _validate_truth(truth, rows):
    if not isinstance(truth, dict):
        raise ReidentificationError('reviewed_truth must be an explicit observation mapping')
    for identity, evidence in truth.items():
        if identity not in rows or not isinstance(evidence, dict):
            raise ReidentificationError('Reviewed truth references an unknown crop')
        key = evidence.get('physical_annotation_key')
        row = rows[identity]
        if (not _text(key) or key == str(row['tracker_id'])
                or re.fullmatch(r'(?:track|tracker)[-_ ]?\d+', key, re.I)
                or not _text(evidence.get('visual_features'))
                or not _text(evidence.get('continuity_evidence'))
                or not isinstance(evidence.get('review_evidence_frames'), list)
                or not evidence['review_evidence_frames']
                or len(evidence['review_evidence_frames']) != len(set(evidence['review_evidence_frames']))
                or any(not _integer(frame) or frame >= row['_decoded_frames']
                       for frame in evidence['review_evidence_frames'])):
            raise ReidentificationError('Truth needs a separate visual key and explicit inspected-frame evidence')


def load_execution_plan(plan_path):
    """Verify all source/crop bytes and choose the full cohort before loading a model."""
    path = Path(plan_path).expanduser().resolve(strict=True)
    plan = _read_json(path)
    if plan.get('schema') != SCHEMA:
        raise ReidentificationError('Unsupported Re-ID execution plan schema')
    temporal = TemporalProtocol(registration_gap_seconds=plan.get('registration_gap_seconds', .5),
        query_gap_seconds=plan.get('query_gap_seconds', 1.), near_hash_distance=plan.get('near_hash_distance', 4))
    if (type(plan.get('multi_frames')) is not int or plan['multi_frames'] != 2
            or not _finite(plan.get('multi_min_gap_seconds')) or plan['multi_min_gap_seconds'] < .5
            or not _finite(plan.get('multi_max_span_seconds'))
            or plan['multi_max_span_seconds'] < plan['multi_min_gap_seconds']
            or plan['multi_max_span_seconds'] > 2.):
        raise ReidentificationError('Query mean requires exactly two frames, >=.5s gap, <=2s span')
    if (not _finite(plan.get('evaluation_min_endpoint_gap_seconds'))
            or plan['evaluation_min_endpoint_gap_seconds'] < 1.
            or plan.get('evaluation_disjoint_windows') is not True
            or plan.get('evaluation_no_near_reuse') is not True):
        raise ReidentificationError('Paired evaluation requires >=1s endpoints, disjoint windows and no near reuse')
    entries = plan.get('videos')
    if not isinstance(entries, list) or not entries:
        raise ReidentificationError('Plan must enumerate local videos')
    inputs, rows, videos = {str(path): sha256_file(path)}, {}, []
    names, video_hashes = set(), set()
    for entry in entries:
        if (not isinstance(entry, dict) or not isinstance(entry.get('name'), str)
                or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,80}', entry['name'])):
            raise ReidentificationError('Invalid unique video name')
        name = entry['name']
        video = _local_path(entry.get('video_path'), path.parent)
        detection_file = _local_path(entry.get('detections_path'), path.parent)
        observation_file = _local_path(entry.get('observations_path'), path.parent)
        source_sha = sha256_file(video)
        if name != video.stem or name in names or source_sha in video_hashes:
            raise ReidentificationError('Video names/stems and raw sources must be unique')
        names.add(name); video_hashes.add(source_sha)
        for source in (video, detection_file, observation_file):
            inputs[str(source)] = sha256_file(source)
        detections, crops = _read_json(detection_file), _read_json(observation_file)
        if (detections.get('complete') is not True or detections.get('schema_version') != 1
                or detections.get('video', {}).get('sha256') != source_sha
                or crops.get('schema') != CROP_SCHEMA or crops.get('complete') is not True
                or crops.get('video_sha256') != source_sha
                or crops.get('detections_sha256') != inputs[str(detection_file)]
                or not isinstance(crops.get('observations'), list)):
            raise ReidentificationError('Completed detector/crop provenance does not match this source')
        frames = detections.get('frames')
        decoded_frames = detections.get('summary', {}).get('decoded_frames')
        if not isinstance(frames, list) or not _integer(decoded_frames, 1):
            raise ReidentificationError('Missing exact detection frame coverage')
        references = {}
        last_frame, last_time = -1, -1.
        for frame in frames:
            if (not _integer(frame.get('frame_index')) or not last_frame < frame['frame_index'] < decoded_frames
                    or not _finite(frame.get('timestamp_seconds')) or frame['timestamp_seconds'] <= last_time
                    or not _integer(frame.get('width'), 1) or not _integer(frame.get('height'), 1)
                    or not isinstance(frame.get('detections'), list)):
                raise ReidentificationError('Invalid detection frame order/timing/dimensions')
            for index, detection in enumerate(frame['detections']):
                references[frame['frame_index'], index] = (frame, detection)
            last_frame, last_time = frame['frame_index'], frame['timestamp_seconds']
        cutoff = entry.get('registration_end_seconds')
        if not _finite(cutoff) or not 0 <= cutoff <= last_time:
            raise ReidentificationError('Registration cutoff must be fixed within the observed video')
        local_ids, coordinates = [], set()
        for original in crops['observations']:
            if not isinstance(original, dict):
                raise ReidentificationError('Crop observation must be an object')
            row = deepcopy(original)
            coordinate = (row.get('frame_index'), row.get('detection_index'))
            if (not all(_integer(value) for value in coordinate) or coordinate not in references
                    or coordinate in coordinates or row.get('observation_id') != f'{name}:{coordinate[0]}:{coordinate[1]}'
                    or row['observation_id'] in rows):
                raise ReidentificationError('Crop observation does not uniquely join its detector box')
            frame, detection = references[coordinate]
            dimensions = (frame['width'], frame['height'])
            if (row.get('video_sha256') != source_sha or row.get('timestamp_seconds') != frame['timestamp_seconds']
                    or (row.get('frame_width'), row.get('frame_height')) != dimensions
                    or type(row.get('tracker_id')) is not int or row['tracker_id'] != detection.get('track_id')
                    or row.get('source_bbox_xyxy') != detection.get('xyxy')
                    or row.get('bbox_xyxy') != crop_bounds(detection.get('xyxy'), *dimensions)):
                raise ReidentificationError('Crop source coordinates/time/tracker metadata changed')
            crop = _local_path(row.get('crop_path'), observation_file.parent)
            if not crop.is_relative_to((observation_file.parent / 'crops').resolve()):
                raise ReidentificationError('Crop must remain inside its dedicated new-video crop directory')
            row['crop_path'] = str(crop)
            inputs[str(crop)] = sha256_file(crop)
            image = _validated_crop(row)
            image.close()
            row.update(_video_name=name, _decoded_frames=decoded_frames,
                       _registration_end_seconds=float(cutoff))
            rows[row['observation_id']] = row
            local_ids.append(row['observation_id']); coordinates.add(coordinate)
        excluded_coordinates = set()
        if not isinstance(crops.get('exclusions', []), list):
            raise ReidentificationError('Crop exclusions must retain complete detector coverage')
        for exclusion in crops.get('exclusions', []):
            coordinate = (exclusion.get('frame_index'), exclusion.get('detection_index'))
            if coordinate not in references or coordinate in coordinates or coordinate in excluded_coordinates:
                raise ReidentificationError('Invalid duplicate or unmatched crop exclusion')
            frame, detection = references[coordinate]
            bounds = crop_bounds(detection['xyxy'], frame['width'], frame['height'])
            if (exclusion.get('bbox_xyxy') != bounds or min(bounds[2] - bounds[0], bounds[3] - bounds[1]) >= 32
                    or exclusion.get('reason') not in {'minimum_crop_edge_below_32', 'empty_after_clipping'}):
                raise ReidentificationError('Only documented unusable small crops can be excluded')
            excluded_coordinates.add(coordinate)
        if coordinates | excluded_coordinates != set(references):
            raise ReidentificationError('Crop observations/exclusions do not cover every detector box')
        videos.append({'name': name, 'video_path': str(video), 'video_sha256': source_sha,
                       'detections_path': str(detection_file), 'observations_path': str(observation_file),
                       'registration_end_seconds': float(cutoff), 'observation_ids': local_ids,
                       'crop_exclusions': deepcopy(crops.get('exclusions', []))})
    truth = plan.get('reviewed_truth')
    _validate_truth(truth, rows)
    enrollment, registration_ids, gallery_keys = {}, set(), []
    gallery = plan.get('gallery')
    if not isinstance(gallery, list) or not gallery:
        raise ReidentificationError('Gallery needs at least one reviewed pair')
    for identity in gallery:
        if not isinstance(identity, dict):
            raise ReidentificationError('Gallery entries must be objects')
        key, identifiers = identity.get('key'), identity.get('observation_ids')
        if (not _text(key) or key in enrollment or not isinstance(identifiers, list)
                or len(identifiers) != 2 or len(set(identifiers)) != 2
                or any(item not in rows or item in registration_ids for item in identifiers)):
            raise ReidentificationError('Gallery must contain unique keys and exactly two distinct registered crops')
        first, second = sorted((rows[item] for item in identifiers), key=lambda r: (r['timestamp_seconds'], r['observation_id']))
        if (first['_video_name'] != second['_video_name']
                or second['timestamp_seconds'] - first['timestamp_seconds'] < temporal.registration_gap_seconds
                or any(row['timestamp_seconds'] > row['_registration_end_seconds'] for row in (first, second))
                or any(truth.get(row['observation_id'], {}).get('physical_annotation_key') != key for row in (first, second))
                or duplicate_details(first, second, temporal)['is_near']):
            raise ReidentificationError('Gallery pair violates reviewed key, registration time or duplicate rules')
        enrollment[key] = [first['observation_id'], second['observation_id']]
        registration_ids.update(identifiers); gallery_keys.append(key)
    video_order = {video['name']: index for index, video in enumerate(videos)}
    ordered = sorted(rows.values(), key=lambda r: (video_order[r['_video_name']], r['timestamp_seconds'], r['observation_id']))
    selected, excluded, histories, windows, phases = [], [], {}, {}, {}
    for row in ordered:
        identity, timestamp = row['observation_id'], row['timestamp_seconds']
        cutoff = row['_registration_end_seconds']
        phase = 'registration' if timestamp <= cutoff else 'gap' if timestamp < cutoff + temporal.query_gap_seconds else 'query'
        phases[identity] = phase
        if phase != 'query':
            continue
        duplicate = None
        for enrolled in sorted(registration_ids):
            details = duplicate_details(row, rows[enrolled], temporal)
            if details['is_near']:
                duplicate = {'registration_observation_id': enrolled, **details}
                break
        if duplicate is not None:
            excluded.append({'observation_id': identity, 'reason': 'near_duplicate_registration', 'duplicate_check': duplicate})
            continue
        selected.append(identity)
        history = histories.setdefault((row['_video_name'], row['tracker_id']), [])
        for previous in reversed(history):
            gap = timestamp - previous['timestamp_seconds']
            if gap > plan['multi_max_span_seconds']:
                break
            if gap >= plan['multi_min_gap_seconds'] and not duplicate_details(previous, row, temporal)['is_near']:
                windows[identity] = [previous['observation_id'], identity]
                break
        history.append(row)
    metric_ids, metric_exclusions, used_ids, last_endpoint = [], [], set(), {}
    for identity in selected:
        row = rows[identity]
        window = windows.get(identity)
        key = (row['_video_name'], row['tracker_id'])
        exclusion = None
        if identity not in truth:
            exclusion = {'reason': 'endpoint_not_visually_reviewed'}
        elif window is None:
            exclusion = {'reason': 'no_eligible_geometry_tracker_window'}
        elif (key in last_endpoint and row['timestamp_seconds'] - last_endpoint[key]
              < plan['evaluation_min_endpoint_gap_seconds']):
            exclusion = {'reason': 'evaluation_endpoint_time_gap',
                         'previous_endpoint_timestamp_seconds': last_endpoint[key]}
        elif used_ids.intersection(window):
            exclusion = {'reason': 'evaluation_window_observation_reuse',
                         'reused_observation_ids': sorted(used_ids.intersection(window))}
        else:
            for current in window:
                for previous in sorted(used_ids):
                    detail = duplicate_details(rows[current], rows[previous], temporal)
                    if detail['is_near']:
                        exclusion = {'reason': 'evaluation_window_near_reuse',
                                     'window_observation_id': current,
                                     'previous_used_observation_id': previous, 'duplicate_check': detail}
                        break
                if exclusion is not None:
                    break
        if exclusion is not None:
            metric_exclusions.append({'observation_id': identity, **exclusion})
        else:
            metric_ids.append(identity)
            used_ids.update(window)
            last_endpoint[key] = row['timestamp_seconds']
    selection = {'schema': 'phase12-sealed-reid-selection-v1', 'plan_sha256': inputs[str(path)],
        'gallery': enrollment, 'query_observation_ids': selected, 'excluded_queries': excluded,
        'windows': windows, 'phases': phases, 'window_selection_uses_visual_truth': False,
        'window_selection_uses_scores': False, 'source_images_verified': len(rows),
        'reviewed_observations': len(truth), 'temporal_protocol': temporal.metadata,
        'metric_cohort_endpoint_ids': metric_ids, 'metric_cohort_exclusions': metric_exclusions,
        'evaluation_min_endpoint_gap_seconds': plan['evaluation_min_endpoint_gap_seconds'],
        'evaluation_disjoint_windows': True, 'evaluation_no_near_reuse': True,
        'cohort_order': 'plan_video_order_then_source_timestamp_then_observation_id; no absolute cross-video chronology',
        'multi_frames': 2, 'multi_min_gap_seconds': plan['multi_min_gap_seconds'],
        'multi_max_span_seconds': plan['multi_max_span_seconds'],
        'source_inputs_sha256': inputs, 'tracker_id_is_ground_truth': False}
    return {'plan': plan, 'rows': rows, 'videos': videos, 'truth': truth,
            'selection': selection, 'inputs': inputs, 'gallery_keys': gallery_keys}


def _create_embedder(repository_root):
    sys.path.insert(0, str(Path(repository_root) / 'services'))
    from carrier_service.model import FixedLast2Embedder
    return FixedLast2Embedder(repository_root=repository_root)


def _verify_model(embedder):
    metadata = deepcopy(embedder.metadata)
    if (metadata.get('model_state_sha256') != EXPECTED_MODEL_STATE_SHA256
            or metadata.get('checkpoint_sha256') != CHECKPOINT_SHA256
            or metadata.get('device') != 'mps' or metadata.get('dtype') != 'float32'
            or metadata.get('dimension') != 128 or metadata.get('cpu_fallback') is not False
            or metadata.get('seed') != 42 or metadata.get('epoch') != 3):
        raise ReidentificationError('Expected the exact frozen Last2 seed42 epoch3 MPS model')
    result = embedder.verify_unchanged()
    if result.get('model_state_unchanged') is not True or result.get('checkpoint_sha256') != CHECKPOINT_SHA256:
        raise ReidentificationError('Model tensor/artifact integrity verification failed')
    return metadata, result


def run_reidentification(plan_path, output_dir, repository_root=ROOT):
    """Run the predeclared cohort once; use a new output directory on failure.

    Each Gallery or eligible Query crop is embedded once. Multi-frame means reuse
    those vectors. The rendered default is fpir5; both fixed operating points are
    preserved in every Query row and the paired metrics. Unreviewed endpoints are
    scored but omitted from truth-dependent metrics. Mixed truth windows remain.
    """
    started = time.perf_counter()
    repository = Path(repository_root).resolve()
    sources = {'reidentify': Path(__file__), 'protocol': Path(protocol.__file__),
               'crop_validation': Path(crop_module.__file__),
               'embedder': repository / 'services/carrier_service/model.py',
               'image_validation': repository / 'services/carrier_service/images.py'}
    code_hashes = {key: sha256_file(path) for key, path in sources.items()}
    verified = load_execution_plan(plan_path)
    preflight_seconds = time.perf_counter() - started
    output = Path(output_dir).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError('Re-ID outputs are exclusive; choose a new directory')
    output.mkdir(parents=True, exist_ok=False)
    output = output.resolve()
    selection = verified['selection']; rows = verified['rows']; truth = verified['truth']
    selection['execution_code_sha256'] = code_hashes
    _json_write(output / 'selection.json', selection)
    marker = output / '.reid-in-progress.json'
    _json_write(marker, {'complete': False, 'plan_sha256': selection['plan_sha256'],
                         'selection_sha256': sha256_file(output / 'selection.json')})
    vectors, inference = {}, []
    resource_peaks = {}
    try:
        load_started = time.perf_counter()
        embedder = _create_embedder(repository)
        model, before = _verify_model(embedder)
        model_load_seconds = time.perf_counter() - load_started
        needed = list(dict.fromkeys([identity for pair in selection['gallery'].values() for identity in pair]
                                   + selection['query_observation_ids']))
        for identity in needed:
            image = _validated_crop(rows[identity])
            try:
                result = embedder.embed(image)
            finally:
                image.close()
            vector = np.asarray(result.vector)
            if (vector.shape != (128,) or vector.dtype != np.float32 or not np.isfinite(vector).all()
                    or not np.isclose(np.linalg.norm(vector.astype(np.float64)), 1., rtol=0, atol=2e-5)):
                raise ReidentificationError('Embedding is not a finite float32 unit128 vector')
            vectors[identity] = vector.copy()
            timings = {key: float(value) for key, value in result.timings_ms.items()}
            resources = {key: int(value) for key, value in result.resources.items()}
            if any(not math.isfinite(value) or value < 0 for value in timings.values()):
                raise ReidentificationError('Invalid model timing measurements')
            for key, value in resources.items():
                resource_peaks[key] = max(resource_peaks.get(key, value), value)
            inference.append({'observation_id': identity, 'timings_ms': timings, 'resources': resources})
        gallery = {key: aggregate_vectors([vectors[identity] for identity in pair])
                   for key, pair in selection['gallery'].items()}
        policy = {**selection['temporal_protocol'], 'thresholds': dict(THRESHOLDS),
            'multi_frames': 2, 'multi_min_gap_seconds': selection['multi_min_gap_seconds'],
            'multi_max_span_seconds': selection['multi_max_span_seconds'],
            'default_render_operating_point': 'fpir5', 'multi_selection_uses_truth': False,
            'registration_prototype': 'L2_normalized_mean_of_two_unit128_embeddings',
            'query_prototype': 'single_endpoint_vs_L2_normalized_mean_of_same_tracker_two_frame_window',
            'cosine_is_probability': False, 'gallery_fpir_guaranteed': False}
        paired = {point: {'single': [], 'mean': []} for point in THRESHOLDS}
        failures, observations = [], {}
        selected = set(selection['query_observation_ids'])
        metric_cohort = set(selection['metric_cohort_endpoint_ids'])
        exclusions = {item['observation_id']: item for item in selection['excluded_queries']}
        for video in verified['videos']:
            video_rows = []
            for identity in video['observation_ids']:
                row, evidence = rows[identity], truth.get(identity)
                result = {'observation_id': identity, 'frame_index': row['frame_index'],
                    'detection_index': row['detection_index'], 'track_id': row['tracker_id'],
                    'phase': selection['phases'][identity], 'single': None, 'multi': None,
                    'timestamp_seconds': row['timestamp_seconds'], 'evaluated_in_paired_metrics': False}
                if evidence is not None:
                    result['visual_truth'] = evidence['physical_annotation_key']
                if identity in exclusions:
                    result['exclusion'] = exclusions[identity]
                if identity in selected:
                    decisions = {point: {'single': compute_decision(vectors[identity], gallery, operating_point=point),
                                         'multi': None} for point in THRESHOLDS}
                    window = selection['windows'].get(identity)
                    if window is not None:
                        mean = aggregate_vectors([vectors[item] for item in window])
                        window_truth = [truth.get(item, {}).get('physical_annotation_key') for item in window]
                        mixed = len(set(key for key in window_truth if key is not None)) > 1
                        result.update(window_observation_ids=window, window_truth_keys=window_truth,
                                      mixed_reviewed_truth_window=mixed)
                        if mixed:
                            failures.append({'reason': 'mixed_reviewed_truth_in_tracker_window',
                                             'endpoint_observation_id': identity, 'window_observation_ids': window,
                                             'window_truth_keys': window_truth, 'excluded_from_paired_metrics': False})
                        for point in THRESHOLDS:
                            decisions[point]['multi'] = compute_decision(mean, gallery, operating_point=point)
                            if identity in metric_cohort:
                                binding = {'attempt_id': identity + ':mean2',
                                    'physical_annotation_key': evidence['physical_annotation_key'],
                                    'endpoint_observation_id': identity, 'window_observation_ids': window,
                                    'tracker_id': row['tracker_id'], 'window_truth_keys': window_truth,
                                    'mixed_reviewed_truth_window': mixed}
                                paired[point]['single'].append({**binding, **decisions[point]['single'],
                                                               'used_observation_ids': [identity]})
                                paired[point]['mean'].append({**binding, **decisions[point]['multi'],
                                                             'used_observation_ids': window})
                        result['evaluated_in_paired_metrics'] = identity in metric_cohort
                    else:
                        failures.append({'reason': 'no_eligible_geometry_tracker_window',
                                         'endpoint_observation_id': identity, 'tracker_id': row['tracker_id']})
                    if evidence is None:
                        failures.append({'reason': 'endpoint_not_visually_reviewed', 'endpoint_observation_id': identity})
                    result.update(single=decisions['fpir5']['single'], multi=decisions['fpir5']['multi'],
                                  decisions_by_operating_point=decisions)
                video_rows.append(result)
            observations[video['name']] = video_rows
        for point, values in paired.items():
            values['summary'] = summarize_paired(values['single'], values['mean'],
                                                 verified['gallery_keys'], track_failures=failures)
        after_model, after = _verify_model(embedder)
        if after_model != model:
            raise ReidentificationError('Model metadata changed during video Re-ID')
        for path, digest in verified['inputs'].items():
            if sha256_file(path) != digest:
                raise ReidentificationError('A plan, source video, detector, crop or crop manifest changed')
        if any(sha256_file(path) != code_hashes[key] for key, path in sources.items()):
            raise ReidentificationError('Re-ID execution or policy code changed during inference')
        vector_ids = list(vectors)
        with (output / 'embeddings.npz').open('xb') as stream:
            np.savez_compressed(stream, observation_ids=np.asarray(vector_ids, dtype=str),
                embeddings=np.stack([vectors[identity] for identity in vector_ids]),
                gallery_keys=np.asarray(list(gallery), dtype=str), gallery_vectors=np.stack(list(gallery.values())))
        video_results = {}
        for video in verified['videos']:
            destination = output / 'per-video' / video['name']
            destination.mkdir(parents=True, exist_ok=False)
            _json_write(destination / 'reid.json', {'schema': 'phase12-video-reid-results-v1',
                'complete': True, 'video_sha256': video['video_sha256'], 'model': model,
                'protocol': policy, 'observations': observations[video['name']],
                'crop_exclusions': video['crop_exclusions'], 'tracker_id_is_ground_truth': False})
            video_results[video['name']] = str(destination / 'reid.json')
        _json_write(output / 'paired-results.json', {'schema': 'phase12-paired-reid-execution-v1',
            'complete': True, 'operating_points': paired, 'gallery_keys': verified['gallery_keys']})
        _json_write(output / 'inference-timings.json', {'observations': inference})
        total_ms = [item['timings_ms']['total_ms'] for item in inference]
        infer_ms = [item['timings_ms']['inference_ms'] for item in inference]
        counts = Counter(selection['phases'].values())
        summary = {'schema': 'phase12-reid-execution-summary-v1', 'complete': True,
            'model': model, 'protocol': policy, 'plan_sha256': selection['plan_sha256'],
            'selection_sha256': sha256_file(output / 'selection.json'), 'source_code_sha256': code_hashes,
            'counts': {'crop_observations': len(rows), 'gallery_identities': len(gallery),
                'gallery_crops': sum(map(len, selection['gallery'].values())), 'phases': dict(counts),
                'eligible_query_crops': len(selected), 'excluded_near_registration_queries': len(exclusions),
                'query_windows': len(selection['windows']), 'paired_reviewed_windows': len(paired['fpir5']['single']),
                'model_inference_calls': len(inference)},
            'paired': {point: value['summary'] for point, value in paired.items()},
            'timing': {'preflight_seconds': preflight_seconds, 'model_load_seconds': model_load_seconds,
                'wall_seconds': time.perf_counter() - started,
                'image_total_scope': 'existing embedder call: queue/preprocess/inference/resource checks; excludes PNG decode/fingerprints, ranking and aggregation',
                'image_total_median_ms': float(np.median(total_ms)), 'image_total_p95_ms': float(np.percentile(total_ms, 95)),
                'image_inference_median_ms': float(np.median(infer_ms)), 'image_inference_p95_ms': float(np.percentile(infer_ms, 95))},
            'resource_peaks': resource_peaks, 'model_integrity': {'before': before, 'after': after,
                'state_sha256_before': model['model_state_sha256'], 'state_sha256_after': after_model['model_state_sha256'],
                'max_abs_state_change': 0.0, 'comparison': 'identical full named-state SHA256; no extra model copy allocated'},
            'video_results': video_results, 'source_inputs_unchanged': True,
            'no_training_or_threshold_tuning': True, 'original_test_inference_calls': 0,
            'metrics_conditioned_on_reviewed_eligible_detected_query_windows': True,
            'independent_physical_identity_verified': False, 'push_sent': False}
        summary['artifact_sha256'] = {str(path.relative_to(output)): sha256_file(path)
            for path in sorted(output.rglob('*')) if path.is_file() and path != marker}
        _json_write(output / 'summary.json', summary)
        marker.unlink()
        return {'summary_path': str(output / 'summary.json'), 'summary_sha256': sha256_file(output / 'summary.json'),
                'paired_results_path': str(output / 'paired-results.json'), 'video_results': video_results,
                'counts': summary['counts'], 'timing': summary['timing']}
    except BaseException as exc:
        _json_write(output / 'failure.json', {'complete': False, 'error_type': type(exc).__name__,
            'message': str(exc), 'completed_model_inference_calls': len(inference),
            'resume_or_overwrite_supported': False, 'plan_sha256': selection['plan_sha256']})
        raise
