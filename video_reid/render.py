"""Render already computed detection/Re-ID results without running any model.

Output is silent H.264 at the configured detector sampling rate. Sampled frames
are equally spaced in this presentation, so irregular source/VFR timestamps can
cause a nominal playback-time difference. Original timing remains in the JSON.
"""
from __future__ import annotations

from contextlib import suppress
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .detection import open_oriented_video, sha256_file


class RenderError(ValueError):
    pass


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _read_json(path):
    def invalid_constant(value):
        raise RenderError('Nonfinite JSON numbers are not supported')
    with Path(path).open(encoding='utf-8') as stream:
        value = json.load(stream, parse_constant=invalid_constant)
    if not isinstance(value, dict):
        raise RenderError('Expected a JSON object')
    return value


def _safe_text(value, maximum=72):
    text = ' '.join(str(value).split()).encode('ascii', 'replace').decode('ascii')
    return text if len(text) <= maximum else text[:maximum - 3] + '...'


def _decision_label(prefix, decision):
    if not isinstance(decision, dict) or type(decision.get('accepted')) is not bool:
        raise RenderError('A Re-ID decision must contain a boolean accepted value')
    identifier, similarity = decision.get('top1_id'), decision.get('similarity')
    if identifier is not None and (type(identifier) not in (int, str) or not str(identifier).strip()):
        raise RenderError('Invalid Re-ID top1_id')
    if similarity is not None and (not _finite(similarity) or not -1.000001 <= similarity <= 1.000001):
        raise RenderError('Re-ID similarity must be a finite cosine value')
    if (identifier is None) != (similarity is None) or (decision['accepted'] and identifier is None):
        raise RenderError('Empty Gallery decisions cannot have a candidate or acceptance')
    status = 'ACCEPT' if decision['accepted'] else 'REJECT'
    cosine = 'n/a' if similarity is None else f'{similarity:.4f}'
    identity = 'none' if identifier is None else _safe_text(identifier, 34)
    return f'{prefix} ID={identity} cos={cosine} {status}'


def _observation_labels(observation):
    if observation is None:
        return ['NO Re-ID annotation'], (160, 160, 160)
    phase = observation['phase']
    if phase != 'query':
        return [f'{phase.upper()} | no prediction'], (160, 160, 160)
    lines = []
    for prefix, key in [('S', 'single'), ('M', 'multi')]:
        if observation.get(key) is not None:
            lines.append(_decision_label(prefix, observation[key]))
    if not lines:
        return ['QUERY | no Re-ID result'], (160, 160, 160)
    primary = observation.get('single') or observation.get('multi')
    return lines, (40, 200, 60) if primary['accepted'] else (50, 60, 235)


def _validate_inputs(video, detections, reid):
    if detections.get('schema_version') != 1 or detections.get('complete') is not True:
        raise RenderError('Rendering requires a completed detection result')
    frames = detections.get('frames')
    if not isinstance(frames, list) or not frames:
        raise RenderError('No processed detection frames')
    rate = detections.get('config', {}).get('sample_fps')
    if not _finite(rate) or not 0 < rate <= 120:
        raise RenderError('Invalid detection sampling rate')
    if detections.get('video', {}).get('coordinate_space') != 'display_oriented_full_frame_xyxy_pixels':
        raise RenderError('Unsupported detection coordinate space')
    source_sha = sha256_file(video)
    if detections.get('video', {}).get('sha256') != source_sha:
        raise RenderError('Detection video SHA-256 mismatch')
    optional_reid_sha = reid.get('video_sha256', reid.get('video', {}).get('sha256'))
    if optional_reid_sha is not None and optional_reid_sha != source_sha:
        raise RenderError('Re-ID video SHA-256 mismatch')
    references = {}
    previous_frame, previous_time, dimensions = -1, -1., None
    for frame in frames:
        if (not isinstance(frame, dict) or not _integer(frame.get('frame_index'))
                or frame['frame_index'] <= previous_frame
                or not _finite(frame.get('timestamp_seconds'))
                or frame['timestamp_seconds'] <= previous_time
                or not _integer(frame.get('width'), 2) or not _integer(frame.get('height'), 2)
                or frame['width'] * frame['height'] > 25_000_000
                or max(frame['width'], frame['height']) > 8192
                or not isinstance(frame.get('detections'), list)):
            raise RenderError('Invalid processed frame order, time, dimensions or boxes')
        size = (frame['width'], frame['height'])
        if dimensions is not None and size != dimensions:
            raise RenderError('Detection frame dimensions changed')
        dimensions = size
        for index, box in enumerate(frame['detections']):
            xyxy = box.get('xyxy') if isinstance(box, dict) else None
            if (not isinstance(xyxy, list) or len(xyxy) != 4 or any(not _finite(v) for v in xyxy)
                    or not 0 <= xyxy[0] < xyxy[2] <= size[0]
                    or not 0 <= xyxy[1] < xyxy[3] <= size[1]
                    or not _integer(box.get('track_id'), 1)):
                raise RenderError('Detection has invalid original-frame box or track ID')
            references[frame['frame_index'], index] = box
        previous_frame, previous_time = frame['frame_index'], frame['timestamp_seconds']
    if not isinstance(reid.get('model'), dict) or not isinstance(reid.get('protocol'), dict):
        raise RenderError('Re-ID model and protocol metadata are required')
    thresholds = reid['protocol'].get('thresholds')
    if (not isinstance(thresholds, dict) or not thresholds
            or any(not isinstance(key, str) or not _finite(value) or not -1 <= value <= 1
                   for key, value in thresholds.items())):
        raise RenderError('Expected explicit finite score-only thresholds')
    observations = reid.get('observations')
    if not isinstance(observations, list):
        raise RenderError('Expected Re-ID observations list')
    by_coordinate, identifiers = {}, set()
    for observation in observations:
        if not isinstance(observation, dict):
            raise RenderError('Expected Re-ID observation object')
        frame_index, detection_index = observation.get('frame_index'), observation.get('detection_index')
        if not _integer(frame_index) or not _integer(detection_index):
            raise RenderError('Invalid Re-ID observation coordinates')
        coordinate = (frame_index, detection_index)
        expected_id = f'{video.stem}:{frame_index}:{detection_index}'
        if (coordinate not in references or coordinate in by_coordinate
                or observation.get('observation_id') != expected_id or expected_id in identifiers
                or observation.get('track_id') != references[coordinate]['track_id']
                or type(observation.get('track_id')) is not int
                or observation.get('phase') not in {'registration', 'gap', 'query'}):
            raise RenderError('Re-ID observation identity, track, phase or detection reference mismatch')
        if observation['phase'] != 'query' and any(observation.get(k) is not None for k in ('single', 'multi')):
            raise RenderError('Registration/gap observations cannot contain predictions')
        _observation_labels(observation)
        by_coordinate[coordinate] = observation
        identifiers.add(expected_id)
    return source_sha, frames, by_coordinate, dimensions, float(rate)


def _output_dimensions(width, height):
    scale = min(1., 720 / width, 1280 / height)
    return max(2, 2 * int(width * scale / 2)), max(2, 2 * int(height * scale / 2))


def _draw_frame(frame, record, observations, output_dimensions, thresholds):
    import cv2
    width, height = output_dimensions
    canvas = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA).copy()
    scale_x, scale_y = width / record['width'], height / record['height']
    font = cv2.FONT_HERSHEY_SIMPLEX

    def line(text, x, y, color, max_width):
        text = _safe_text(text, 140)
        font_scale = .45
        measured = cv2.getTextSize(text, font, font_scale, 1)[0][0]
        # Measure again after scaling: font/stroke rounding is not linear, and
        # antialiasing needs an extra pixel inside the padded label rectangle.
        available = max(1, int(max_width) - 1)
        while measured > available:
            font_scale *= .99 * available / measured
            measured = cv2.getTextSize(text, font, font_scale, 1)[0][0]
        cv2.putText(canvas, text, (x, y), font, font_scale, color, 1, cv2.LINE_AA)

    header_height = min(82, max(48, height // 5))
    for index, detection in enumerate(record['detections']):
        x1, y1, x2, y2 = detection['xyxy']
        first = (max(0, min(width - 1, round(x1 * scale_x))),
                 max(0, min(height - 1, round(y1 * scale_y))))
        second = (max(0, min(width - 1, round(x2 * scale_x))),
                  max(0, min(height - 1, round(y2 * scale_y))))
        observation = observations.get((record['frame_index'], index))
        labels, color = _observation_labels(observation)
        cv2.rectangle(canvas, first, second, color, 2)
        labels = [f'T{detection["track_id"]} (tracker, not GT)', *labels]
        row_height = 16
        margin, padding = 4, 4
        measurements = [cv2.getTextSize(_safe_text(text, 140), font, .45, 1) for text in labels]
        text_width = max(size[0][0] for size in measurements)
        text_height = max(size[0][1] for size in measurements)
        baseline = max(size[1] for size in measurements)
        block_width = min(470, max(1, width - 2 * margin), text_width + 2 * padding + 2)
        block_height = 2 * padding + text_height + baseline + row_height * (len(labels) - 1)
        # Move the whole measured block left at the exit edge, preserving the
        # normal font size when it fits the full 470px budget.
        label_x = max(0, min(first[0], width - margin - block_width))
        label_top = min(max(header_height + margin, first[1] - block_height),
                        max(0, height - margin - block_height))
        label_y = label_top + padding + text_height
        block_right = label_x + block_width - 1
        cv2.rectangle(canvas, (label_x, label_top),
                      (block_right, min(height - 1, label_top + block_height - 1)), (12, 12, 12), -1)
        for row, text in enumerate(labels):
            text_color = color
            if observation is not None and observation['phase'] == 'query':
                view = 'single' if text.startswith('S ') else 'multi' if text.startswith('M ') else None
                if view is not None:
                    text_color = (40, 200, 60) if observation[view]['accepted'] else (50, 60, 235)
            line(text, label_x + padding, label_y + row * row_height, text_color,
                 max(1, block_width - 2 * padding))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (width - 1, header_height - 1), (0, 0, 0), -1)
    canvas[:header_height] = cv2.addWeighted(overlay[:header_height], .86, canvas[:header_height], .14, 0)
    threshold_order = ([k for k in ('fpir5', 'fpir10') if k in thresholds]
                       + sorted(k for k in thresholds if k not in {'fpir5', 'fpir10'}))
    threshold_text = ' '.join(f'{_safe_text(k, 14)}={thresholds[k]:.4f}' for k in threshold_order)
    headers = ['Fixed Last2 seed42 epoch3 | same-video pilot',
               f'Score-only DEV thresholds: {threshold_text}',
               'S=1 image, M=2-image mean | cosine, not probability',
               f'Frame {record["frame_index"]} | source {record["timestamp_seconds"]:.3f}s | tracker ID != GT']
    row_height = max(10, (header_height - 6) // 4)
    for index, text in enumerate(headers):
        line(text, 5, 12 + index * row_height, (245, 245, 245), max(1, width - 10))
    return np.ascontiguousarray(canvas)


def _write_frame(process, frame, timeout=30.):
    """Bound each raw frame write so a stopped encoder cannot hang the runner."""
    descriptor = process.stdin.fileno()
    payload = memoryview(frame.tobytes())
    deadline = time.monotonic() + timeout
    while payload:
        if process.poll() is not None:
            raise RenderError('H.264 encoder stopped before receiving all frames')
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([], [descriptor], [], max(0, remaining))[1]:
            raise RenderError('H.264 encoder frame write timed out')
        try:
            count = os.write(descriptor, payload[:65536])
        except BlockingIOError:
            continue
        except BrokenPipeError as exc:
            raise RenderError('H.264 encoder closed its input unexpectedly') from exc
        if count <= 0:
            raise RenderError('H.264 encoder accepted no bytes')
        payload = payload[count:]


def _probe(path, expected_dimensions, expected_frames, expected_rate):
    ffprobe = shutil.which('ffprobe')
    if not ffprobe:
        raise RenderError('Local ffprobe is required')
    command = [ffprobe, '-v', 'error', '-count_frames', '-show_entries',
        'stream=codec_name,codec_type,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,duration,pix_fmt:format=duration',
        '-of', 'json', str(path)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True)
        value = json.loads(result.stdout)
        streams = value['streams']
        videos = [s for s in streams if s.get('codec_type') == 'video']
        if len(videos) != 1 or len(streams) != 1:
            raise RenderError('Rendered MP4 must contain exactly one silent video stream')
        stream = videos[0]
        rate = float(Fraction(stream['avg_frame_rate']))
        duration = float(stream['duration'])
        if (stream['codec_name'] != 'h264' or stream['pix_fmt'] != 'yuv420p'
                or (stream['width'], stream['height']) != expected_dimensions
                or int(stream['nb_read_frames']) != expected_frames
                or not math.isclose(rate, expected_rate, rel_tol=1e-8, abs_tol=1e-8)
                or not math.isclose(duration, expected_frames / expected_rate, abs_tol=.002)):
            raise RenderError('Rendered MP4 failed codec/dimension/frame-count/fps/duration verification')
        return {'verified': True, 'expected_frames': expected_frames, 'expected_fps': expected_rate,
                'expected_duration_seconds': expected_frames / expected_rate, 'probe': value}
    except (subprocess.SubprocessError, OSError, ValueError, KeyError, ZeroDivisionError) as exc:
        if isinstance(exc, RenderError):
            raise
        raise RenderError('ffprobe could not verify the rendered MP4') from exc


def _json_write(path, payload):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def render_results(video_path, detection_path, reid_path, output_dir):
    """Render saved outputs only; publish annotated.mp4 + verification receipts.

    Missing Re-ID observations are gray. Registration/gap predictions are
    rejected as inconsistent inputs; the renderer does not run inference or make
    acceptance decisions. Existing output files are never replaced.
    """
    import cv2
    video = Path(video_path).expanduser().resolve(strict=True)
    detection_file = Path(detection_path).expanduser().resolve(strict=True)
    reid_file = Path(reid_path).expanduser().resolve(strict=True)
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg or not shutil.which('ffprobe'):
        raise RenderError('Local ffmpeg and ffprobe are required')
    inputs = {str(path): sha256_file(path) for path in (video, detection_file, reid_file)}
    code_sha = sha256_file(__file__)
    detections, reid = _read_json(detection_file), _read_json(reid_file)
    source_sha, frames, observations, source_dimensions, fps = _validate_inputs(video, detections, reid)
    dimensions = _output_dimensions(*source_dimensions)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    names = ('annotated.mp4', 'ffprobe.json', 'render-receipt.json')
    if any((output / name).exists() for name in names):
        raise FileExistsError('Refusing to overwrite existing rendered results')
    lock = output / '.render-in-progress.lock'
    with lock.open('x', encoding='ascii') as stream:
        stream.write('exclusive local render\n')
    capture, process = None, None
    started = time.perf_counter()
    try:
        if any((output / name).exists() for name in names):
            raise FileExistsError('Refusing to overwrite existing rendered results')
        with tempfile.TemporaryDirectory(prefix='.render-', dir=output) as temporary:
            temporary = Path(temporary)
            encoded = temporary / 'annotated.mp4'
            log = temporary / 'ffmpeg.stderr'
            capture, video_metadata = open_oriented_video(video)
            if (video_metadata['orientation_auto'] is not True
                    or video_metadata['rotation_metadata_degrees'] != detections['video']['rotation_metadata_degrees']):
                raise RenderError('Render decoder rotation differs from detection coordinates')
            command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
                '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{dimensions[0]}x{dimensions[1]}',
                '-framerate', str(Fraction(str(fps)).limit_denominator(1_000_000)), '-i', 'pipe:0',
                '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
                '-threads', '2', '-movflags', '+faststart', str(encoded)]
            with log.open('wb') as errors:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                           stderr=errors, bufsize=0)
                os.set_blocking(process.stdin.fileno(), False)
                frame_index, written = -1, 0
                try:
                    for record in frames:
                        while frame_index < record['frame_index']:
                            ok, frame = capture.read()
                            frame_index += 1
                            if not ok:
                                raise RenderError('Source video ended before all processed frames were reconstructed')
                        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                                or frame.shape != (record['height'], record['width'], 3)):
                            raise RenderError('Render frame shape differs from original detection coordinates')
                        timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                        if not _finite(timestamp) or abs(timestamp - record['timestamp_seconds']) > 1e-5:
                            raise RenderError('Render timestamp differs from saved detection frame')
                        rendered = _draw_frame(frame, record, observations, dimensions, reid['protocol']['thresholds'])
                        _write_frame(process, rendered)
                        written += 1
                    process.stdin.close()
                    if process.wait(timeout=60) != 0:
                        errors.flush()
                        raise RenderError('H.264 encoding failed: ' + log.read_text(errors='replace')[-1200:])
                except BaseException:
                    with suppress(Exception):
                        process.stdin.close()
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=5)
                    raise
            verification = _probe(encoded, dimensions, written, fps)
            for path, digest in inputs.items():
                if sha256_file(path) != digest:
                    raise RenderError('A source video or result JSON changed during rendering')
            if sha256_file(__file__) != code_sha:
                raise RenderError('Renderer code changed during rendering')
            receipt = {'schema_version': 1, 'complete': True, 'source_video_sha256': source_sha,
                'detection_json_sha256': inputs[str(detection_file)], 'reid_json_sha256': inputs[str(reid_file)],
                'renderer_code_sha256': code_sha, 'video_sha256': sha256_file(encoded),
                'source_dimensions': list(source_dimensions), 'output_dimensions': list(dimensions),
                'output_frames': written, 'output_fps': fps, 'silent': True,
                'observations_displayed': len(observations),
                'detections_without_reid_annotation': sum(len(f['detections']) for f in frames) - len(observations),
                'model': reid['model'], 'protocol': reid['protocol'], 'model_inference_calls': 0,
                'track_ids_are_ground_truth': False, 'decisions_recomputed': False,
                'wall_seconds': time.perf_counter() - started,
                'timing_note': 'CFR presentation at sample_fps; source VFR/irregular sampling can differ in playback duration. Original source times remain in detections JSON.',
                'label_note': 'Same-video pilot. Cosine is not a probability. No independent physical identity or airport performance claim.'}
            _json_write(temporary / 'ffprobe.json', verification)
            _json_write(temporary / 'render-receipt.json', receipt)
            for name in names:
                os.link(temporary / name, output / name)
    finally:
        if capture is not None:
            capture.release()
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        lock.unlink(missing_ok=True)
    return {'video_path': str(output / 'annotated.mp4'), 'video_sha256': receipt['video_sha256'],
            'ffprobe_path': str(output / 'ffprobe.json'), 'receipt_path': str(output / 'render-receipt.json'),
            'frames': written, 'fps': fps, 'dimensions': list(dimensions)}
