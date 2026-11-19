"""Synthetic labels/boundaries plus one-second local H.264 encode verification."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from video_reid import render
from video_reid.detection import open_oriented_video, sha256_file


def decision(*, accepted=True, identity='bag-A', score=.8):
    return {'top1_id': identity, 'similarity': score, 'accepted': accepted,
            'threshold': .7254211227258719, 'operating_point': 'fpir5',
            'development_only': True}


def metadata(video):
    frames = []
    observations = []
    for index in range(5):
        boxes = [] if index == 4 else [{'track_id': 1, 'xyxy': [40., 80., 200., 220.],
                                      'confidence': .9, 'class_id': 28}]
        frames.append({'frame_index': index, 'timestamp_seconds': index / 5,
                       'width': 320, 'height': 240, 'detections': boxes})
        if index < 3:
            phase = ['registration', 'gap', 'query'][index]
            observations.append({'observation_id': f'{video.stem}:{index}:0', 'frame_index': index,
                'detection_index': 0, 'track_id': 1, 'phase': phase,
                'single': decision() if phase == 'query' else None,
                'multi': decision(accepted=False, identity='bag-B', score=.70) if phase == 'query' else None,
                'visual_truth': 'visually-reviewed-object-A'})
    detections = {'schema_version': 1, 'complete': True, 'config': {'sample_fps': 5},
        'video': {'sha256': sha256_file(video), 'rotation_metadata_degrees': 0,
                  'coordinate_space': 'display_oriented_full_frame_xyxy_pixels'},
        'frames': frames}
    reid = {'video_sha256': sha256_file(video), 'observations': observations,
        'model': {'model_version': 'last2-seed42-epoch3'},
        'protocol': {'thresholds': {'fpir5': .7254211227258719, 'fpir10': .7070059653125683},
                     'additional_field_is_preserved': True}}
    return detections, reid


@pytest.fixture
def simple_inputs(tmp_path):
    video = tmp_path / 'source.mp4'
    video.write_bytes(b'synthetic metadata-only input, no decoding')
    detections, reid = metadata(video)
    return video, detections, reid


def test_decision_labels_show_candidate_cosine_and_acceptance_without_probability():
    label = render._decision_label('S', decision())
    assert 'ID=bag-A' in label and 'cos=0.8000' in label and 'ACCEPT' in label
    assert '%' not in label
    assert 'REJECT' in render._decision_label('M', decision(accepted=False))
    assert 'none' in render._decision_label('S', decision(accepted=False, identity=None, score=None))


@pytest.mark.parametrize('changes', [
    {'accepted': 'false'}, {'similarity': float('nan')}, {'similarity': 80},
    {'similarity': None}, {'top1_id': None}, {'top1_id': []},
])
def test_invalid_decision_values_are_not_rendered(changes):
    value = decision()
    value.update(changes)
    with pytest.raises(render.RenderError):
        render._decision_label('S', value)


def test_missing_and_nonquery_labels_never_show_predictions():
    assert render._observation_labels(None)[1] == (160, 160, 160)
    for phase in ('registration', 'gap'):
        lines, color = render._observation_labels({'phase': phase, 'single': None, 'multi': None})
        assert all('ID=' not in line and 'ACCEPT' not in line for line in lines)
        assert color == (160, 160, 160)
    assert render._observation_labels({'phase': 'query', 'single': None, 'multi': None})[1] == (160, 160, 160)


def test_multiple_views_keep_separate_existing_decisions():
    lines, _ = render._observation_labels({'phase': 'query', 'single': decision(),
        'multi': decision(accepted=False, identity='bag-B', score=.70)})
    assert lines == ['S ID=bag-A cos=0.8000 ACCEPT', 'M ID=bag-B cos=0.7000 REJECT']


def test_validate_input_join_preserves_missing_annotations_and_extra_fields(simple_inputs):
    video, detections, reid = simple_inputs
    source_sha, frames, observations, size, fps = render._validate_inputs(video, detections, reid)
    assert source_sha == sha256_file(video)
    assert len(frames) == 5 and len(observations) == 3 and (3, 0) not in observations
    assert size == (320, 240) and fps == 5
    assert observations[2, 0]['visual_truth'] == 'visually-reviewed-object-A'
    assert reid['protocol']['additional_field_is_preserved']


@pytest.mark.parametrize('change', [
    'wrong_video', 'wrong_reid_video', 'noncomplete', 'unsorted_frames', 'wrong_coordinate_space',
    'wrong_track', 'missing_detection', 'duplicate_observation', 'wrong_observation_id',
    'nonquery_prediction', 'invalid_bbox', 'invalid_threshold', 'inconsistent_dimensions',
])
def test_inconsistent_inputs_fail_before_encoding(simple_inputs, change):
    video, detections, reid = simple_inputs
    if change == 'wrong_video': detections['video']['sha256'] = '0' * 64
    elif change == 'wrong_reid_video': reid['video_sha256'] = '0' * 64
    elif change == 'noncomplete': detections['complete'] = False
    elif change == 'unsorted_frames': detections['frames'][1]['frame_index'] = 0
    elif change == 'wrong_coordinate_space': detections['video']['coordinate_space'] = 'resized_letterbox'
    elif change == 'wrong_track': reid['observations'][0]['track_id'] = 2
    elif change == 'missing_detection': reid['observations'][0]['detection_index'] = 10
    elif change == 'duplicate_observation': reid['observations'].append(deepcopy(reid['observations'][0]))
    elif change == 'wrong_observation_id': reid['observations'][0]['observation_id'] = 'other:0:0'
    elif change == 'nonquery_prediction': reid['observations'][0]['single'] = decision()
    elif change == 'invalid_bbox': detections['frames'][0]['detections'][0]['xyxy'][0] = -1
    elif change == 'invalid_threshold': reid['protocol']['thresholds']['fpir5'] = float('inf')
    elif change == 'inconsistent_dimensions': detections['frames'][1]['width'] = 321
    with pytest.raises(render.RenderError):
        render._validate_inputs(video, detections, reid)


@pytest.mark.parametrize('source, expected', [
    ((1080, 1920), (720, 1280)), ((1920, 1080), (720, 404)),
    ((321, 241), (320, 240)), ((320, 240), (320, 240)),
])
def test_output_dimensions_bound_without_upsampling(source, expected):
    assert render._output_dimensions(*source) == expected


def test_draw_frame_does_not_modify_caller_or_source_boxes(simple_inputs):
    _, detections, reid = simple_inputs
    frame = np.full((240, 320, 3), 100, dtype=np.uint8)
    original = frame.copy()
    record = deepcopy(detections['frames'][2])
    observations = {(2, 0): reid['observations'][2]}
    rendered = render._draw_frame(frame, record, observations, (320, 240), reid['protocol']['thresholds'])
    assert np.array_equal(frame, original)
    assert record == detections['frames'][2]
    assert rendered.shape == frame.shape and not np.array_equal(rendered, frame)


def test_right_exit_box_keeps_complete_labels_inside_frame_at_readable_font(monkeypatch):
    import cv2
    frame = np.zeros((1280, 720, 3), dtype=np.uint8)
    record = {'frame_index': 3557, 'timestamp_seconds': 118.63, 'width': 720, 'height': 1280,
              'detections': [{'track_id': 123, 'xyxy': [690., 1160., 719., 1279.]}]}
    observation = {'phase': 'query', 'single': decision(identity='V4367-NAVY-RIM'),
                   'multi': decision(identity='V4367-NAVY-RIM', score=.89)}
    drawn = []
    original = cv2.putText
    def capture(image, text, origin, font, scale, color, thickness, line_type):
        drawn.append((text, origin, font, scale, thickness))
        return original(image, text, origin, font, scale, color, thickness, line_type)
    monkeypatch.setattr(cv2, 'putText', capture)
    render._draw_frame(frame, record, {(3557, 0): observation}, (720, 1280),
                       {'fpir5': .7254211227258719, 'fpir10': .7070059653125683})
    labels = [item for item in drawn if item[0].startswith(('T123 ', 'S ID=', 'M ID='))]
    assert len(labels) == 3
    assert all(item[3] == .45 for item in labels)
    assert all('ACCEPT' in item[0] for item in labels[1:])
    for text, (x, y), font, scale, thickness in labels:
        (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
        assert 0 <= x - 1 and x + text_width + 1 < 720
        assert 0 <= y - text_height - 1 and y + baseline + 1 < 1280


@pytest.fixture(scope='module')
def one_second_source(tmp_path_factory):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg or not shutil.which('ffprobe'):
        pytest.skip('Local ffmpeg/ffprobe unavailable')
    path = tmp_path_factory.mktemp('render-synthetic-source') / 'source.mp4'
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
        '-f', 'lavfi', '-i', 'testsrc2=size=320x240:rate=5:duration=1', '-an',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(path)],
        capture_output=True, check=True, timeout=30)
    return path


@pytest.fixture
def encoding_inputs(tmp_path, one_second_source):
    video = tmp_path / 'source.mp4'
    shutil.copyfile(one_second_source, video)
    detections, reid = metadata(video)
    detection_path, reid_path = tmp_path / 'detections.json', tmp_path / 'reid.json'
    detection_path.write_text(json.dumps(detections))
    reid_path.write_text(json.dumps(reid))
    return video, detection_path, reid_path, tmp_path / 'out'


def test_real_one_second_h264_render_ffprobe_and_no_overwrite(encoding_inputs):
    video, detection_path, reid_path, output = encoding_inputs
    before = {path: sha256_file(path) for path in (video, detection_path, reid_path)}
    result = render.render_results(video, detection_path, reid_path, output)
    assert result['frames'] == 5 and result['fps'] == 5 and result['dimensions'] == [320, 240]
    verification = json.loads(Path(result['ffprobe_path']).read_text())
    assert verification['verified'] and verification['expected_duration_seconds'] == 1
    assert verification['probe']['streams'][0]['codec_name'] == 'h264'
    receipt = json.loads(Path(result['receipt_path']).read_text())
    assert receipt['model_inference_calls'] == 0 and receipt['decisions_recomputed'] is False
    assert receipt['silent'] and receipt['detections_without_reid_annotation'] == 1
    assert receipt['video_sha256'] == sha256_file(result['video_path'])
    assert all(sha256_file(path) == digest for path, digest in before.items())
    assert set(path.name for path in output.iterdir()) == {'annotated.mp4', 'ffprobe.json', 'render-receipt.json'}
    capture, _ = open_oriented_video(result['video_path'])
    try:
        ok, frame = capture.read()
        assert ok and frame.shape == (240, 320, 3)
    finally:
        capture.release()
    with pytest.raises(render.RenderError, match='frame-count'):
        render._probe(result['video_path'], (320, 240), 6, 5)
    rendered_sha = sha256_file(result['video_path'])
    with pytest.raises(FileExistsError):
        render.render_results(video, detection_path, reid_path, output)
    assert sha256_file(result['video_path']) == rendered_sha


def test_source_timestamp_mismatch_does_not_publish_and_releases_lock(encoding_inputs):
    video, detection_path, reid_path, output = encoding_inputs
    value = json.loads(detection_path.read_text())
    value['frames'][0]['timestamp_seconds'] = .01
    detection_path.write_text(json.dumps(value))
    with pytest.raises(render.RenderError, match='timestamp'):
        render.render_results(video, detection_path, reid_path, output)
    assert list(output.iterdir()) == []


def test_encoder_failure_is_bounded_and_not_published(monkeypatch, encoding_inputs):
    video, detection_path, reid_path, output = encoding_inputs
    original = shutil.which
    monkeypatch.setattr(render.shutil, 'which', lambda name: original('false') if name == 'ffmpeg' else original(name))
    with pytest.raises(render.RenderError, match='encoder|encoding'):
        render.render_results(video, detection_path, reid_path, output)
    assert list(output.iterdir()) == []


def test_result_change_during_render_is_rejected(monkeypatch, encoding_inputs):
    video, detection_path, reid_path, output = encoding_inputs
    original = render._draw_frame
    def mutate(*args):
        result = original(*args)
        reid_path.write_text('{}')
        return result
    monkeypatch.setattr(render, '_draw_frame', mutate)
    with pytest.raises(render.RenderError, match='changed during'):
        render.render_results(video, detection_path, reid_path, output)
    assert list(output.iterdir()) == []


def test_nonfinite_json_is_rejected_before_video_open(tmp_path):
    path = tmp_path / 'bad.json'
    path.write_text('{"score":NaN}')
    with pytest.raises(render.RenderError, match='Nonfinite'):
        render._read_json(path)
