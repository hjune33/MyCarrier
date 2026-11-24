"""Bounded, no-training five-view capture quality and registration operations.

Quality is a development heuristic, not an angle or physical-identity model.
Final registration rechecks every uploaded byte; client quality claims are never
trusted. Only the five accepted JPEGs persist, in one Gallery transaction.
"""
import hashlib
import json
import math
import time

import cv2
import numpy as np
from PIL import Image

import db
from carrier_ops import _decode, _embedding, _thumbnail
from embedder import ImageValidationError
from carrier_service.roi import prepare_roi
from quality import check_quality, BLUR_THRESHOLD, BRIGHT_MIN, BRIGHT_MAX
from registration_policy import GUIDED_VERSION, VIEWS

QUALITY_POLICY = {'version': 'guided-quality-v1', 'min_image_edge': 240,
                  'max_image_edge': 1280, 'min_box_edge': 100,
                  'min_box_area_fraction': .12, 'edge_margin_fraction': .015,
                  'blur_threshold': BLUR_THRESHOLD, 'brightness_min': BRIGHT_MIN, 'brightness_max': BRIGHT_MAX,
                  'quality_crop_long_edge': 256}
QUALITY_SHA = hashlib.sha256(json.dumps(QUALITY_POLICY, sort_keys=True).encode()).hexdigest()
MAX_CAPTURE_BYTES = 1024 * 1024


def _error(message, code):
    raise ImageValidationError(message, code=code)


def _relative_box(value, width, height):
    if (not isinstance(value, list) or len(value) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
            or not 0 <= value[0] < value[2] <= 1 or not 0 <= value[1] < value[3] <= 1):
        _error('캐리어 영역을 다시 지정해주세요.', 'invalid_guided_region')
    return [value[0]*width, value[1]*height, value[2]*width, value[3]*height]


def inspect_decoded(decoded, detector, region=None):
    width, height = decoded.width, decoded.height
    base = {'acceptable': False, 'width': width, 'height': height,
            'source_sha256': decoded.raw_sha256, 'pixel_sha256': decoded.pixel_sha256,
            'quality_policy_sha256': QUALITY_SHA, 'angle_automatically_verified': False}

    def fail(reason, message):
        return {**base, 'reason': reason, 'message': message}

    if min(width, height) < 240 or max(width, height) > 1280:
        return fail('resolution', '사진이 작거나 해상도가 맞지 않아요. 카메라를 다시 연결해주세요.')
    if region is None:
        if detector is None:
            return fail('detector_unavailable', '자동 탐지를 사용할 수 없어요. 캐리어 영역을 직접 지정해주세요.')
        detections = list(detector.detect(decoded.image))
        if not detections:
            return fail('no_suitcase', '캐리어를 찾지 못했어요. 전체가 보이게 하거나 영역을 직접 지정해주세요.')
        if len(detections) != 1:
            return fail('multiple_suitcases', '캐리어가 여러 개 보여요. 등록할 캐리어 하나만 비춰주세요.')
        box = list(detections[0].xyxy)
        source = 'detector'
    else:
        box = _relative_box(region, width, height)
        source = 'user_region'
    x1, y1, x2, y2 = box
    if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
        return fail('invalid_box', '캐리어 전체가 화면 안에 보이도록 다시 촬영해주세요.')
    margin = min(x1/width, y1/height, (width-x2)/width, (height-y2)/height)
    if margin < .015:
        return fail('edge_contact', '캐리어가 화면 가장자리에서 잘릴 수 있어요. 조금 뒤로 이동해주세요.')
    if min(x2-x1, y2-y1) < 100 or (x2-x1)*(y2-y1)/(width*height) < .12:
        return fail('too_small', '캐리어가 너무 작게 보여요. 조금 가까이에서 다시 촬영해주세요.')
    spec = {'source_sha256': decoded.raw_sha256, 'box': box}
    # Same source-bound crop used by the fixed Last2 preprocessing later.
    with decoded.image.crop(tuple(map(int, box))) as crop:
        crop.thumbnail((256, 256), Image.Resampling.BICUBIC)
        bgr = np.asarray(crop)[:, :, ::-1].copy()
        acceptable, quality = check_quality(bgr)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        tiny = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        bits = (tiny[:, 1:] > tiny[:, :-1]).reshape(-1)
        signature = format(sum(int(bit) << i for i, bit in enumerate(bits)), '016x')
    if not acceptable:
        return {**fail('quality_low', f"{quality['fail']}. 다시 촬영해주세요."), 'quality': quality}
    return {**base, 'acceptable': True, 'reason': 'ready', 'message': '선명해요. 잠시 그대로 유지해주세요.',
            'roi': spec, 'normalized_box': [x1/width, y1/height, x2/width, y2/height],
            'region_source': source, 'quality': quality, 'signature': signature,
            'quality_is_development_heuristic': True}


def inspect_capture(raw, detector, protection, scheduler, region=None):
    if len(raw) > MAX_CAPTURE_BYTES:
        _error('촬영 사진은 1MB 이내여야 해요.', 'guided_image_too_large')
    with _decode(raw, protection) as decoded:
        if decoded.original_format != 'JPEG':
            _error('카메라에서 촬영한 JPEG 사진이 필요해요.', 'guided_jpeg_required')
        # Worker-owned image remains valid even after an HTTP queue timeout.
        from dataclasses import replace
        owned = replace(decoded, image=decoded.image.copy())
        def work():
            try:
                return inspect_decoded(owned, detector, region)
            finally:
                owned.close()
        return scheduler.run(work)


def mean_five(vectors):
    raw = np.asarray(vectors)
    if np.iscomplexobj(raw):
        _error('등록 임베딩이 올바르지 않아요.', 'invalid_guided_embeddings')
    values = np.asarray(raw, dtype=np.float64)
    if values.shape != (5, 128) or not np.isfinite(values).all():
        _error('등록 임베딩이 올바르지 않아요.', 'invalid_guided_embeddings')
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        _error('등록 임베딩을 확인하지 못했어요.', 'invalid_guided_embeddings')
    mean = (values/norms).mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm <= 1e-12:
        _error('대표 임베딩을 만들지 못했어요.', 'invalid_guided_embeddings')
    return (mean/norm).astype(np.float32)


def register_guided(raw_photos, regions, model, detector, protection, scheduler, *,
                    confirmed=False, display_name='', flight_no=''):
    if len(raw_photos) != 5 or not isinstance(regions, list) or len(regions) != 5:
        _error('정면·측면·후면·상단·하단 사진 5장이 모두 필요해요.', 'five_photos_required')
    if confirmed is not True:
        _error('같은 캐리어의 안내된 다섯 방향인지 확인해주세요.', 'guided_confirmation_required')
    started = time.perf_counter()
    inspected = [inspect_capture(raw, detector, protection, scheduler, region)
                 for raw, region in zip(raw_photos, regions)]
    for label, check in zip(('정면','측면','후면','상단','하단'), inspected):
        if not check['acceptable']:
            _error(f"{label}: {check['message']}", 'guided_quality_rejected')
    for key in ('source_sha256', 'pixel_sha256'):
        if len({check[key] for check in inspected}) != 5:
            _error('같은 사진이 반복됐어요. 해당 방향을 다시 촬영해주세요.', 'duplicate_registration_photos')
    images = []
    crops = []
    try:
        metadata = []
        for view, raw, check in zip(VIEWS, raw_photos, inspected):
            image = _decode(raw, protection); images.append(image)
            crop, roi = prepare_roi(image, check['roi']); crops.append(crop)
            metadata.append({**image.metadata(), 'roi': roi, 'view': view,
                             'registration_policy': GUIDED_VERSION, 'quality': check['quality'],
                             'quality_policy_sha256': QUALITY_SHA, 'region_source': check['region_source'],
                             'camera_angle_automatically_verified': False})
        for key in ('crop_pixel_sha256', 'input_pixel_sha256'):
            if len({item['roi'][key] for item in metadata}) != 5:
                _error('같은 영역의 사진이 반복됐어요. 다시 촬영해주세요.', 'duplicate_registration_photos')
        vectors = [_embedding(model, crop, scheduler).vector for crop in crops]
        prototype = mean_five(vectors)
        record = db.register_carrier_record(flight_no, prototype, model.metadata, metadata,
            display_name=display_name, thumbnail=_thumbnail(crops[0]),
            different_angles_confirmed=True, original_photos=raw_photos)
        return {'success': True, **record, 'image_count': 5, 'used_frames': 5,
                'registration_policy': GUIDED_VERSION, 'development_only': True,
                'camera_angle_automatically_verified': False,
                'timings_ms': {'total_ms': (time.perf_counter()-started)*1000}}
    finally:
        for image in crops+images:
            image.close()
