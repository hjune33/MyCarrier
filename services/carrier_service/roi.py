"""Versioned ROI input composition around the unchanged Last2 processor.

Callers must decode/protect the original upload before passing it here. Neither
the source image nor the fixed model/processor is modified. Detector confidence
is a proposal score, never a physical identity or image-quality guarantee.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys

from PIL import Image

from .images import DecodedImage, ImageValidationError, pixel_sha256

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from video_reid.crops import crop_bounds

ROI_POLICY_VERSION = 'carrier-roi-letterbox-v1'
ROI_POLICY = {
    'version': ROI_POLICY_VERSION,
    'coordinate_space': 'display_oriented_RGB_full_image_xyxy_pixels',
    'margin_fraction_per_side': 0.05,
    'source_bounds': 'floor_left_top_ceil_right_bottom_clip',
    'minimum_original_box_edge': 32,
    'resized_long_edge': 224,
    'resized_short_edge_rounding': 'python_round_minimum_1',
    'resample': 'PIL_BICUBIC',
    'canvas': [256, 256],
    'canvas_rgb': [255, 255, 255],
    'placement': 'floor_center',
    'model_processor': 'unchanged_pinned_256_short_edge_224_center_crop',
}
ROI_POLICY_SHA256 = hashlib.sha256(json.dumps(
    ROI_POLICY, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
_SHA = re.compile(r'[0-9a-f]{64}\Z')


def _box(value, width, height):
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
        raise ImageValidationError('ROI needs four finite pixel coordinates', code='invalid_roi')
    x1, y1, x2, y2 = map(float, value)
    if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
        raise ImageValidationError('ROI is outside the upright source image', code='invalid_roi')
    if min(x2 - x1, y2 - y1) < ROI_POLICY['minimum_original_box_edge']:
        raise ImageValidationError('ROI is too small for matching', code='roi_too_small')
    return [x1, y1, x2, y2]


def prepare_roi(decoded: DecodedImage, spec: dict):
    """Return a new 256px RGB input and hash-bound ROI provenance.

    ``spec`` contains the original upload SHA and a box in upright full-image
    pixels. A mismatched/stale preview can never crop a different upload.
    """
    if (not isinstance(decoded, DecodedImage) or decoded.image.mode != 'RGB'
            or decoded.image.size != (decoded.width, decoded.height)):
        raise ImageValidationError('ROI needs a validated RGB source', code='invalid_roi')
    if not isinstance(spec, dict) or set(spec) != {'source_sha256', 'box'}:
        raise ImageValidationError('ROI specification is incomplete', code='invalid_roi')
    if (not isinstance(spec['source_sha256'], str)
            or spec['source_sha256'] != decoded.raw_sha256):
        raise ImageValidationError('ROI belongs to another upload', code='roi_source_mismatch')
    box = _box(spec['box'], decoded.width, decoded.height)
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * .05, (y2 - y1) * .05
    bounds = crop_bounds([x1-mx, y1-my, x2+mx, y2+my], decoded.width, decoded.height)
    with decoded.image.crop(bounds) as crop:
        crop_sha = pixel_sha256(crop)
        scale = 224 / max(crop.size)
        size = tuple(max(1, min(224, round(edge * scale))) for edge in crop.size)
        with crop.resize(size, Image.Resampling.BICUBIC) as resized:
            result = Image.new('RGB', (256, 256), (255, 255, 255))
            result.paste(resized, ((256-size[0])//2, (256-size[1])//2))
    metadata = {'policy_version': ROI_POLICY_VERSION, 'policy_sha256': ROI_POLICY_SHA256,
                'source_sha256': decoded.raw_sha256, 'box': box, 'crop_box': bounds,
                'crop_pixel_sha256': crop_sha, 'input_pixel_sha256': pixel_sha256(result)}
    return result, metadata


def gallery_compatible(record):
    """Only two current, source-bound ROI registrations enter the live Gallery."""
    if not isinstance(record, dict) or record.get('compatible_model') is False:
        return False
    images = record.get('image_metadata')
    if images is None and isinstance(record.get('image_meta_json'), str):
        try:
            images = json.loads(record['image_meta_json'])
        except (ValueError, TypeError):
            return False
    if not isinstance(images, list) or len(images) != 2:
        return False
    for image in images:
        if not isinstance(image, dict) or not isinstance(image.get('roi'), dict):
            return False
        roi = image['roi']
        if (roi.get('policy_version') != ROI_POLICY_VERSION
                or roi.get('policy_sha256') != ROI_POLICY_SHA256
                or roi.get('source_sha256') != image.get('raw_sha256')
                or any(not isinstance(roi.get(key), str) or not _SHA.fullmatch(roi[key])
                       for key in ('source_sha256', 'crop_pixel_sha256', 'input_pixel_sha256'))):
            return False
    return True


def suggest_rois(decoded, detector):
    """Return upright preview and all detector proposals; never auto-select one."""
    if not isinstance(decoded, DecodedImage) or decoded.image.mode != 'RGB':
        raise ImageValidationError('ROI proposals need validated RGB', code='invalid_roi')
    candidates = []
    for detection in detector.detect(decoded.image) if detector is not None else ():
        try:
            box = _box(list(detection.xyxy), decoded.width, decoded.height)
        except ImageValidationError:
            continue
        candidates.append({'box': box, 'confidence': float(detection.confidence)})
    with decoded.image.copy() as preview:
        preview.thumbnail((1024, 1024), Image.Resampling.BICUBIC)
        buffer = io.BytesIO()
        preview.save(buffer, format='JPEG', quality=85)
    return {'source_sha256': decoded.raw_sha256, 'width': decoded.width,
            'height': decoded.height,
            'preview': 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii'),
            'candidates': candidates, 'detection_available': detector is not None,
            'manual_selection_required': True, 'roi_policy_version': ROI_POLICY_VERSION,
            'roi_policy_sha256': ROI_POLICY_SHA256}
