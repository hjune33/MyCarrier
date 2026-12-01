"""Automatic box selection around the unchanged, source-bound ROI policy.

Use one unambiguous detector result. Never substitute the whole image, choose
between different suitcases, or consult a Re-ID similarity/identity label.
"""
import math

from .images import ImageValidationError
from .model import ModelUnavailableError
from .roi import prepare_roi

AUTO_ROI_VERSION = 'single-suitcase-auto-v1'


def prepare_automatic_roi(decoded, detector):
    if detector is None:
        raise ModelUnavailableError('Automatic suitcase detection is unavailable')
    detections = list(detector.detect(decoded.image))
    if not detections:
        raise ImageValidationError('캐리어 전체가 잘 보이는 다른 사진을 선택해주세요.', code='auto_roi_not_found')
    if len(detections) != 1:
        raise ImageValidationError('캐리어가 하나만 보이는 사진을 선택해주세요.', code='auto_roi_ambiguous')
    detection = detections[0]
    confidence = float(detection.confidence)
    if not math.isfinite(confidence) or not .25 <= confidence <= 1:
        raise ImageValidationError('캐리어 전체가 선명하게 보이는 사진을 선택해주세요.', code='auto_roi_not_found')
    spec = {'source_sha256': decoded.raw_sha256, 'box': list(detection.xyxy)}
    try:
        crop, metadata = prepare_roi(decoded, spec)
    except ImageValidationError as exc:
        raise ImageValidationError('캐리어 전체가 잘 보이도록 다시 촬영해주세요.', code='auto_roi_invalid_box') from exc
    return crop, {
        'roi': spec,
        'roi_metadata': metadata,
        'region_source': 'detector',
        'auto_roi_policy_version': AUTO_ROI_VERSION,
        'manual_selection_required': False,
        'source_sha256': decoded.raw_sha256,
    }
