"""Additive five-view registration contract; frozen ROI/model policy unchanged."""
import json
import re

from carrier_service.roi import ROI_POLICY_SHA256, ROI_POLICY_VERSION
from carrier_service.roi import gallery_compatible as pair_gallery_compatible

VIEWS = ('front', 'side', 'back', 'top', 'bottom')
GUIDED_VERSION = 'guided-five-v1'
PHOTO_VERSION = 'photo-five-v1'
_SHA = re.compile(r'[0-9a-f]{64}\Z')


def guided_images(images):
    return (isinstance(images, (list, tuple)) and len(images) == 5
            and [item.get('view') for item in images if isinstance(item, dict)] == list(VIEWS)
            and images[0].get('registration_policy') in (GUIDED_VERSION, PHOTO_VERSION)
            and all(item.get('registration_policy') == images[0]['registration_policy'] for item in images))


def gallery_compatible(record):
    if pair_gallery_compatible(record):
        return True
    if not isinstance(record, dict) or record.get('compatible_model') is False:
        return False
    images = record.get('image_metadata')
    if images is None and isinstance(record.get('image_meta_json'), str):
        try:
            images = json.loads(record['image_meta_json'])
        except (TypeError, ValueError):
            return False
    if not guided_images(images):
        return False
    for item in images:
        roi = item.get('roi')
        if (not isinstance(roi, dict) or roi.get('policy_version') != ROI_POLICY_VERSION
                or roi.get('policy_sha256') != ROI_POLICY_SHA256
                or roi.get('source_sha256') != item.get('raw_sha256')
                or any(not isinstance(roi.get(key), str) or not _SHA.fullmatch(roi[key])
                       for key in ('source_sha256', 'crop_pixel_sha256', 'input_pixel_sha256'))):
            return False
    return all(len({item[key] for item in images}) == 5 for key in ('raw_sha256', 'pixel_sha256'))
