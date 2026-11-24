"""Synthetic ROI geometry/provenance tests; no detector or model inference."""
import base64
import copy
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carrier_service.images import decode_image, ImageValidationError, pixel_sha256
from carrier_service.roi import (ROI_POLICY, ROI_POLICY_SHA256, ROI_POLICY_VERSION,
                                  prepare_roi, gallery_compatible, suggest_rois)
from video_reid.detection import Detection


def raw(size=(200, 400), color=(220, 30, 15), exif=None):
    with Image.new('RGB', size, color) as image:
        stream = io.BytesIO()
        image.save(stream, format='PNG', **({'exif': exif} if exif else {}))
        return stream.getvalue()


@pytest.mark.parametrize('size', [(32, 1001), (1001, 32), (93, 177), (177, 93), (65, 65), (256, 256)])
def test_entire_roi_fits_unchanged_model_center_crop_for_odd_and_extreme_sizes(size):
    with decode_image(raw(size)) as decoded:
        before = decoded.image.tobytes()
        image, meta = prepare_roi(decoded, {'source_sha256': decoded.raw_sha256,
                                           'box': [0, 0, *size]})
        try:
            assert image.size == (256, 256) and image.mode == 'RGB'
            pixels = np.asarray(image)
            colored = np.any(pixels != 255, axis=2)
            ys, xs = np.nonzero(colored)
            assert xs.min() >= 16 and ys.min() >= 16
            assert xs.max() < 240 and ys.max() < 240
            assert max(xs.max()-xs.min()+1, ys.max()-ys.min()+1) == 224
            assert meta['crop_box'] == [0, 0, *size]
            assert meta['input_pixel_sha256'] == pixel_sha256(image)
            assert meta['crop_pixel_sha256'] == decoded.pixel_sha256
            assert decoded.image.tobytes() == before
        finally:
            image.close()


def test_margin_floor_ceil_clip_and_source_sha_preserved():
    with decode_image(raw((101, 207))) as decoded:
        image, meta = prepare_roi(decoded, {'source_sha256': decoded.raw_sha256,
                                           'box': [1.1, 3.2, 65.2, 201.7]})
        try:
            assert meta['box'] == [1.1, 3.2, 65.2, 201.7]
            assert meta['crop_box'] == [0, 0, 69, 207]
            assert meta['source_sha256'] == decoded.raw_sha256
            assert meta['policy_sha256'] == ROI_POLICY_SHA256
            assert meta['policy_version'] == ROI_POLICY_VERSION
        finally:
            image.close()


@pytest.mark.parametrize('box', [None, [], [0, 0, 50], [False, 0, 50, 50],
    [0, 0, float('nan'), 50], [0, 0, float('inf'), 50], [-1, 0, 50, 50],
    [0, 0, 201, 50], [0, 0, 0, 50], [0, 0, 50, 401], [0, 0, 31, 50]])
def test_invalid_coordinates_never_silently_fall_back_to_full_image(box):
    with decode_image(raw()) as decoded:
        with pytest.raises(ImageValidationError):
            prepare_roi(decoded, {'source_sha256': decoded.raw_sha256, 'box': box})


def test_wrong_source_and_extra_spec_fields_rejected():
    with decode_image(raw()) as decoded:
        with pytest.raises(ImageValidationError, match='another upload'):
            prepare_roi(decoded, {'source_sha256': '0'*64, 'box': [0, 0, 100, 100]})
        for spec in [None, {}, {'box': [0, 0, 100, 100]},
                     {'source_sha256': decoded.raw_sha256, 'box': [0, 0, 100, 100], 'trusted': True}]:
            with pytest.raises(ImageValidationError):
                prepare_roi(decoded, spec)


def test_orientation_uses_decoded_upright_dimensions_not_encoded_dimensions():
    exif = Image.Exif(); exif[274] = 6
    with decode_image(raw((100, 200), exif=exif)) as decoded:
        assert decoded.image.size == (200, 100)
        image, meta = prepare_roi(decoded, {'source_sha256': decoded.raw_sha256,
                                           'box': [120, 10, 190, 90]})
        image.close()
        assert meta['crop_box'] == [116, 6, 194, 94]
        with pytest.raises(ImageValidationError):
            prepare_roi(decoded, {'source_sha256': decoded.raw_sha256, 'box': [10, 120, 90, 190]})


def test_identical_rgb_roi_has_identical_composed_input_on_repeated_paths():
    with decode_image(raw((257, 513))) as decoded:
        spec = {'source_sha256': decoded.raw_sha256, 'box': [13, 31, 211, 487]}
        first, a = prepare_roi(decoded, spec)
        second, b = prepare_roi(decoded, json.loads(json.dumps(spec)))
        try:
            assert a == b and first.tobytes() == second.tobytes()
        finally:
            first.close(); second.close()


def test_gallery_requires_both_current_source_bound_roi_images():
    images = []
    for color in [(210, 20, 10), (200, 30, 25)]:
        with decode_image(raw(color=color)) as decoded:
            image, meta = prepare_roi(decoded, {'source_sha256': decoded.raw_sha256, 'box': [0, 0, 200, 400]})
            image.close()
            images.append({**decoded.metadata(), 'roi': meta})
    record = {'compatible_model': True, 'image_metadata': images}
    assert gallery_compatible(record)
    assert gallery_compatible({'image_meta_json': json.dumps(images)})
    for mutation in ['no_roi', 'old_policy', 'source', 'missing_sha', 'incompatible_model']:
        bad = copy.deepcopy(record)
        if mutation == 'no_roi': bad['image_metadata'][0].pop('roi')
        elif mutation == 'old_policy': bad['image_metadata'][0]['roi']['policy_sha256'] = '0'*64
        elif mutation == 'source': bad['image_metadata'][0]['roi']['source_sha256'] = '0'*64
        elif mutation == 'missing_sha': bad['image_metadata'][0]['roi'].pop('crop_pixel_sha256')
        else: bad['compatible_model'] = False
        assert not gallery_compatible(bad)
    for record in [None, {}, {'image_metadata': images[:1]}, {'image_meta_json': 'broken'}]:
        assert not gallery_compatible(record)


def test_proposals_show_all_candidates_in_upright_original_coordinates():
    class Detector:
        def detect(self, image):
            assert image.mode == 'RGB' and image.size == (200, 400)
            return [Detection((10, 20, 100, 200), .8), Detection((110, 50, 190, 300), .7),
                    Detection((0, 0, 10, 10), .9)]
    with decode_image(raw()) as decoded:
        output = suggest_rois(decoded, Detector())
        assert output['width'] == 200 and output['height'] == 400
        assert output['source_sha256'] == decoded.raw_sha256
        assert len(output['candidates']) == 2 and 'selected' not in output
        with Image.open(io.BytesIO(base64.b64decode(output['preview'].split(',', 1)[1]))) as preview:
            assert preview.mode == 'RGB' and preview.size == (200, 400)
            assert not preview.getexif()


def test_missing_detector_still_provides_manual_preview_without_invented_boxes():
    with decode_image(raw()) as decoded:
        output = suggest_rois(decoded, None)
        assert output['candidates'] == []
        assert output['detection_available'] is False
        assert output['manual_selection_required'] is True
        assert output['preview'].startswith('data:image/jpeg;base64,')
