"""Synthetic upload fixtures only; no research/evaluation photograph is read."""
import hashlib
import io
from pathlib import Path
import sys

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carrier_service.images import (DecodedImage, ImageLimits, ImageValidationError,
                                    decode_image, validate_registration_pair)


def encoded(image=None, *, format='PNG', **kwargs):
    image=image or Image.new('RGB',(64,48),(30,80,120))
    stream=io.BytesIO();image.save(stream,format=format,**kwargs)
    return stream.getvalue()


def test_rgb_decode_metadata_context_and_original_bytes_preserved():
    raw=encoded();before=bytes(raw)
    with decode_image(raw) as result:
        assert result.image.mode=='RGB' and result.image.size==(64,48)
        assert result.raw_sha256==hashlib.sha256(raw).hexdigest()
        assert result.original_format=='PNG' and result.byte_count==len(raw)
        assert result.image.getpixel((0,0))==(30,80,120)
        assert result.metadata()['pixel_sha256']==result.pixel_sha256
        assert result.decode_ms>=0
    with pytest.raises(ValueError):result.image.getpixel((0,0))
    assert raw==before


def test_exif_orientation_reuses_canonical_representative_rule():
    exif=Image.Exif();exif[274]=6
    raw=encoded(Image.new('RGB',(64,32),'red'),format='JPEG',exif=exif)
    with decode_image(raw) as result:
        assert result.image.size==(32,64)
        assert (result.width,result.height)==(32,64)
        assert result.image.info=={} and len(result.image.getexif())==0


def test_alpha_is_composited_on_white_without_reencoding_source():
    raw=encoded(Image.new('RGBA',(64,48),(0,0,0,0)))
    with decode_image(raw) as result:
        assert result.image.getpixel((0,0))==(255,255,255)
        assert result.image.mode=='RGB'


@pytest.mark.parametrize('raw',[b'',b'not a picture',b'\x89PNG\r\n\x1a\n',None,'path.jpg'])
def test_empty_invalid_and_nonbytes_inputs_rejected(raw):
    with pytest.raises(ImageValidationError):decode_image(raw)


def test_upload_byte_limit_checked_before_decoder():
    with pytest.raises(ImageValidationError,match='byte limit') as error:
        decode_image(b'x'*101,limits=ImageLimits(max_bytes=100))
    assert error.value.code=='image_too_large'


@pytest.mark.parametrize('size',[(31,64),(64,31),(65,48),(64,49)])
def test_dimensions_and_pixel_limit_rejected(size):
    with pytest.raises(ImageValidationError) as error:
        decode_image(encoded(Image.new('RGB',size)),limits=ImageLimits(max_edge=64,max_pixels=64*48))
    assert error.value.code=='image_dimensions'


def test_decompression_warning_is_an_error(monkeypatch):
    monkeypatch.setattr(Image,'MAX_IMAGE_PIXELS',2000)
    with pytest.raises(ImageValidationError):decode_image(encoded())


def test_unsupported_format_and_multiframe_rejected():
    with pytest.raises(ImageValidationError) as error:
        decode_image(encoded(format='GIF'))
    assert error.value.code=='unsupported_image_format'
    stream=io.BytesIO()
    Image.new('RGB',(64,48),'red').save(stream,format='PNG',save_all=True,
        append_images=[Image.new('RGB',(64,48),'blue')],duration=100)
    with pytest.raises(ImageValidationError) as error:decode_image(stream.getvalue())
    assert error.value.code=='multiframe_image'


def test_truncated_supported_image_does_not_bypass_integrity_check():
    with pytest.raises(ImageValidationError):decode_image(encoded()[:-20])


def test_protected_raw_and_reencoded_pixels_blocked():
    raw=encoded()
    with pytest.raises(ImageValidationError) as error:
        decode_image(raw,forbidden_raw_sha256={hashlib.sha256(raw).hexdigest()})
    assert error.value.code=='protected_image'
    with decode_image(raw) as result:digest=result.pixel_sha256
    other=encoded(compress_level=0)
    assert other!=raw
    with pytest.raises(ImageValidationError) as error:
        decode_image(other,forbidden_pixel_sha256={digest})
    assert error.value.code=='protected_image'


def test_pair_requires_confirmation_and_distinct_pixels_not_just_distinct_bytes():
    with decode_image(encoded()) as a,decode_image(encoded(compress_level=0)) as b:
        with pytest.raises(ImageValidationError,match='Confirm'):
            validate_registration_pair([a,b],different_angles_confirmed=False)
        with pytest.raises(ImageValidationError,match='distinct'):
            validate_registration_pair([a,b],different_angles_confirmed=True)
    with decode_image(encoded()) as a,decode_image(encoded(Image.new('RGB',(64,48),'green'))) as b:
        result=validate_registration_pair([a,b],different_angles_confirmed=True)
        assert result=={'different_angles_confirmed':True,'camera_angle_automatically_verified':False,
                        'distinct_raw_and_pixel_hashes':True}


@pytest.mark.parametrize('count',[0,1,3])
def test_pair_count_rejected(count):
    with decode_image(encoded()) as image:
        with pytest.raises(ImageValidationError) as error:
            validate_registration_pair([image]*count,different_angles_confirmed=True)
        assert error.value.code=='two_photos_required'


@pytest.mark.parametrize('value',[1,'true',None])
def test_truthy_confirmation_is_not_explicit_confirmation(value):
    with decode_image(encoded()) as a,decode_image(encoded(Image.new('RGB',(64,48),'green'))) as b:
        with pytest.raises(ImageValidationError):validate_registration_pair([a,b],different_angles_confirmed=value)


@pytest.mark.parametrize('kwargs',[{'max_bytes':True},{'min_edge':0},{'max_pixels':1.5},
                                  {'min_edge':100,'max_edge':64}])
def test_limits_are_finite_positive_integers(kwargs):
    with pytest.raises(ValueError):ImageLimits(**kwargs)
