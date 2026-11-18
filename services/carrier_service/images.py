"""Bounded upload decoding with the research RGB/pixel identity rules.

This module reads bytes only. It never writes images or infers a physical ID,
camera angle, source independence, or consent from an uploaded photograph.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import sys
import time
import warnings

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dinov2-carrier-baseline'))
from v2_data import _rgb, pixel_sha256


class ImageValidationError(ValueError):
    def __init__(self, message: str, *, code: str = 'invalid_image'):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ImageLimits:
    max_bytes: int = 12 * 1024 * 1024
    max_pixels: int = 25_000_000
    max_edge: int = 8192
    min_edge: int = 32

    def __post_init__(self):
        if (any(type(v) is not int or v < 1 for v in
                (self.max_bytes, self.max_pixels, self.max_edge, self.min_edge))
                or self.min_edge > self.max_edge):
            raise ValueError('Image limits must be positive integer bounds')


DEFAULT_LIMITS = ImageLimits()
ALLOWED_FORMATS = frozenset({'JPEG', 'PNG', 'WEBP', 'HEIF', 'HEIC', 'AVIF'})


@dataclass
class DecodedImage:
    image: Image.Image
    raw_sha256: str
    pixel_sha256: str
    original_format: str
    width: int
    height: int
    byte_count: int
    decode_ms: float

    def metadata(self) -> dict:
        return {'raw_sha256': self.raw_sha256, 'pixel_sha256': self.pixel_sha256,
                'format': self.original_format, 'width': self.width, 'height': self.height,
                'bytes': self.byte_count, 'decode_ms': self.decode_ms}

    def close(self):
        self.image.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _dimensions(image: Image.Image, limits: ImageLimits):
    width, height = image.size
    if (min(width, height) < limits.min_edge or max(width, height) > limits.max_edge
            or width * height > limits.max_pixels):
        raise ImageValidationError('Image dimensions exceed supported bounds', code='image_dimensions')


def decode_image(data: bytes, *, limits: ImageLimits = DEFAULT_LIMITS,
                 forbidden_raw_sha256=(), forbidden_pixel_sha256=()) -> DecodedImage:
    """Decode a single still image; reject protected and exact repeated media.

    EXIF orientation and white alpha compositing use the unchanged v2 helper.
    No source filename or declared MIME type is trusted as a format indicator.
    """
    started = time.perf_counter()
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ImageValidationError('Expected nonempty image bytes')
    if len(data) > limits.max_bytes:
        raise ImageValidationError('Image upload exceeds byte limit', code='image_too_large')
    raw = bytes(data)
    raw_digest = hashlib.sha256(raw).hexdigest()
    if raw_digest in forbidden_raw_sha256:
        raise ImageValidationError('Protected evaluation media is not allowed', code='protected_image')
    result = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as source:
                if source.format not in ALLOWED_FORMATS:
                    raise ImageValidationError('Unsupported still-image format', code='unsupported_image_format')
                if getattr(source, 'n_frames', 1) != 1:
                    raise ImageValidationError('Animated or multiframe images are unsupported', code='multiframe_image')
                _dimensions(source, limits)
                source.verify()
            with Image.open(io.BytesIO(raw)) as source:
                source.load()
                original_format = source.format
                result = _rgb(source)
                _dimensions(result, limits)
                # The RGB working copy may later become a UI thumbnail. Strip
                # copied EXIF/text metadata without modifying source bytes/pixels.
                result.info.clear()
                result.getexif().clear()
        pixels_digest = pixel_sha256(result)
        if pixels_digest in forbidden_pixel_sha256:
            raise ImageValidationError('Protected evaluation media is not allowed', code='protected_image')
        return DecodedImage(result, raw_digest, pixels_digest, original_format,
                            result.width, result.height, len(raw),
                            (time.perf_counter() - started) * 1000)
    except ImageValidationError:
        if result is not None:
            result.close()
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError,
            Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        if result is not None:
            result.close()
        raise ImageValidationError('Image decoding or integrity check failed') from exc


def validate_registration_pair(images, *, different_angles_confirmed: bool) -> dict:
    if not isinstance(images, (list, tuple)) or len(images) != 2 or any(not isinstance(i, DecodedImage) for i in images):
        raise ImageValidationError('Registration requires exactly two valid photos', code='two_photos_required')
    if different_angles_confirmed is not True:
        raise ImageValidationError('Confirm that the photos show different angles', code='different_angles_confirmation_required')
    if (images[0].raw_sha256 == images[1].raw_sha256
            or images[0].pixel_sha256 == images[1].pixel_sha256):
        raise ImageValidationError('Use two distinct photographs', code='duplicate_registration_photos')
    return {'different_angles_confirmed': True, 'camera_angle_automatically_verified': False,
            'distinct_raw_and_pixel_hashes': True}
