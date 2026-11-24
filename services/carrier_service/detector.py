"""Offline, hash-pinned YOLO11n adapter for individual upright RGB images.

The detector is loaded once and is called through the shared inference worker.
No download, training, CPU model fallback or media output is permitted here.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from .images import DEFAULT_LIMITS, ImageValidationError
from .model import ModelUnavailableError, ModelResourceError

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from video_reid.detection import SUITCASE_CLASS_ID, filter_suitcase_detections

DETECTOR_SHA256 = '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
DETECTOR_RELATIVE_PATH = 'carrier-runs/phase12-video-2026-11-19/models/yolo11n.pt'
_VERSIONS = {'torch': '2.8.0', 'torchvision': '0.23.0', 'ultralytics': '8.4.215'}


def _sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class YoloDetector:
    def __init__(self, repository_root=ROOT):
        self._root = Path(repository_root).resolve()
        self._weights = self._root / DETECTOR_RELATIVE_PATH
        if (self._weights.is_symlink() or not self._weights.is_file()
                or _sha(self._weights) != DETECTOR_SHA256):
            raise ModelUnavailableError('Pinned local YOLO weights are missing or changed')
        for package, version in _VERSIONS.items():
            try:
                actual = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError as exc:
                raise ModelUnavailableError('YOLO runtime dependency is missing: ' + package) from exc
            if actual != version:
                raise ModelUnavailableError('YOLO runtime dependency differs: ' + package)
        try:
            self._runtime = self._load()
        except ModelUnavailableError:
            raise
        except (ImportError, OSError, RuntimeError) as exc:
            raise ModelUnavailableError('YOLO initialization failed on the explicit local runtime') from exc
        self._assert_device()

    def _load(self):
        # Apply offline controls before importing Ultralytics. Its configuration
        # files stay in the explicitly local service-data directory.
        os.environ['YOLO_OFFLINE'] = 'true'
        os.environ['YOLO_AUTOINSTALL'] = 'false'
        os.environ.setdefault('YOLO_CONFIG_DIR', str(self._root / 'service-data/live-demo/yolo-config'))
        import torch
        if not torch.backends.mps.is_available():
            raise ModelUnavailableError('YOLO needs local MPS; CPU fallback is disabled')
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') not in ('', '0'):
            raise ModelUnavailableError('Disable MPS fallback before live inference')
        watermark = os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO')
        if watermark is not None:
            try:
                number = float(watermark)
            except ValueError as exc:
                raise ModelUnavailableError('Invalid MPS watermark') from exc
            if not math.isfinite(number) or number <= 0:
                raise ModelUnavailableError('MPS watermark must not be disabled')
        from ultralytics import YOLO, settings
        settings.update({'sync': False})
        detector = YOLO(str(self._weights), task='detect')
        if detector.names.get(SUITCASE_CLASS_ID) != 'suitcase':
            raise ModelUnavailableError('Expected the COCO suitcase class 28')
        detector.to('mps')
        detector.model.eval().requires_grad_(False)
        return {'torch': torch, 'detector': detector}

    def _assert_device(self):
        parameters = list(self._runtime['detector'].model.parameters())
        if (not parameters or any(p.device.type != 'mps' or p.requires_grad for p in parameters)
                or self._runtime['detector'].model.training):
            raise ModelUnavailableError('YOLO must remain frozen on MPS in eval mode')

    @property
    def metadata(self):
        return {'detector': 'yolo11n-coco', 'weights_sha256': DETECTOR_SHA256,
                'class_id': SUITCASE_CLASS_ID, 'device': 'mps', 'cpu_fallback': False,
                'imgsz': 960, 'confidence_threshold': .25, 'versions': dict(_VERSIONS)}

    def detect(self, image):
        if (not isinstance(image, Image.Image) or image.mode != 'RGB'
                or min(image.size) < DEFAULT_LIMITS.min_edge
                or max(image.size) > DEFAULT_LIMITS.max_edge
                or image.width * image.height > DEFAULT_LIMITS.max_pixels):
            raise ImageValidationError('Detector needs a bounded upright RGB image')
        self._assert_device()
        runtime = self._runtime
        torch = runtime['torch']
        source = np.asarray(image, dtype=np.uint8)[:, :, ::-1].copy()
        try:
            torch.mps.synchronize()
            with torch.inference_mode():
                predictions = runtime['detector'].predict(source=source,
                    classes=[SUITCASE_CLASS_ID], conf=.25, imgsz=960, device='mps',
                    quantize=32, iou=.7, max_det=100, agnostic_nms=False,
                    augment=False, verbose=False, save=False, save_crop=False,
                    save_txt=False, stream=False)
            torch.mps.synchronize()
        except RuntimeError as exc:
            if 'out of memory' in str(exc).lower():
                raise ModelResourceError('Local YOLO inference exceeded available memory') from exc
            raise ModelUnavailableError('YOLO inference failed; no fallback was performed') from exc
        self._assert_device()
        if not isinstance(predictions, (list, tuple)) or len(predictions) != 1:
            raise ModelUnavailableError('Detector returned an invalid frame result')
        boxes = predictions[0].boxes
        if boxes is None:
            return []
        accepted, _rejected = filter_suitcase_detections(
            boxes.xyxy.detach().cpu().numpy().tolist(), boxes.conf.detach().cpu().numpy().tolist(),
            boxes.cls.detach().cpu().numpy().tolist(), width=image.width, height=image.height, conf=.25)
        return accepted

    def verify_unchanged(self):
        self._assert_device()
        if _sha(self._weights) != DETECTOR_SHA256:
            raise ModelUnavailableError('YOLO checkpoint bytes changed')
        return {'weights_sha256': DETECTOR_SHA256, 'checkpoint_unchanged': True}
