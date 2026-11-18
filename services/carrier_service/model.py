"""Fixed Last2 service adapter. Local MPS only; no training or dataset access."""
from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image

from .images import DEFAULT_LIMITS, DecodedImage, decode_image

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_SHA256 = '97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973'
CONFIG_SHA256 = '2defcc0370d8d07cc5a3d7b8884c472c1351947bd679682ac8f194d4312a147e'
COMPLETED_SHA256 = 'd96614c8f05c56e7cb3bdc0e8c08b35d2b170d3e78092724d21110405770953c'
BASE_WEIGHT_SHA256 = 'd73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841'
BASE_CONFIG_SHA256 = 'f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70'
REVISION = 'f9e44c814b77203eaa57a6bdbbd535f21ede1415'
DATASET_LOCK_SHA256 = '519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3'
EMBEDDING_DIM = 128
MODEL_VERSION = 'last2-seed42-epoch3-' + CHECKPOINT_SHA256[:16]
CORE_NAMES = ('local_finetuning.py', 'image_training.py', 'head_training.py', 'retrieval_metrics.py')
RUNTIME_CODE_SHA256 = {
    'dinov2-carrier-baseline/dinov2_features.py': '0f72c751e4217f717de1f62a66e7cd380f9137dc2da3e41a69b14debefd47e80',
    'dinov2-carrier-baseline/v2_data.py': '8d3b303da28a567a33efd177ae81b59a0f507a4dffc1285bf52b88b915a62c8e',
    'scripts/verify_phase7_checkpoint.py': 'c9903e43297956f0616b4c76235e6eb5c9685bd1b0aeb09d4f7cb1530940c2e1',
}


class ModelError(RuntimeError):
    pass


class ModelUnavailableError(ModelError):
    pass


class ModelBusyError(ModelError):
    pass


class ModelResourceError(ModelError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _require_sha(path, digest):
    if path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
        raise ModelUnavailableError('Pinned model artifact is missing or changed: ' + path.name)


def verify_artifacts(repository_root=ROOT):
    """Verify local model/config bytes; never reads any research photograph."""
    root = Path(repository_root).resolve()
    run = root / 'carrier-runs/phase7-local-2026-11-18/last2-v1'
    base = root / 'datasets/phase7-model-base'
    expected = {run / 'epoch-003.pt': CHECKPOINT_SHA256, run / 'config.json': CONFIG_SHA256,
                run / 'completed.json': COMPLETED_SHA256, base / 'model.safetensors': BASE_WEIGHT_SHA256,
                base / 'config.json': BASE_CONFIG_SHA256}
    for path, digest in expected.items():
        _require_sha(path, digest)
    config = json.loads((run / 'config.json').read_text())
    completed = json.loads((run / 'completed.json').read_text())
    if (config.get('mode') != 'last2' or type(config.get('seed')) is not int or config['seed'] != 42
            or config.get('lock_sha256') != DATASET_LOCK_SHA256
            or completed.get('best_checkpoint') != 'epoch-003.pt'
            or completed.get('best_checkpoint_sha256') != CHECKPOINT_SHA256
            or set(config.get('code_sha256', {})) != set(CORE_NAMES)):
        raise ModelUnavailableError('Pinned Last2 configuration differs')
    for name, digest in config['code_sha256'].items():
        _require_sha(root / 'dinov2-carrier-baseline' / name, digest)
    for name, digest in RUNTIME_CODE_SHA256.items():
        _require_sha(root / name, digest)
    for package, version in config['versions'].items():
        if importlib.metadata.version(package) != version:
            raise ModelUnavailableError('Runtime package mismatch: ' + package)
    return config


def prototype_from_embeddings(embeddings):
    """Normalized mean of exactly two per-image unit 128D vectors."""
    values = np.asarray(embeddings)
    if (values.shape != (2, EMBEDDING_DIM) or np.iscomplexobj(values)
            or not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all()):
        raise ValueError('Expected two finite 128-dimensional embeddings')
    values = values.astype(np.float64)
    scales = np.max(np.abs(values), axis=1, keepdims=True)
    if np.any(scales == 0):
        raise ValueError('Zero image embedding')
    unit = values / scales
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    mean = unit.mean(axis=0)
    norm = np.linalg.norm(mean)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError('Two embeddings cannot form a stable prototype')
    return (mean / norm).astype(np.float32)


@dataclass(frozen=True)
class EmbeddingResult:
    vector: np.ndarray
    timings_ms: dict
    resources: dict


def _module(root, name, relative):
    module = importlib.import_module(name)
    if Path(module.__file__).resolve() != (root / relative).resolve():
        raise ModelUnavailableError('Unexpected model implementation import: ' + name)
    return module


def _restore_runtime(root, config):
    import torch
    if not torch.backends.mps.is_available():
        raise ModelUnavailableError('Local PyTorch MPS is unavailable; CPU fallback is disabled')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '0':
        raise ModelUnavailableError('MPS fallback must be disabled')
    watermark = os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO')
    if watermark is not None:
        try:
            value = float(watermark)
        except ValueError as exc:
            raise ModelUnavailableError('Invalid MPS watermark') from exc
        if not math.isfinite(value) or value <= 0:
            raise ModelUnavailableError('MPS watermark must not be disabled')
    sys.path.insert(0, str(root / 'dinov2-carrier-baseline'))
    sys.path.insert(0, str(root / 'scripts'))
    features = _module(root, 'dinov2_features', 'dinov2-carrier-baseline/dinov2_features.py')
    training = _module(root, 'image_training', 'dinov2-carrier-baseline/image_training.py')
    replay = _module(root, 'verify_phase7_checkpoint', 'scripts/verify_phase7_checkpoint.py')
    runner = _module(root, 'local_finetuning', 'dinov2-carrier-baseline/local_finetuning.py')
    artifact = features.model_artifact_metadata(root / 'datasets/phase7-model-base', REVISION)
    processor = features.Dinov2ImageProcessor()
    if artifact != config['model'] or processor.configuration != config['preprocessing']:
        raise ModelUnavailableError('Official base identity or preprocessing differs')
    torch.set_num_threads(4)
    checkpoint = root / 'carrier-runs/phase7-local-2026-11-18/last2-v1/epoch-003.pt'
    start_swap = runner.swap_bytes()
    base = features.load_frozen_model(root / 'datasets/phase7-model-base', 'cpu',
                                     revision=REVISION, local_files_only=True)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if payload.get('epoch') != 3:
        raise ModelUnavailableError('Checkpoint epoch differs')
    replay.relocate_base_provenance(base, payload['configuration'])
    model = training.ImageTrainingModel(base, mode='last2')
    training.load_checkpoint(checkpoint, model, expected_pins=config)
    model.requires_grad_(False).to('mps').eval()
    return {'torch': torch, 'model': model, 'processor': processor,
            'state_digest': training.frozen_digest, 'memory': runner.memory,
            'swap_bytes': runner.swap_bytes, 'start_swap': start_swap}


class FixedLast2Embedder:
    """One frozen model instance shared by serialized image inference requests."""
    def __init__(self, repository_root=ROOT, *, lock_timeout_seconds=5.0,
                 max_driver_gib=10.0, max_swap_growth_gib=1.0):
        for value in (lock_timeout_seconds, max_driver_gib, max_swap_growth_gib):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('Model queue/resource limits must be finite and positive')
        self._root = Path(repository_root).resolve()
        self._config = verify_artifacts(self._root)
        self._lock = threading.Lock()
        self._lock_timeout = float(lock_timeout_seconds)
        self._max_driver_bytes = int(max_driver_gib * 1024**3)
        self._max_swap_growth_bytes = int(max_swap_growth_gib * 1024**3)
        self._runtime = _restore_runtime(self._root, self._config)
        self._start_swap = self._runtime['start_swap']
        self._assert_frozen()
        self._model_state_sha256 = self._runtime['state_digest'](self._runtime['model'])
        self._check_resources()

    def _assert_frozen(self):
        model = self._runtime['model']
        if (any(p.requires_grad or p.grad is not None for p in model.parameters())
                or any(m.training for m in model.modules())):
            raise ModelUnavailableError('Service model must remain fully frozen and in eval mode')

    def _check_resources(self):
        snapshot = self._runtime['memory']('mps')
        swap = self._runtime['swap_bytes']()
        if self._start_swap is None or swap is None:
            raise ModelResourceError('Cannot measure local swap usage')
        if (snapshot['mps_driver_bytes'] > self._max_driver_bytes
                or swap - self._start_swap > self._max_swap_growth_bytes):
            raise ModelResourceError('Local inference memory limit exceeded')
        return {**snapshot, 'swap_bytes': swap, 'swap_growth_bytes': swap - self._start_swap}

    @property
    def metadata(self):
        return {'model_version': MODEL_VERSION, 'family': 'last2', 'seed': 42, 'epoch': 3,
                'checkpoint_sha256': CHECKPOINT_SHA256, 'base_weights_sha256': BASE_WEIGHT_SHA256,
                'base_config_sha256': BASE_CONFIG_SHA256, 'config_sha256': CONFIG_SHA256,
                'model_state_sha256': self._model_state_sha256,
                'preprocessing': copy.deepcopy(self._config['preprocessing']),
                'preprocessing_sha256': json_sha256(self._config['preprocessing']),
                'versions': dict(self._config['versions']), 'embedding_dimension': EMBEDDING_DIM,
                'dimension': EMBEDDING_DIM,
                'device': 'mps', 'dtype': 'float32', 'batch_size': 1,
                'scope': 'development_service_fixed_model', 'cpu_fallback': False}

    def verify_unchanged(self):
        """Explicit shutdown/checkpoint verification, not an extra model inference."""
        with self._lock:
            self._assert_frozen()
            if self._runtime['state_digest'](self._runtime['model']) != self._model_state_sha256:
                raise ModelUnavailableError('Frozen model state changed')
            verify_artifacts(self._root)
            return {'model_state_unchanged': True, 'checkpoint_sha256': CHECKPOINT_SHA256}

    def embed(self, image: Image.Image) -> EmbeddingResult:
        if (not isinstance(image, Image.Image) or image.mode != 'RGB'
                or min(image.size) < DEFAULT_LIMITS.min_edge
                or max(image.size) > DEFAULT_LIMITS.max_edge
                or image.width * image.height > DEFAULT_LIMITS.max_pixels):
            raise ValueError('Embedding requires a validated bounded RGB still image')
        started = time.perf_counter()
        if not self._lock.acquire(timeout=self._lock_timeout):
            raise ModelBusyError('Model inference queue is busy; retry later')
        entered = time.perf_counter()
        try:
            self._assert_frozen()
            self._check_resources()
            runtime = self._runtime; torch = runtime['torch']
            prep_started = time.perf_counter()
            tensor = runtime['processor']([image], return_tensors='pt')['pixel_values'].to('mps')
            torch.mps.synchronize()
            infer_started = time.perf_counter()
            with torch.inference_mode():
                values = torch.nn.functional.normalize(runtime['model'](tensor), dim=1)
                vector = values[0].detach().cpu().numpy().copy()
            torch.mps.synchronize()
            infer_finished = time.perf_counter()
            if (vector.shape != (EMBEDDING_DIM,) or vector.dtype != np.float32
                    or not np.isfinite(vector).all()
                    or not np.isclose(np.linalg.norm(vector.astype(np.float64)), 1., atol=2e-5, rtol=0)):
                raise ModelUnavailableError('Model returned an invalid normalized embedding')
            resources = self._check_resources()
            return EmbeddingResult(vector, {'queue_wait_ms': (entered - started) * 1000,
                'preprocessing_ms': (infer_started - prep_started) * 1000,
                'inference_ms': (infer_finished - infer_started) * 1000,
                'total_ms': (time.perf_counter() - started) * 1000}, resources)
        finally:
            self._lock.release()

    def embed_bytes(self, data: bytes, **decode_options):
        decoded = decode_image(data, **decode_options)
        try:
            result = self.embed(decoded.image)
        except BaseException:
            decoded.close()
            raise
        timings = {**result.timings_ms, 'decode_ms': decoded.decode_ms,
                   'total_with_decode_ms': result.timings_ms['total_ms'] + decoded.decode_ms}
        return decoded, EmbeddingResult(result.vector, timings, result.resources)
