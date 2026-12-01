"""Standalone fixed Last2 DINOv2 carrier embeddings, without research imports.

Load only the local, SHA-pinned weights shipped beside this file. This module
does not download weights, train, select thresholds, search a Gallery, or emit
probabilities. ``embed`` returns a fresh float32 unit vector of length 128.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import threading

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel


CHECKPOINT_SHA256 = '97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973'
BACKBONE_WEIGHTS_SHA256 = 'd73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841'
BACKBONE_CONFIG_SHA256 = 'f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70'
MODEL_STATE_SHA256 = 'e36719f95d8ea80207e377f568510fe2ddf44a66bcbd824aa8c55897976430d0'
REVISION = 'f9e44c814b77203eaa57a6bdbbd535f21ede1415'
EMBEDDING_DIM = 128
MAX_IMAGE_BYTES = 12 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = frozenset({'JPEG', 'PNG', 'WEBP', 'HEIF', 'HEIC', 'AVIF'})
RUNTIME_VERSIONS = {'torch': '2.8.0', 'transformers': '4.57.1', 'numpy': '2.3.5',
                    'Pillow': '12.3.0', 'pillow-heif': '1.8.1', 'safetensors': '0.8.0'}
PREPROCESSING = {'version': 'legacy-dinov2-resize256-centercrop224-imagenet-v1',
    'resize_short_edge': 256, 'resize_rounding': 'python_round', 'resample': 'PIL_BICUBIC',
    'center_crop': [224, 224], 'input_mode': 'RGB', 'scale': 'divide_by_255',
    'mean': [.485, .456, .406], 'std': [.229, .224, .225], 'augmentation': False}
MODEL_SPEC = {'family': 'last2', 'seed': 42, 'epoch': 3,
    'backbone_id': 'facebook/dinov2-base', 'backbone_revision': REVISION,
    'head': {'architecture': 'linear', 'input_dim': 768, 'output_dim': 128}}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate config key: ' + key)
            result[key] = value
        return result
    def reject(value):
        raise ValueError('Nonfinite config number: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique,
                      parse_constant=reject)


def _validate_config(value):
    expected = {'schema_version': 'mycarrier-carrier-embedder-v1', 'embedding_dimension': EMBEDDING_DIM,
        'checkpoint_sha256': CHECKPOINT_SHA256, 'backbone_weights_sha256': BACKBONE_WEIGHTS_SHA256,
        'backbone_config_sha256': BACKBONE_CONFIG_SHA256, 'model_state_sha256': MODEL_STATE_SHA256,
        'model': MODEL_SPEC, 'preprocessing': PREPROCESSING, 'runtime_versions': RUNTIME_VERSIONS,
        'dtype': 'float32', 'attention_implementation': 'eager', 'weights_location': 'weights',
        'training_or_threshold_tuning': False}
    if not isinstance(value, dict) or any(value.get(k) != v for k, v in expected.items()):
        raise ValueError('Deployment config differs from the fixed Last2 model/preprocessing/runtime pins')
    if (type(value['embedding_dimension']) is not int
            or type(value['model']['seed']) is not int or type(value['model']['epoch']) is not int
            or value['training_or_threshold_tuning'] is not False):
        raise ValueError('Invalid fixed deployment configuration types')


def _runtime_versions():
    found = {}
    for name, expected in RUNTIME_VERSIONS.items():
        actual = importlib.metadata.version(name)
        # CUDA wheels may carry e.g. 2.8.0+cu128. Match the pinned public
        # release and record the full build, without silently changing devices.
        compared = actual.split('+', 1)[0] if name == 'torch' else actual
        if compared != expected:
            raise RuntimeError(f'Runtime mismatch for {name}: need {expected}, found {actual}')
        found[name] = actual
    return found


def _choose_device(requested):
    if requested == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda:0')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    try:
        device = torch.device(requested)
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError('Device must be auto, cpu, mps, cuda, or an available cuda index') from exc
    if device.type == 'cuda':
        if (not torch.cuda.is_available()
                or (device.index is not None and device.index >= torch.cuda.device_count())):
            raise RuntimeError('Requested CUDA device is unavailable')
    elif device.type == 'mps':
        if (device.index not in (None, 0) or not hasattr(torch.backends, 'mps')
                or not torch.backends.mps.is_available()):
            raise RuntimeError('Requested MPS device is unavailable')
    elif device.type != 'cpu' or device.index not in (None, 0):
        raise ValueError('Unsupported inference device')
    return device


def _device_policy(device):
    if device.type != 'mps':
        return
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '0':
        raise RuntimeError('Disable MPS CPU fallback before loading this model')
    watermark = os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO')
    if watermark is not None:
        try:
            value = float(watermark)
        except ValueError as exc:
            raise RuntimeError('Invalid MPS watermark') from exc
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError('MPS watermark must not be disabled')


def _validate_backbone(config):
    expected = {'model_type': 'dinov2', 'hidden_size': 768, 'num_hidden_layers': 12,
                'num_attention_heads': 12, 'patch_size': 14}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError('Expected DINOv2-base ViT-B/14 architecture')


class _ProjectionHead(nn.Module):
    def __init__(self):
        super().__init__()
        # Keep names identical to the original checkpoint: head.layers.*.
        self.layers = nn.Linear(768, EMBEDDING_DIM)

    def forward(self, normalized_cls):
        return F.normalize(self.layers(normalized_cls), p=2, dim=1)


def _layer_output(layer, hidden):
    result = layer(hidden)
    return result[0] if isinstance(result, tuple) else result


class _CarrierNetwork(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.head = _ProjectionHead()
        # The source checkpoint stores only these adapted leaves; marking them
        # before restoration also reproduces its frozen-prefix fingerprint.
        for block in self.backbone.encoder.layer[-2:]:
            block.requires_grad_(True)
        self.backbone.layernorm.requires_grad_(True)

    def forward(self, pixel_values):
        hidden = self.backbone.embeddings(pixel_values)
        for layer in self.backbone.encoder.layer:
            hidden = _layer_output(layer, hidden)
        cls = self.backbone.layernorm(hidden)[:, 0]
        return self.head(F.normalize(cls, p=2, dim=1))


def _state_digest(model, *, frozen_only=False):
    values = {name: value for name, value in model.named_parameters()
              if not frozen_only or not value.requires_grad}
    values.update(dict(model.named_buffers()))
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _restore_checkpoint(network, checkpoint):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    configuration = payload.get('configuration', {})
    if (payload.get('schema') != 'mycarrier-image-training-v1' or payload.get('epoch') != 3
            or configuration.get('mode') != 'last2' or configuration.get('output_dim') != EMBEDDING_DIM
            or configuration.get('head_input') != 'normalized_cls'):
        raise ValueError('Expected the fixed Last2 epoch3 checkpoint structure')
    _validate_backbone(configuration.get('backbone', {}))
    parameters = {name: value for name, value in network.named_parameters() if value.requires_grad}
    leaves = payload.get('trainable')
    if not isinstance(leaves, dict) or set(leaves) != set(parameters):
        raise ValueError('Checkpoint adapted parameter names differ from the standalone model')
    if payload.get('frozen_sha256') != _state_digest(network, frozen_only=True):
        raise ValueError('Frozen DINOv2 prefix differs from the checkpoint')
    with torch.no_grad():
        for name, value in leaves.items():
            target = parameters[name]
            if (not isinstance(value, torch.Tensor) or value.shape != target.shape
                    or value.dtype != target.dtype or not torch.isfinite(value).all()):
                raise ValueError('Invalid adapted checkpoint tensor: ' + name)
            target.copy_(value)
    # Deliberately do not compare saved research filesystem paths, load optimizer
    # state, restore training RNG, or import any research repository module.


def _to_rgb(image):
    if getattr(image, 'n_frames', 1) != 1:
        raise ValueError('Only a single still-image frame is supported')
    if min(image.size) < 32 or image.width * image.height > 25_000_000 or max(image.size) > 8192:
        raise ValueError('Invalid or oversized image dimensions')
    oriented = ImageOps.exif_transpose(image)
    try:
        if 'A' in oriented.getbands() or 'transparency' in oriented.info:
            rgba = oriented.convert('RGBA')
            background = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
            try:
                result = Image.alpha_composite(background, rgba).convert('RGB')
            finally:
                rgba.close(); background.close()
        else:
            result = oriented.convert('RGB')
        result.load()
        result.info.clear()
        result.getexif().clear()
        return result
    finally:
        if oriented is not image:
            oriented.close()


def _preprocess_rgb(image):
    width, height = image.size
    scale = 256 / min(width, height)
    resized = image.resize((round(width * scale), round(height * scale)), Image.Resampling.BICUBIC)
    try:
        left, top = (resized.width - 224) // 2, (resized.height - 224) // 2
        crop = resized.crop((left, top, left + 224, top + 224))
        try:
            mean = np.array(PREPROCESSING['mean'], dtype=np.float32)
            std = np.array(PREPROCESSING['std'], dtype=np.float32)
            pixels = (np.asarray(crop, dtype=np.float32) / 255 - mean) / std
            # Match the original processor's NCHW stack allocation as well as
            # pixel values; an unsqueezed CHW view has different strides.
            return torch.stack([torch.from_numpy(pixels).permute(2, 0, 1)])
        finally:
            crop.close()
    finally:
        resized.close()


class CarrierEmbedder:
    """Portable offline fixed-model embedding extractor, one image per call."""
    def __init__(self, model_dir=None, device='auto'):
        self._root = Path(model_dir).expanduser().resolve() if model_dir is not None else Path(__file__).resolve().parent
        config_path = self._root / 'config.json'
        if not config_path.is_file():
            raise FileNotFoundError('Deployment config.json is missing from model_dir')
        self._config = _json(config_path)
        _validate_config(self._config)
        self._versions = _runtime_versions()
        self._device = _choose_device(device)
        _device_policy(self._device)
        self._files = {
            self._root / 'weights/epoch-003.pt': CHECKPOINT_SHA256,
            self._root / 'weights/dinov2-base/model.safetensors': BACKBONE_WEIGHTS_SHA256,
            self._root / 'weights/dinov2-base/config.json': BACKBONE_CONFIG_SHA256}
        for path, digest in self._files.items():
            if not path.is_file():
                raise FileNotFoundError('Local model artifact is missing: ' + str(path.relative_to(self._root)))
            if _sha256(path) != digest:
                raise ValueError('Local model artifact SHA mismatch: ' + str(path.relative_to(self._root)))
        base_dir = self._root / 'weights/dinov2-base'
        _validate_backbone(_json(base_dir / 'config.json'))
        torch.set_num_threads(4)
        backbone, loading = AutoModel.from_pretrained(str(base_dir), local_files_only=True,
            use_safetensors=True, trust_remote_code=False, attn_implementation='eager',
            torch_dtype=torch.float32, output_loading_info=True)
        if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise ValueError('Local pretrained DINOv2 weights did not load completely')
        _validate_backbone(backbone.config.to_dict())
        network = _CarrierNetwork(backbone)
        _restore_checkpoint(network, self._root / 'weights/epoch-003.pt')
        network.requires_grad_(False).eval()
        state = _state_digest(network)
        if state != MODEL_STATE_SHA256:
            raise ValueError('Restored standalone model state differs from the fixed service model')
        self._network = network.to(self._device).eval()
        self._lock = threading.Lock()
        self._assert_frozen()

    @property
    def device(self):
        return str(self._device)

    @property
    def metadata(self):
        return {'model_version': 'last2-seed42-epoch3-' + CHECKPOINT_SHA256[:16],
            'model_state_sha256': MODEL_STATE_SHA256, 'checkpoint_sha256': CHECKPOINT_SHA256,
            'backbone_weights_sha256': BACKBONE_WEIGHTS_SHA256,
            'backbone_config_sha256': BACKBONE_CONFIG_SHA256, 'embedding_dimension': EMBEDDING_DIM,
            'device': self.device, 'dtype': 'float32', 'attention_implementation': 'eager',
            'preprocessing': copy.deepcopy(PREPROCESSING), 'runtime_versions': dict(self._versions),
            'scope': 'embedding_only_no_probability_or_threshold', 'network_downloads': False,
            'automatic_device_failure_fallback': False}

    def _assert_frozen(self):
        if (any(value.requires_grad or value.grad is not None for value in self._network.parameters())
                or any(module.training for module in self._network.modules())):
            raise RuntimeError('Model must remain fully frozen and in evaluation mode')

    def embed(self, image):
        """Embed a local image path or PIL image; caller's PIL image stays open."""
        # Register the installed HEIF/AVIF decoder locally, without any download.
        import pillow_heif
        pillow_heif.register_heif_opener()
        if isinstance(image, (str, os.PathLike)):
            path = Path(image).expanduser()
            if not path.is_file():
                raise FileNotFoundError('Image path is not a regular local file')
            if not 0 < path.stat().st_size <= MAX_IMAGE_BYTES:
                raise ValueError('Image path exceeds the 12 MiB file-size limit or is empty')
            with Image.open(path) as source:
                if source.format not in ALLOWED_IMAGE_FORMATS:
                    raise ValueError('Unsupported still-image format')
                if getattr(source, 'n_frames', 1) != 1:
                    raise ValueError('Only a single still-image frame is supported')
                if (min(source.size) < 32 or source.width * source.height > 25_000_000
                        or max(source.size) > 8192):
                    raise ValueError('Invalid or oversized image dimensions')
                source.verify()
            with Image.open(path) as source:
                rgb = _to_rgb(source)
        elif isinstance(image, Image.Image):
            rgb = _to_rgb(image)
        else:
            raise TypeError('embed expects a local image path or a PIL image')
        try:
            tensor = _preprocess_rgb(rgb)
        finally:
            rgb.close()
        with self._lock:
            self._assert_frozen()
            with torch.inference_mode():
                # Preserve the Phase11 outer normalization in addition to the
                # projection Head's normalization, including floating behavior.
                values = F.normalize(self._network(tensor.to(self._device)), p=2, dim=1)
                result = values[0].detach().cpu().numpy().copy()
            if (result.shape != (EMBEDDING_DIM,) or result.dtype != np.float32
                    or not np.isfinite(result).all()
                    or not np.isclose(np.linalg.norm(result.astype(np.float64)), 1., atol=2e-5, rtol=0)):
                raise RuntimeError('Model did not return a finite float32 128D unit embedding')
            return result

    def verify_integrity(self):
        """Check frozen parameters and local files without another inference."""
        with self._lock:
            self._assert_frozen()
            current = _state_digest(self._network)
            if current != MODEL_STATE_SHA256:
                raise RuntimeError('Frozen model state changed')
            if any(_sha256(path) != digest for path, digest in self._files.items()):
                raise RuntimeError('Local model artifact changed after initialization')
            return {'model_state_unchanged': True, 'model_state_sha256': current,
                    'checkpoint_sha256': CHECKPOINT_SHA256, 'local_artifacts_verified': True}
