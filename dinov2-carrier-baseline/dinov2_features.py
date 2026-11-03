"""Frozen DINOv2 CLS features with a hash-bound, immutable disk cache.

No split selection or evaluation happens here. Callers select approved manifest
rows and provide their protocol/manifest hashes through ``context_metadata``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import numpy as np
from PIL import Image


DEFAULT_MODEL = "facebook/dinov2-base"
FEATURE_DIM = 768
CACHE_SCHEMA = "carrier-dinov2-cls-cache-v1"
PREPROCESS_VERSION = "legacy-dinov2-resize256-centercrop224-imagenet-v1"
INDEX_FIELDS = ["row_index", "relative_path", "sha256", "view_pixel_sha256", "frame_index",
                "view_policy", "target_id", "source_label", "split", "role",
                "leakage_group_id", "duplicate_view_group_id"]


class FeatureCacheError(ValueError):
    """An input/cache mismatch must not become a successful inference run."""


def _json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_json(value: Any) -> str:
    return hashlib.sha256(_json(value)).hexdigest()


def _hex(value: Any, size: int) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{size}}}", value) is not None


class Dinov2ImageProcessor:
    """Exactly the existing Baseline's deterministic resize/crop/normalization."""

    @property
    def configuration(self) -> dict:
        return {"version": PREPROCESS_VERSION, "resize_short_edge": 256,
                "resize_rounding": "python_round", "resample": "PIL_BICUBIC",
                "center_crop": [224, 224], "input_mode": "RGB", "scale": "divide_by_255",
                "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
                "augmentation": False}

    def __call__(self, images: list[Image.Image], return_tensors: str) -> dict:
        import torch

        if return_tensors != "pt":
            raise ValueError("Only PyTorch tensors are supported.")
        if not images:
            raise ValueError("An image batch must not be empty.")
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensors = []
        for image in images:
            if image.mode != "RGB" or min(image.size) < 1:
                raise ValueError("Processor requires a nonempty, representative RGB image.")
            width, height = image.size
            scale = 256 / min(width, height)
            resized = image.resize((round(width * scale), round(height * scale)), Image.Resampling.BICUBIC)
            try:
                left = (resized.width - 224) // 2
                top = (resized.height - 224) // 2
                cropped = resized.crop((left, top, left + 224, top + 224))
                try:
                    pixels = (np.asarray(cropped, dtype=np.float32) / 255 - mean) / std
                    tensors.append(torch.from_numpy(pixels).permute(2, 0, 1))
                finally:
                    cropped.close()
            finally:
                resized.close()
        return {"pixel_values": torch.stack(tensors)}


def choose_device(requested: str = "auto"):
    """Use an already available device; never provisions external compute."""
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    try:
        device = torch.device(requested)
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid device: {requested}") from exc
    if device.type == "cuda":
        if not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count()):
            raise ValueError(f"Requested CUDA device is unavailable: {requested}")
    elif device.type == "mps":
        if device.index not in (None, 0) or not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise ValueError("Requested MPS device is unavailable.")
    elif device.type != "cpu" or device.index not in (None, 0):
        raise ValueError(f"Unsupported device: {requested}")
    return device


def _validate_architecture(config: dict) -> None:
    expected = {"model_type": "dinov2", "hidden_size": 768, "num_hidden_layers": 12,
                "num_attention_heads": 12, "patch_size": 14}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected the facebook/dinov2-base ViT-B/14 architecture.")


def model_artifact_metadata(model_dir: Path, revision: str | None = None) -> dict:
    """Hash local safetensors/config; HF cache symlinks are read, never modified."""
    directory = Path(model_dir).expanduser().resolve()
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise ValueError("Local DINOv2 model needs config.json.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    _validate_architecture(config)
    weights = {path.name: _sha(path) for path in sorted(directory.glob("*.safetensors")) if path.is_file()}
    if not weights:
        raise ValueError("Local DINOv2 model needs safetensors weights.")
    if revision is None and _hex(directory.name, 40):
        revision = directory.name
    if revision is not None and not _hex(revision, 40):
        raise ValueError("Model revision must be an immutable 40-character commit, not a branch.")
    weight_digest = next(iter(weights.values())) if len(weights) == 1 else _hash_json(weights)
    return {"model_id": DEFAULT_MODEL, "revision": revision, "weights_sha256": weight_digest,
            "weight_files": weights, "config_sha256": _sha(config_path),
            "hidden_size": FEATURE_DIM, "attention_implementation": "eager", "dtype": "float32"}


def load_frozen_model(model_path_or_id, device, revision: str | None = None, local_files_only: bool = False):
    """Load only complete DINOv2-base weights and freeze the entire Backbone."""
    import torch
    from transformers import AutoModel

    path = Path(str(model_path_or_id)).expanduser()
    artifact = None
    if path.is_dir():
        artifact = model_artifact_metadata(path, revision)
    elif str(model_path_or_id) != DEFAULT_MODEL:
        raise ValueError("Only facebook/dinov2-base or its local pinned snapshot is supported.")
    elif not _hex(revision, 40):
        raise ValueError("Remote model loading requires an immutable revision.")
    model, loading = AutoModel.from_pretrained(
        str(model_path_or_id), revision=revision, local_files_only=local_files_only,
        use_safetensors=True, trust_remote_code=False, attn_implementation="eager",
        torch_dtype=torch.float32, output_loading_info=True,
    )
    failures = {key: loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if loading.get(key)}
    if failures:
        raise ValueError(f"Checkpoint was not loaded completely: {failures}")
    _validate_architecture(model.config.to_dict())
    if artifact is None:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(DEFAULT_MODEL, revision=revision, local_files_only=True)
        artifact = model_artifact_metadata(Path(snapshot), revision)
    model.to(device).eval()
    model.requires_grad_(False)
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Backbone could not be frozen.")
    model._carrier_artifact_metadata = artifact
    model._carrier_loading_info = loading
    return model


@dataclass
class FeatureCache:
    raw_cls: np.ndarray
    normalized: np.ndarray
    rows: list[dict]
    metadata: dict
    cache_hit: bool


def _source(root: Path, row: dict) -> Path:
    value = row.get("relative_path", "")
    rel = PurePosixPath(value)
    if not value or rel.is_absolute() or ".." in rel.parts or "\\" in value or "\x00" in value or rel.as_posix() != value:
        raise FeatureCacheError("Unsafe manifest relative_path.")
    candidate = root / value
    for part in (candidate, *candidate.parents):
        if part == root.parent:
            break
        if part.is_symlink():
            raise FeatureCacheError(f"Source symlink is not allowed: {value}")
    if not candidate.is_file() or not candidate.resolve().is_relative_to(root):
        raise FeatureCacheError(f"Source image missing/unsafe: {value}")
    return candidate


def _verify_sources(root: Path, rows: list[dict]) -> None:
    for row in rows:
        path = _source(root, row)
        if not _hex(row.get("sha256"), 64) or _sha(path) != row["sha256"]:
            raise FeatureCacheError(f"Source SHA mismatch: {row.get('relative_path')}")
        if not _hex(row.get("view_pixel_sha256"), 64) or str(row.get("frame_index")) != "0" or not row.get("view_policy"):
            raise FeatureCacheError("Representative frame/hash policy is missing.")


def _pixel_hash(image: Image.Image) -> str:
    digest = hashlib.sha256(f"RGB:{image.width}:{image.height}:".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def _validate_arrays(raw: np.ndarray, normalized: np.ndarray, count: int) -> None:
    if raw.shape != (count, FEATURE_DIM) or normalized.shape != raw.shape:
        raise FeatureCacheError("Cached CLS array shape does not match the manifest.")
    if raw.dtype != np.float32 or normalized.dtype != np.float32 or not np.isfinite(raw).all() or not np.isfinite(normalized).all():
        raise FeatureCacheError("CLS arrays must be finite float32.")
    norms = np.linalg.norm(raw.astype(np.float64), axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise FeatureCacheError("Zero-length CLS vectors are invalid.")
    if not np.allclose(np.linalg.norm(normalized, axis=1), 1, atol=2e-5, rtol=2e-5):
        raise FeatureCacheError("Cached normalized CLS vectors are not unit length.")
    if not np.allclose(normalized, raw / norms, atol=3e-6, rtol=3e-6):
        raise FeatureCacheError("Raw and normalized CLS arrays disagree.")


def _index_rows(rows: list[dict]) -> list[dict]:
    return [{"row_index": str(i), **{key: str(row.get(key, "")) for key in INDEX_FIELDS[1:]}}
            for i, row in enumerate(rows)]


def _load_cache(path: Path, expected_key: str, rows: list[dict]) -> FeatureCache:
    expected_files = {"metadata.json", "index.csv", "embeddings.npz"}
    if not path.is_dir() or path.is_symlink() or {p.name for p in path.iterdir()} != expected_files:
        raise FeatureCacheError("Existing cache is incomplete or has unexpected files; it was not modified.")
    if any((path / name).is_symlink() for name in expected_files):
        raise FeatureCacheError("Cache symlinks are not allowed.")
    try:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("schema") != CACHE_SCHEMA or metadata.get("cache_key") != expected_key:
            raise FeatureCacheError("Cache configuration/manifest/model hash differs; choose a new cache directory.")
        if (_hash_json(metadata.get("binding")) != expected_key
                or metadata.get("manifest_rows_sha256") != _hash_json(rows)
                or metadata.get("sample_count") != len(rows)
                or metadata.get("feature_dim") != FEATURE_DIM
                or metadata.get("dtype") != "float32"
                or metadata.get("backbone_frozen") is not True
                or metadata.get("trainable_parameter_count") != 0):
            raise FeatureCacheError("Cache metadata binding/count/freeze declaration is inconsistent.")
        if _sha(path / "index.csv") != metadata.get("index_sha256") or _sha(path / "embeddings.npz") != metadata.get("arrays_sha256"):
            raise FeatureCacheError("Cache file SHA mismatch.")
        with (path / "index.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != INDEX_FIELDS or list(reader) != _index_rows(rows):
                raise FeatureCacheError("Cache ID/path order differs from the manifest.")
        with np.load(path / "embeddings.npz", allow_pickle=False) as data:
            if set(data.files) != {"raw_cls", "normalized"}:
                raise FeatureCacheError("Unexpected feature arrays.")
            raw, normalized = data["raw_cls"].copy(), data["normalized"].copy()
        _validate_arrays(raw, normalized, len(rows))
        return FeatureCache(raw, normalized, rows, metadata, True)
    except FeatureCacheError:
        raise
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        raise FeatureCacheError(f"Cannot validate existing cache: {exc}") from exc


def extract_cached_embeddings(
    rows, data_root: Path, cache_dir: Path, processor, model, device,
    model_metadata: dict, batch_size: int = 8, image_loader: Callable | None = None,
    context_metadata: dict | None = None, progress_callback: Callable[[int, int], None] | None = None,
) -> FeatureCache:
    """Extract all selected rows or load an exact cache; never skip bad inputs.

    ``image_loader(data_root, row)`` returns a detached representative RGB image.
    A validated cache hit accepts ``model=None`` and does not run a model.
    """
    import torch
    import torch.nn.functional as F

    rows = [dict(row) for row in rows]
    if not rows or len({r.get("relative_path") for r in rows}) != len(rows):
        raise FeatureCacheError("Feature selection must contain unique nonempty source paths.")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise FeatureCacheError("batch_size must be a positive integer.")
    if model_metadata.get("model_id") != DEFAULT_MODEL or not _hex(model_metadata.get("weights_sha256"), 64):
        raise FeatureCacheError("Immutable facebook/dinov2-base weights SHA is required.")
    if model_metadata.get("revision") is not None and not _hex(model_metadata["revision"], 40):
        raise FeatureCacheError("Model revision must be immutable.")
    if not hasattr(processor, "configuration"):
        raise FeatureCacheError("Processor needs a reproducible configuration descriptor.")
    root = Path(data_root).expanduser()
    if not root.is_dir() or root.is_symlink():
        raise FeatureCacheError("Source root must exist and must not be a symlink.")
    root = root.resolve()
    destination = Path(cache_dir).expanduser()
    if destination.is_symlink():
        raise FeatureCacheError("Cache symlink is not allowed.")
    destination = destination.absolute()
    resolved = destination.resolve()
    if resolved == root or resolved.is_relative_to(root) or root.is_relative_to(resolved):
        raise FeatureCacheError("Cache output must not overlap the source dataset.")
    for parent in destination.parents:
        if parent.is_symlink():
            raise FeatureCacheError("Cache parent symlink is not allowed.")
    device = torch.device(device)
    binding = {"model": model_metadata, "preprocessing": processor.configuration, "rows": rows,
               "context": context_metadata or {}, "execution": {"device_type": device.type,
               "dtype": "float32", "torch_version": str(torch.__version__)}}
    # JSON serialization is deliberate: paths or arbitrary Python objects are not cache metadata.
    # Detach nested dictionaries so caller/progress-hook edits cannot alter a key
    # after it was calculated or mutate returned provenance through input objects.
    binding = json.loads(_json(binding))
    key = _hash_json(binding)
    _verify_sources(root, rows)
    if destination.exists():
        return _load_cache(destination, key, rows)
    if model is None:
        raise FeatureCacheError("A frozen model is required when no cache exists.")
    artifact = getattr(model, "_carrier_artifact_metadata", None)
    if artifact is not None and any(model_metadata.get(k) != artifact.get(k) for k in ("model_id", "weights_sha256", "config_sha256")):
        raise FeatureCacheError("Provided model metadata differs from loaded artifacts.")
    model.to(device=device, dtype=torch.float32).eval()
    model.requires_grad_(False)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise FeatureCacheError("Backbone must be completely frozen.")
    if image_loader is None:
        from baseline_data import read_representative_image

        image_loader = read_representative_image
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.parent / ("." + destination.name + ".lock")
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise FeatureCacheError("Cache extraction already in progress; no files were modified.") from exc
    os.close(lock_fd)
    temporary = None
    started = time.monotonic()
    try:
        if destination.exists():
            return _load_cache(destination, key, rows)
        temporary = Path(tempfile.mkdtemp(prefix="." + destination.name + ".tmp-", dir=destination.parent))
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                images = []
                try:
                    for row in batch:
                        image = image_loader(root, row)
                        images.append(image)
                        if image.mode != "RGB" or _pixel_hash(image) != row["view_pixel_sha256"]:
                            raise FeatureCacheError(f"Representative pixel SHA mismatch: {row['relative_path']}")
                    inputs = {name: value.to(device) for name, value in processor(images=images, return_tensors="pt").items()}
                    hidden = model(**inputs).last_hidden_state
                    if hidden.ndim != 3 or hidden.shape[0] != len(batch) or hidden.shape[1] < 1 or hidden.shape[2] != FEATURE_DIM:
                        raise FeatureCacheError("DINOv2 output is not [batch,tokens,768].")
                    vectors.append(hidden[:, 0, :].detach().float().cpu().numpy().copy())
                finally:
                    for image in images:
                        image.close()
                if progress_callback is not None:
                    progress_callback(min(start + batch_size, len(rows)), len(rows))
        raw = np.concatenate(vectors, axis=0).astype(np.float32, copy=False)
        normalized = F.normalize(torch.from_numpy(raw), p=2, dim=1).numpy()
        _validate_arrays(raw, normalized, len(rows))
        _verify_sources(root, rows)
        with (temporary / "index.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=INDEX_FIELDS)
            writer.writeheader()
            writer.writerows(_index_rows(rows))
        np.savez_compressed(temporary / "embeddings.npz", raw_cls=raw, normalized=normalized)
        metadata = {"schema": CACHE_SCHEMA, "cache_key": key, "binding": binding,
                    "manifest_rows_sha256": _hash_json(rows), "sample_count": len(rows),
                    "feature_dim": FEATURE_DIM, "dtype": "float32", "backbone_frozen": True,
                    "trainable_parameter_count": 0, "parameter_count": sum(p.numel() for p in model.parameters()),
                    "inference_mode": True, "index_sha256": _sha(temporary / "index.csv"),
                    "arrays_sha256": _sha(temporary / "embeddings.npz"),
                    "elapsed_seconds": time.monotonic() - started}
        (temporary / "metadata.json").write_bytes(_json(metadata))
        if destination.exists():
            raise FeatureCacheError("Cache appeared during extraction; it was not overwritten.")
        temporary.rename(destination)
        temporary = None
        return FeatureCache(raw, normalized, rows, metadata, False)
    finally:
        if temporary is not None:
            shutil.rmtree(temporary)
        lock.unlink(missing_ok=True)
