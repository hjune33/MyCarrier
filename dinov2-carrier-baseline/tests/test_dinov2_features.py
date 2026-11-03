"""Synthetic Backbone tests; these do not count as actual DINOv2 inference."""
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")

import dinov2_features as features
from dinov2_features import (
    Dinov2ImageProcessor, FeatureCacheError, choose_device, extract_cached_embeddings,
    load_frozen_model, model_artifact_metadata,
)


class SyntheticBackbone(torch.nn.Module):
    """A tiny deterministic fixture with DINOv2's output shape, not its weights."""

    def __init__(self, bad=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(768))
        self.batches = []
        self.bad = bad
        self.config = SimpleNamespace(to_dict=lambda: architecture())

    def forward(self, pixel_values):
        assert torch.is_inference_mode_enabled()
        assert not torch.is_grad_enabled()
        assert not self.training and not self.weight.requires_grad
        self.batches.append(len(pixel_values))
        signal = pixel_values.mean(dim=(1, 2, 3))[:, None]
        cls = (torch.arange(768, device=pixel_values.device, dtype=torch.float32)[None] + signal) * self.weight
        if self.bad == "zero":
            cls = torch.zeros_like(cls)
        if self.bad == "nan":
            cls[:, 3] = float("nan")
        hidden = torch.stack((cls, cls + 10000), dim=1)
        if self.bad == "shape":
            hidden = hidden[:, :, :7]
        return SimpleNamespace(last_hidden_state=hidden)


def architecture():
    return {"model_type": "dinov2", "hidden_size": 768, "num_hidden_layers": 12,
            "num_attention_heads": 12, "patch_size": 14}


def metadata():
    return {"model_id": "facebook/dinov2-base", "weights_sha256": "a" * 64,
            "revision": None, "attention_implementation": "eager", "dtype": "float32"}


def fixtures(tmp_path, count=3):
    data = tmp_path / "source"
    data.mkdir()
    rows = []
    for index in range(count):
        path = data / f"{index}.png"
        image = Image.new("RGB", (89 + index, 53 + index), (index * 30 + 10, 30, 180))
        pixel_sha = features._pixel_hash(image)
        image.save(path)
        image.close()
        rows.append({"relative_path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "view_pixel_sha256": pixel_sha, "frame_index": "0", "view_policy": "single-frame-rgb-v1",
                     "target_id": "proxy:fixture", "source_label": "fixture", "split": "train", "role": "train"})
    return data, rows


def loader(root, row):
    with Image.open(root / row["relative_path"]) as image:
        return image.convert("RGB")


def extract(data, rows, output, model=None, **kwargs):
    return extract_cached_embeddings(rows, data, output, Dinov2ImageProcessor(),
                                     SyntheticBackbone() if model is None else model,
                                     torch.device("cpu"), metadata(), image_loader=loader,
                                     context_metadata={"protocol_sha256": "b" * 64}, **kwargs)


def legacy_processor():
    # Read the actual legacy class without importing plotting/model dependencies.
    tree = ast.parse((Path(__file__).parents[1] / "main.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Dinov2ImageProcessor")
    namespace = {"Image": Image, "np": np, "torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "legacy_main_processor", "exec"), namespace)
    return namespace["Dinov2ImageProcessor"]()


def test_preprocessing_is_pixel_exact_with_legacy_on_odd_aspect_ratios():
    images = [Image.fromarray(np.random.default_rng(n).integers(0, 256, size=(h, w, 3), dtype=np.uint8))
              for n, (h, w) in enumerate(((31, 102), (109, 36), (257, 255)))]
    try:
        old = legacy_processor()(images, return_tensors="pt")["pixel_values"]
        actual = Dinov2ImageProcessor()(images, return_tensors="pt")["pixel_values"]
        assert actual.dtype == torch.float32 and actual.shape == (3, 3, 224, 224)
        assert torch.equal(old, actual)
    finally:
        for image in images:
            image.close()


def test_extraction_freezes_backbone_selects_cls_streams_and_preserves_sources(tmp_path):
    data, rows = fixtures(tmp_path)
    before = {p.name: p.read_bytes() for p in data.iterdir()}
    model = SyntheticBackbone()
    progress = []
    cache = extract(data, rows, tmp_path / "cache", model, batch_size=2,
                    progress_callback=lambda current, total: progress.append((current, total)))
    assert model.batches == [2, 1] and progress == [(2, 3), (3, 3)]
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert all(p.grad is None for p in model.parameters())
    assert cache.raw_cls.shape == cache.normalized.shape == (3, 768)
    assert cache.raw_cls.dtype == cache.normalized.dtype == np.float32
    assert np.max(cache.raw_cls) < 1000  # token1 has +10000 and must not be pooled.
    assert np.allclose(np.linalg.norm(cache.normalized, axis=1), 1)
    assert cache.metadata["backbone_frozen"] and cache.metadata["trainable_parameter_count"] == 0
    assert not cache.cache_hit
    assert before == {p.name: p.read_bytes() for p in data.iterdir()}


def test_exact_cache_hit_needs_no_model_and_matches_raw_and_normalized(tmp_path):
    data, rows = fixtures(tmp_path)
    output = tmp_path / "cache"
    first = extract(data, rows, output)
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    hit = extract_cached_embeddings(rows, data, output, Dinov2ImageProcessor(), None, "cpu", metadata(),
                                    context_metadata={"protocol_sha256": "b" * 64})
    assert hit.cache_hit and np.array_equal(hit.raw_cls, first.raw_cls)
    assert np.array_equal(hit.normalized, first.normalized)
    assert before == {p.name: p.read_bytes() for p in output.iterdir()}


def test_cached_provenance_is_detached_from_mutable_caller_objects(tmp_path):
    data, rows = fixtures(tmp_path)
    meta = metadata()
    context = {"protocol_sha256": "b" * 64, "versions": {"fixture": "original"}}
    cache = extract_cached_embeddings(rows, data, tmp_path / "cache", Dinov2ImageProcessor(),
                                      SyntheticBackbone(), "cpu", meta, image_loader=loader,
                                      context_metadata=context)
    meta["weights_sha256"] = "c" * 64
    context["versions"]["fixture"] = "changed"
    rows[0]["role"] = "changed"
    cache.rows[1]["role"] = "also changed"
    binding = cache.metadata["binding"]
    assert binding["model"]["weights_sha256"] == "a" * 64
    assert binding["context"]["versions"]["fixture"] == "original"
    assert {r["role"] for r in binding["rows"]} == {"train"}


@pytest.mark.parametrize("mutation", ["order", "model", "protocol", "preprocessing"])
def test_existing_cache_rejects_changed_binding_without_overwriting(tmp_path, monkeypatch, mutation):
    data, rows = fixtures(tmp_path)
    output = tmp_path / "cache"
    extract(data, rows, output)
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    selected, model_meta, context = list(rows), metadata(), {"protocol_sha256": "b" * 64}
    if mutation == "order":
        selected.reverse()
    elif mutation == "model":
        model_meta["weights_sha256"] = "c" * 64
    elif mutation == "protocol":
        context["protocol_sha256"] = "d" * 64
    else:
        monkeypatch.setattr(features, "PREPROCESS_VERSION", "different_preprocessing_fixture")
    with pytest.raises(FeatureCacheError, match="configuration/manifest/model"):
        extract_cached_embeddings(selected, data, output, Dinov2ImageProcessor(), None, "cpu", model_meta,
                                  context_metadata=context)
    assert before == {p.name: p.read_bytes() for p in output.iterdir()}


@pytest.mark.parametrize("tamper", ["array", "index", "metadata"])
def test_cache_tampering_is_detected(tmp_path, tamper):
    data, rows = fixtures(tmp_path)
    output = tmp_path / "cache"
    extract(data, rows, output)
    if tamper == "metadata":
        path = output / "metadata.json"
        record = json.loads(path.read_text())
        record["binding"]["preprocessing"]["augmentation"] = True
        path.write_text(json.dumps(record))
    else:
        path = output / ("embeddings.npz" if tamper == "array" else "index.csv")
        content = bytearray(path.read_bytes());content[len(content) // 2] ^= 1;path.write_bytes(content)
    with pytest.raises(FeatureCacheError):
        extract(data, rows, output)


def test_cache_hit_rechecks_original_source_sha(tmp_path):
    data, rows = fixtures(tmp_path)
    output = tmp_path / "cache"
    extract(data, rows, output)
    path = data / rows[0]["relative_path"]
    path.write_bytes(path.read_bytes() + b"changed raw source bytes")
    with pytest.raises(FeatureCacheError, match="Source SHA mismatch"):
        extract(data, rows, output)


def test_representative_pixel_mismatch_fails_without_committing_partial_cache(tmp_path):
    data, rows = fixtures(tmp_path)
    rows[1]["view_pixel_sha256"] = "0" * 64
    with pytest.raises(FeatureCacheError, match="pixel SHA"):
        extract(data, rows, tmp_path / "cache", batch_size=1)
    assert not (tmp_path / "cache").exists()
    assert not list(tmp_path.glob(".cache*"))


@pytest.mark.parametrize("bad", ["zero", "nan", "shape"])
def test_invalid_model_outputs_are_not_cached(tmp_path, bad):
    data, rows = fixtures(tmp_path)
    with pytest.raises(FeatureCacheError):
        extract(data, rows, tmp_path / "cache", SyntheticBackbone(bad))
    assert not (tmp_path / "cache").exists() and not list(tmp_path.glob(".cache*"))


def test_loader_failure_closes_already_open_images_and_preserves_no_partial_output(tmp_path):
    data, rows = fixtures(tmp_path)
    opened = []

    def failing(root, row):
        if opened:
            raise OSError("Synthetic missing decoder")
        image = loader(root, row);opened.append(image);return image

    with pytest.raises(OSError, match="missing decoder"):
        extract_cached_embeddings(rows, data, tmp_path / "cache", Dinov2ImageProcessor(),
                                  SyntheticBackbone(), "cpu", metadata(), image_loader=failing)
    with pytest.raises(ValueError):
        opened[0].getpixel((0, 0))
    assert not (tmp_path / "cache").exists() and not list(tmp_path.glob(".cache*"))


def test_cache_cannot_overlap_source_or_reuse_incomplete_directory(tmp_path):
    data, rows = fixtures(tmp_path)
    with pytest.raises(FeatureCacheError, match="overlap"):
        extract(data, rows, data / "cache")
    output = tmp_path / "cache";output.mkdir();(output / "unrelated.txt").write_text("preserve")
    with pytest.raises(FeatureCacheError, match="incomplete"):
        extract(data, rows, output)
    assert (output / "unrelated.txt").read_text() == "preserve"


def test_duplicate_source_path_and_mutable_model_revision_are_rejected(tmp_path):
    data, rows = fixtures(tmp_path)
    with pytest.raises(FeatureCacheError, match="unique"):
        extract(data, [rows[0], rows[0]], tmp_path / "cache")
    meta = metadata();meta["revision"] = "main"
    with pytest.raises(FeatureCacheError, match="immutable"):
        extract_cached_embeddings(rows, data, tmp_path / "cache", Dinov2ImageProcessor(),
                                  SyntheticBackbone(), "cpu", meta, image_loader=loader)


def test_available_device_selection_does_not_provision_hardware(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert choose_device().type == "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        choose_device("cuda")
    with pytest.raises(ValueError, match="MPS"):
        choose_device("mps")
    with pytest.raises(ValueError, match="Unsupported"):
        choose_device("meta")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert choose_device().type == "cuda" and choose_device("cuda:1").index == 1
    with pytest.raises(ValueError, match="unavailable"):
        choose_device("cuda:2")


def local_model(tmp_path):
    path = tmp_path / "local-model";path.mkdir()
    (path / "config.json").write_text(json.dumps(architecture()))
    (path / "model.safetensors").write_bytes(b"synthetic fixture, not actual safetensors weights")
    return path


def test_local_artifact_metadata_hashes_config_weights_and_pins_revision(tmp_path):
    path = local_model(tmp_path)
    result = model_artifact_metadata(path, revision="f" * 40)
    assert result["weights_sha256"] == hashlib.sha256((path / "model.safetensors").read_bytes()).hexdigest()
    assert result["config_sha256"] == hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
    assert result["revision"] == "f" * 40 and result["attention_implementation"] == "eager"
    with pytest.raises(ValueError, match="immutable"):
        model_artifact_metadata(path, "main")


@pytest.mark.parametrize("failure", ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"])
def test_partial_or_incompatible_checkpoint_loading_never_counts_as_success(tmp_path, monkeypatch, failure):
    path = local_model(tmp_path)
    fixture_model = SyntheticBackbone()
    fake_auto = SimpleNamespace(from_pretrained=lambda *a, **kw: (fixture_model, {failure: ["fixture mismatch"]}))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModel=fake_auto))
    with pytest.raises(ValueError, match="not loaded completely"):
        load_frozen_model(path, "cpu", local_files_only=True)


def test_complete_checkpoint_is_frozen_and_loading_arguments_are_explicit(tmp_path, monkeypatch):
    path = local_model(tmp_path)
    fixture_model = SyntheticBackbone();called = {}

    def load(*args, **kwargs):
        called.update(kwargs)
        return fixture_model, {k: [] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")}

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModel=SimpleNamespace(from_pretrained=load)))
    model = load_frozen_model(path, "cpu", local_files_only=True)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert called["use_safetensors"] and called["output_loading_info"] and not called["trust_remote_code"]
    assert called["attn_implementation"] == "eager" and called["torch_dtype"] == torch.float32
    assert model._carrier_artifact_metadata["weights_sha256"] == model_artifact_metadata(path)["weights_sha256"]
