#!/usr/bin/env python3
"""Extract fixed Phase 7 and 12/01 models on the sealed Validation and Proxy."""
from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dinov2-carrier-baseline"))

from dinov2_features import load_frozen_model, model_artifact_metadata
from head_training import ProjectionHead
from image_training import ImageTrainingModel, assert_frozen_unchanged, frozen_digest, load_checkpoint
from last2_multiview_study import CHECKPOINT_SHA, CONFIG_SHA, LOCK, MODEL, MODEL_STATE_SHA, SCOPES, SPLIT, SPLIT_SHA
from local_finetuning import REVISION, WEIGHTS, write_json
from phase8_open_set import load_validation_vectors
from registration_count_study import digest_json, read_json, sha256_file
from train_last2_continuation import BASE, DEVICE, configure, host_pixels, load_split, sample_memory, swap_bytes
from verify_phase7_checkpoint import relocate_base_provenance, selected_checkpoint, verify_code_and_environment

PHASE7 = ROOT / "carrier-runs/phase7-local-2026-11-18"
RECENT_CACHE = ROOT / "carrier-runs/last2-multiview-2026-12-01/run-v1"
OUTPUT_ROOT = ROOT / "carrier-runs/model-family-proxy-2026-12-07"
FAMILIES = ("frozen", "head_only", "lora", "last2", "last2_epoch4")
DIMENSIONS = {family: 768 if family == "frozen" else 128 for family in FAMILIES}
CHECKPOINTS = {
    "frozen": WEIGHTS,
    "head_only": "e763c24bba0fcdb9f91b33ec599387a8f3c6aadb82ea2c935a1ae91ff6f83f2a",
    "lora": "1dbb0f2859079274e98df875e9b5166dbd23a4549a177fd842debfdb1e1001bb",
    "last2": "97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973",
    "last2_epoch4": CHECKPOINT_SHA,
}
RUNS = {"frozen": PHASE7 / "cache-v1", "head_only": PHASE7 / "head-v1",
        "lora": PHASE7 / "lora-v1", "last2": PHASE7 / "last2-v1", "last2_epoch4": MODEL}
REFERENCE_SHAS = {
    "frozen": "888ba524065c74074308401fec1153271c110a2a7dd3d65c14e4e26d4d3d15e2",
    "head_only": "c2f9733c969783ea9beea2dd16847355e7f5540045f2cc5de1c6f953b922d071",
    "lora": "3392777b40b0d2e678e16e5af8bca44278aaa0632f69ea6640788bf39bde0f64",
    "last2": "18df68cf87a8d57f8aa8348588568fe6f752eb4baf5e096f93756f56eafdfeac",
    "last2_epoch4": "f87a67edac830d8994d58aaf9b5ebbf851c9a08c6c92ab758b0180c9ccf3bc18",
}
BATCH_SIZE, TIMING_PASSES = 8, 3
REPLAY_ATOL = 2e-5


class FrozenImageModel(nn.Module):
    def __init__(self, backbone, head=None):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, pixels):
        cls = self.backbone(pixel_values=pixels).last_hidden_state[:, 0]
        return self.head(F.normalize(cls, dim=1)) if self.head is not None else cls


def verify_models():
    base = model_artifact_metadata(BASE, REVISION)
    if base["weights_sha256"] != CHECKPOINTS["frozen"]:
        raise ValueError("Unexpected pretrained model weights")
    configs, paths = {}, {}
    for name, directory in RUNS.items():
        path = directory / "config.json"
        config = read_json(path)
        if config["model"] != base or config["lock_sha256"] != LOCK:
            raise ValueError(f"Model or dataset pin differs: {name}")
        if name == "last2_epoch4":
            if (config["mode"] != "last2" or sha256_file(path) != CONFIG_SHA
                    or config["split_sha256"] != SPLIT_SHA
                    or config["parent_checkpoint_sha256"] != CHECKPOINTS["last2"]
                    or config["trainer_sha256"] != sha256_file(ROOT / "scripts/train_last2_continuation.py")
                    or config["versions"] != configs["last2"]["versions"]
                    or any(importlib.metadata.version(k) != v for k, v in config["versions"].items())):
                raise ValueError("Continuation configuration or runtime differs")
            checkpoint = directory / "epoch-004.pt"
        else:
            verify_code_and_environment(config)
            checkpoint = (BASE / "model.safetensors" if name == "frozen" else
                          selected_checkpoint(directory, config, read_json(directory / "completed.json")))
        if checkpoint.is_symlink() or sha256_file(checkpoint) != CHECKPOINTS[name]:
            raise ValueError(f"Selected checkpoint digest differs: {name}")
        configs[name], paths[name] = config, checkpoint
    if any(c["preprocessing"] != configs["frozen"]["preprocessing"] for c in configs.values()):
        raise ValueError("Models must agree on preprocessing")
    return configs, paths


def restore_model(name, config, checkpoint):
    base = load_frozen_model(BASE, "cpu", revision=REVISION, local_files_only=True)
    if name == "frozen":
        model = FrozenImageModel(base)
    elif name == "head_only":
        head = ProjectionHead()
        load_checkpoint(checkpoint, head, expected_pins=config)
        model = FrozenImageModel(base, head)
    else:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        relocate_base_provenance(base, payload["configuration"])
        model = ImageTrainingModel(base, mode=config["mode"])
        load_checkpoint(checkpoint, model, expected_pins=config)
    return model.requires_grad_(False).to(DEVICE).eval()


@torch.inference_mode()
def encode(model, pixels, dimensions, initial_swap, *, measure=False):
    durations, chunks = [], []
    if measure:
        # Prime the normal batch and any tail shape before measuring warmed forwards.
        for batch in (pixels[:BATCH_SIZE], pixels[-(len(pixels) % BATCH_SIZE or BATCH_SIZE):]):
            F.normalize(model(batch.to(DEVICE)), dim=1)
        torch.mps.synchronize()
    for batch in pixels.split(BATCH_SIZE):
        device_pixels = batch.to(DEVICE)
        if measure:
            torch.mps.synchronize()
            started = time.perf_counter()
        embedding = F.normalize(model(device_pixels), dim=1)
        if measure:
            torch.mps.synchronize()
            durations.append(time.perf_counter() - started)
        chunks.append(embedding.cpu().numpy())
    vectors = np.concatenate(chunks)
    if (vectors.shape != (len(pixels), dimensions) or vectors.dtype != np.float32
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-5, rtol=0)):
        raise ValueError("Unexpected embedding shape, dtype or norm")
    sample_memory(initial_swap)
    return vectors, sum(durations)


def replay_reference(name, vectors, rows, row_sha):
    run = RUNS[name]
    reference_sha = REFERENCE_SHAS[name]
    if name == "frozen":
        path = run / "embeddings.npz"
        binding = read_json(run / "cache-binding.json")
        if (sha256_file(path) != reference_sha or binding["npz_sha256"] != reference_sha
                or binding["pins"]["model"]["weights_sha256"] != CHECKPOINTS[name]
                or [r for r in binding["rows"] if r["partition"] == "validation"] != rows["validation"]):
            raise ValueError("Frozen Validation cache binding differs")
        with np.load(path, allow_pickle=False) as source:
            reference = {"validation": source["validation"]}
    elif name == "last2_epoch4":
        path = RECENT_CACHE / "embeddings.npz"
        receipt = read_json(RECENT_CACHE / "embedding-receipt.json")
        if (sha256_file(path) != reference_sha or receipt["cache_sha256"] != reference_sha
                or receipt["row_sha256"] != row_sha or receipt["checkpoint_sha256"] != CHECKPOINT_SHA
                or receipt["model_state_sha256"] != MODEL_STATE_SHA):
            raise ValueError("Continuation cache binding differs")
        with np.load(path, allow_pickle=False) as source:
            reference = {scope: source[scope] for scope in SCOPES}
    else:
        stored, _ = load_validation_vectors(run / "restored-validation.npz", rows["validation"],
                                             reference_sha, CHECKPOINTS[name])
        reference = {"validation": stored}
    results = {}
    for scope, expected in reference.items():
        actual = vectors[scope]
        if expected.shape != actual.shape or not np.allclose(actual, expected, atol=REPLAY_ATOL, rtol=0):
            raise ValueError(f"Restored vectors differ: {name}/{scope}")
        results[scope] = {"reference_sha256": reference_sha,
                          "absolute_max_error": float(np.max(np.abs(actual - expected))),
                          "exact": bool(np.array_equal(actual, expected))}
    return results


def extract(output):
    if not output.is_relative_to(OUTPUT_ROOT) or output == OUTPUT_ROOT:
        raise ValueError(f"Use a fresh run folder under {OUTPUT_ROOT}")
    configure()
    split, dataset = load_split(SPLIT, SPLIT_SHA)
    configs, checkpoints = verify_models()
    rows = {scope: split[scope + "_rows"] for scope in SCOPES}
    if {k: len(v) for k, v in rows.items()} != {"validation": 282, "proxy": 109}:
        raise ValueError("Unexpected sealed extraction population")
    row_sha = {scope: digest_json(value) for scope, value in rows.items()}
    initial_swap = swap_bytes()
    if initial_swap is None:
        raise RuntimeError("Cannot establish local swap baseline")
    frames = dataset.protocol["approved_frame0_raw_sha256"]
    started = time.perf_counter()
    pixels = {scope: host_pixels(rows[scope], frames, scope) for scope in SCOPES}
    preprocessing_seconds = time.perf_counter() - started
    arrays, timings, states, verification = {}, {}, {}, {}
    for name in FAMILIES:
        model = restore_model(name, configs[name], checkpoints[name])
        state = frozen_digest(model)
        if name == "last2_epoch4" and state != MODEL_STATE_SHA:
            raise ValueError("Restored continuation model state differs")
        validation, _ = encode(model, pixels["validation"], DIMENSIONS[name], initial_swap)
        proxy, first_time = encode(model, pixels["proxy"], DIMENSIONS[name], initial_swap, measure=True)
        times = [first_time]
        for _ in range(TIMING_PASSES - 1):
            repeat, elapsed = encode(model, pixels["proxy"], DIMENSIONS[name], initial_swap, measure=True)
            if not np.allclose(repeat, proxy, atol=REPLAY_ATOL, rtol=0):
                raise ValueError(f"Repeated inference differs: {name}")
            times.append(elapsed)
        assert_frozen_unchanged(model, state)
        vectors = {"validation": validation, "proxy": proxy}
        verification[name] = replay_reference(name, vectors, rows, row_sha)
        states[name] = state
        timings[name] = {"proxy_images": len(proxy), "batches_per_pass": (len(proxy)+BATCH_SIZE-1)//BATCH_SIZE,
                         "proxy_pass_seconds": times, "proxy_median_ms_per_image": float(np.median(times))*1000/len(proxy)}
        arrays.update({f"{name}_{scope}": matrix for scope, matrix in vectors.items()})
        print(f"{name}: {timings[name]['proxy_median_ms_per_image']:.3f} ms/image warmed MPS forward", flush=True)
        del model
        torch.mps.empty_cache()
    verify_models()
    if sha256_file(SPLIT) != SPLIT_SHA:
        raise ValueError("Sealed split changed during extraction")
    output.mkdir(parents=True, exist_ok=False)
    cache = output / "embeddings.npz"
    with cache.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    write_json(output / "embedding-receipt.json", {
        "schema": "mycarrier-model-family-proxy-embeddings-v1", "extractor_sha256": sha256_file(Path(__file__)),
        "split_sha256": SPLIT_SHA, "v2_lock_sha256": LOCK, "row_sha256": row_sha,
        "embedding_sha256": sha256_file(cache), "dimensions": DIMENSIONS, "checkpoint_sha256": CHECKPOINTS,
        "frozen_model_state_sha256": states, "preprocessing": configs["frozen"]["preprocessing"],
        "environment": {"device": DEVICE, "cpu_fallback": False, "versions": configs["frozen"]["versions"]},
        "data_counts": {k: len(v) for k, v in rows.items()}, "preprocessing_seconds": preprocessing_seconds,
        "timing": timings, "timing_definition": {"batch_size": BATCH_SIZE, "warmup": "one normal and one tail batch before each pass",
            "measure": "synchronized MPS model forward and output L2 normalization on preloaded pixels, excluding decode, transfer, load and ranking",
            "passes": TIMING_PASSES, "shared_proxy_row_order": True},
        "reference_absolute_tolerance": REPLAY_ATOL, "reference_replay": verification,
        "optimizer_updates": 0, "historical_test_inference": False, "physical_evaluation_inference": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Extraction requires a fresh output directory")
    extract(output)


if __name__ == "__main__":
    main()
