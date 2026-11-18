#!/usr/bin/env python3
"""Fresh-process Phase 7 checkpoint replay on v2 Validation only.

No optimizer steps or Test/physical-evaluation image reads are performed. The
base weight SHA and dataset lock SHA are independent constants from the approved
protocol; the expected selected checkpoint SHA comes from the preserved run.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dinov2-carrier-baseline"))

import numpy as np
import torch

from dinov2_features import load_frozen_model, model_artifact_metadata
from head_training import ProjectionHead
from image_training import ImageTrainingModel, frozen_digest, load_checkpoint
from local_finetuning import (LOCK, REVISION, WEIGHTS, allowed_rows, evaluate,
                              extract, memory, read_cache, write_json)
from retrieval_metrics import open_set_metrics
from v2_data import load_v2_dataset, sha256_file


def selected_checkpoint(run_dir: Path, config: dict, completed: dict) -> Path:
    if config.get("lock_sha256") != LOCK or config.get("mode") not in {"head_only", "lora", "last2"}:
        raise ValueError("Expected an authorized v2 training run")
    if completed.get("test_inference") is not False or completed.get("physical_evaluation_inference") is not False:
        raise ValueError("Run does not preserve evaluation protections")
    name = completed.get("best_checkpoint")
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".pt"):
        raise ValueError("Unsafe selected checkpoint path")
    path = run_dir / name
    if path.is_symlink() or not path.is_file() or sha256_file(path) != completed.get("best_checkpoint_sha256"):
        raise ValueError("Selected checkpoint SHA mismatch")
    return path


def compare_predictions(expected: list[dict], actual: list[dict], *, score_atol: float = 2e-5) -> dict:
    if not np.isfinite(score_atol) or score_atol < 0:
        raise ValueError("Score tolerance must be finite and nonnegative")
    if len(expected) != len(actual) or not expected:
        raise ValueError("Validation prediction count differs")
    maximum = 0.0
    scores_exact = True
    for left, right in zip(expected, actual):
        for name in ("relative_path", "true_id", "predicted_id"):
            if left[name] != right[name]:
                raise ValueError(f"Validation prediction metadata differs: {name}")
        for name in ("known", "correct"):
            def boolean(value):
                if value in (True, "True"):
                    return True
                if value in (False, "False"):
                    return False
                raise ValueError("Invalid prediction boolean")
            if boolean(left[name]) != boolean(right[name]):
                raise ValueError(f"Validation prediction metadata differs: {name}")
        old, new = float(left["score"]), float(right["score"])
        if not np.isfinite(old) or not np.isfinite(new):
            raise ValueError("Non-finite validation score")
        delta = abs(old - new)
        scores_exact &= old == new
        maximum = max(maximum, delta)
    if maximum > score_atol:
        raise ValueError(f"Validation score error {maximum} exceeds tolerance {score_atol}")
    return {"query_count": len(actual), "metadata_exact": True,
            "scores_exact": bool(scores_exact), "maximum_absolute_score_error": maximum,
            "score_absolute_tolerance": score_atol}


def verify_code_and_environment(config: dict) -> None:
    expected_code = {"local_finetuning.py", "image_training.py", "head_training.py", "retrieval_metrics.py"}
    if set(config["code_sha256"]) != expected_code:
        raise ValueError("Unexpected training code inventory")
    for name, digest in config["code_sha256"].items():
        if sha256_file(ROOT / "dinov2-carrier-baseline" / name) != digest:
            raise ValueError(f"Training code SHA mismatch: {name}")
    expected_packages = {"torch", "transformers", "numpy", "Pillow", "pillow-heif"}
    if set(config["versions"]) != expected_packages:
        raise ValueError("Unexpected runtime package inventory")
    for package, version in config["versions"].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f"Runtime package mismatch: {package}")


def relocate_base_provenance(base, checkpoint_configuration: dict) -> list[str]:
    """Permit relocation of a SHA-verified base, never operational config drift."""
    actual = base.config.to_dict()
    expected = checkpoint_configuration["backbone"]
    nonoperational = {"_name_or_path"}
    if {key: value for key, value in actual.items() if key not in nonoperational} != {
            key: value for key, value in expected.items() if key not in nonoperational}:
        raise ValueError("Fresh base operational configuration differs")
    changed = []
    for key in nonoperational:
        if actual.get(key) != expected.get(key):
            if not isinstance(expected.get(key), str):
                raise ValueError("Invalid checkpoint model provenance")
            setattr(base.config, key, expected[key])
            changed.append(key)
    return changed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--score-atol", type=float, default=2e-5)
    parser.add_argument("--vectors-output", type=Path,
                        help="New Git-excluded NPZ for the 282 Validation vectors and locked row metadata")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Replay report must use a new output path")
    if args.vectors_output is not None and (args.vectors_output.exists() or args.vectors_output.suffix != ".npz"):
        raise ValueError("Validation vectors require a new .npz output path")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; no silent CPU fallback")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    config = json.loads((args.run_dir / "config.json").read_text())
    completed = json.loads((args.run_dir / "completed.json").read_text())
    checkpoint = selected_checkpoint(args.run_dir, config, completed)
    verify_code_and_environment(config)
    artifact = model_artifact_metadata(args.model_dir, REVISION)
    if artifact["weights_sha256"] != WEIGHTS or artifact != config["model"]:
        raise ValueError("Official base weight/config identity differs")
    dataset = load_v2_dataset(ROOT / "audits/2026-11-18/v2-finalization", args.source_root,
                              expected_lock_sha256=LOCK, repository_root=ROOT, verify_images=False)
    val = allowed_rows(dataset, "validation")
    if len(val) != 282:
        raise ValueError("Validation membership differs")
    started = time.monotonic()
    relocated = []
    if config["mode"] == "head_only":
        if args.cache is None:
            raise ValueError("Cached Head replay requires --cache")
        model = ProjectionHead()
        _, validation = read_cache(args.cache, allowed_rows(dataset, "train"), val, config)
        load_checkpoint(checkpoint, model, expected_pins=config)
        model.to(args.device).eval()
        model_before = frozen_digest(model)
        with torch.no_grad():
            vectors = model(validation.to(args.device)).cpu().numpy()
        source = "verified_normalized_frozen_cls_cache"
    else:
        base = load_frozen_model(args.model_dir, "cpu", revision=REVISION, local_files_only=True)
        checkpoint_configuration = torch.load(checkpoint, map_location="cpu", weights_only=True)["configuration"]
        relocated = relocate_base_provenance(base, checkpoint_configuration)
        model = ImageTrainingModel(base, mode=config["mode"])
        load_checkpoint(checkpoint, model, expected_pins=config)
        model.to(args.device).eval()
        model_before = frozen_digest(model)
        vectors = extract(dataset, val, model, args.device)
        source = "fresh_base_and_checkpoint_validation_images"
    metrics, _, predictions = evaluate(val, vectors)
    with (args.run_dir / "selected-validation/predictions.csv").open(newline="") as stream:
        stored = list(csv.DictReader(stream))
    comparison = compare_predictions(stored, predictions, score_atol=args.score_atol)
    threshold = completed["metrics"]["threshold"]
    fixed = open_set_metrics([p["score"] for p in predictions], [p["correct"] for p in predictions],
                             [p["known"] for p in predictions], threshold)
    if frozen_digest(model) != model_before:
        raise ValueError("Fresh replay altered frozen weights")
    report = {"fresh_model_restoration_verified": True, "source": source, "device": args.device,
              "checkpoint_sha256": sha256_file(checkpoint), "dataset_lock_sha256": LOCK,
              "base_artifact": artifact, "comparison": comparison,
              "relocated_nonoperational_configuration_fields": relocated,
              "validation_images": len(val), "recalibrated_validation_metrics": metrics,
              "original_fixed_threshold_metrics": fixed,
              "fixed_threshold_metrics_equal": fixed == {key: completed["metrics"][key] for key in fixed},
              "elapsed_seconds": time.monotonic() - started, "memory": memory(args.device),
              "optimizer_steps": 0, "test_inference": False, "physical_evaluation_inference": False,
              "cross_device_score_tolerance_does_not_guarantee_threshold_acceptance_equality": True}
    if args.vectors_output is not None:
        args.vectors_output.parent.mkdir(parents=True, exist_ok=True)
        with args.vectors_output.open("xb") as stream:
            np.savez(stream, validation=vectors,
                     rows_json=np.asarray(json.dumps(val, ensure_ascii=False)),
                     dataset_lock_sha256=np.asarray(LOCK),
                     checkpoint_sha256=np.asarray(report["checkpoint_sha256"]))
        report["validation_vectors"] = {"path": str(args.vectors_output.resolve()),
                                        "sha256": sha256_file(args.vectors_output),
                                        "images": len(val), "dimensions": vectors.shape[1]}
    write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
