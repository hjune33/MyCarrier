#!/usr/bin/env python3
"""Train-only projection heads on authenticated frozen CLS; select on Validation.

This entrypoint never extracts images, evaluates Test, or changes a source cache.
The original Validation evaluator and per-model threshold policy are reused.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from baseline_data import ensure_output_directory, read_representative_image
from dinov2_features import (Dinov2ImageProcessor, FeatureCache, choose_device,
                            extract_cached_embeddings)
from proxy_baseline import (configure_torch_threads, evaluate_validation,
                            load_run_dataset, runtime_versions, sha256_file)
from retrieval_metrics import THRESHOLD_SELECTION_POLICY


STUDY_SCHEMA = "carrier-head-study-v1"
ARCHITECTURES = ("linear", "mlp")
LOSSES = ("supcon", "triplet")
SEEDS = (42, 43, 44)
OFFICIAL_WEIGHTS_SHA256 = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"
OFFICIAL_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
CHECKPOINT_SELECTION = {"split": "validation", "primary": "mAP_known",
    "tie_break": ["top1_accuracy_known", "identity_f1", "lower_fpir", "earlier_epoch"],
    "epoch_zero_eligible": False}
FAMILY_SELECTION = {"primary": "mean_best_checkpoint_validation_mAP_across_three_seeds",
    "tie_break": ["mean_top1", "mean_identity_f1", "lower_mean_fpir", "lexical_family"],
    "representative_seed": "best_validation_checkpoint_within_selected_family; seed_ascending_final_tie",
    "test_used": False}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    if not rows and fields is None:
        raise ValueError("CSV needs rows or an explicit schema")
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_digest(value) -> str:
    return hashlib.sha256((json.dumps(value, sort_keys=True, ensure_ascii=False,
        indent=2, allow_nan=False) + "\n").encode()).hexdigest()


def cache_file_hashes(directory: Path) -> dict[str, str]:
    return {name: sha256_file(directory / name)
            for name in ("metadata.json", "index.csv", "embeddings.npz")}


def validate_selection(rows: list[dict], expected_train: int = 378,
                       expected_validation: int = 119) -> tuple[list[int], list[int]]:
    paths = [r["relative_path"] for r in rows]
    if len(paths) != len(set(paths)):
        raise ValueError("Feature selection contains duplicate source paths")
    counts = Counter(r["split"] for r in rows)
    if counts != {"train": expected_train, "validation": expected_validation}:
        raise ValueError("Features must be exactly the approved Train/Validation selection; Test is forbidden")
    train = [i for i, row in enumerate(rows) if row["split"] == "train"]
    validation = [i for i, row in enumerate(rows) if row["split"] == "validation"]
    if any(rows[i]["role"] != "train" for i in train):
        raise ValueError("Training consumes role=train only")
    if any(rows[i]["role"] not in {"gallery", "query", "unknown_query"} for i in validation):
        raise ValueError("Validation has an invalid Gallery/Query role")
    for field in ("target_id", "sha256", "leakage_group_id", "duplicate_view_group_id"):
        left = {rows[i].get(field) for i in train} - {None, ""}
        right = {rows[i].get(field) for i in validation} - {None, ""}
        if left & right:
            raise ValueError("Train/Validation leakage in " + field)
    return train, validation


def load_study_inputs(args):
    """Authenticate original source/contract and reuse only an exact cache hit."""
    dataset, identity = load_run_dataset(args)
    baseline_path = Path(args.baseline_dir)
    config = json.loads((baseline_path / "run_config.json").read_text())
    expected_metrics = json.loads((baseline_path / "metrics.json").read_text())
    manifest = json.loads((baseline_path / "artifact_hashes.json").read_text())
    for name in ("run_config.json", "metrics.json", "threshold.json", "ranking_results.csv", "cache_reference.json"):
        if sha256_file(baseline_path / name) != manifest.get(name):
            raise ValueError("Baseline artifact digest mismatch: " + name)
    if expected_metrics.get("status") != "completed" or expected_metrics.get("test_evaluated") is not False:
        raise ValueError("A completed Validation-only Baseline is required")
    model_metadata = config["model_metadata"]
    if model_metadata.get("weights_sha256") != OFFICIAL_WEIGHTS_SHA256 or model_metadata.get("revision") != OFFICIAL_REVISION:
        raise ValueError("Source cache must use the verified official DINOv2 checkpoint")
    processor = Dinov2ImageProcessor()
    if config.get("preprocessing") != processor.configuration or config.get("augmentation") is not False:
        raise ValueError("Preprocessing changed; remeasure Baseline and create a new feature cache")
    if config.get("model_metadata", {}).get("library_versions") != runtime_versions():
        raise ValueError("Runtime versions differ from the Baseline feature provenance")
    code_hashes = config["code_sha256"]
    for name in ("dinov2_features.py", "baseline_data.py", "retrieval_metrics.py"):
        if sha256_file(Path(__file__).with_name(name)) != code_hashes.get(name):
            raise ValueError("Shared feature/evaluation code changed: " + name)
    selected = dataset.rows_for("train", "validation")
    train_indices, validation_indices = validate_selection(selected)
    context = {"protocol_sha256": dataset.protocol_sha256,
        "split_manifest_sha256": dataset.hashes["split_manifest.csv"],
        "extractor_code_sha256": code_hashes["dinov2_features.py"],
        "image_loader_code_sha256": code_hashes["baseline_data.py"],
        **identity, "selection": ["train", "validation"]}
    cache_path = Path(args.cache_dir)
    if not cache_path.is_dir():
        raise ValueError("The existing frozen CLS cache is required; this study never extracts images")
    # device=cpu describes the original cache extraction, independently of the
    # device used to train the small Head. model=None guarantees cache-hit-only.
    cache = extract_cached_embeddings(selected, dataset.data_root, cache_path,
        processor, None, "cpu", model_metadata, context_metadata=context,
        image_loader=read_representative_image)
    if not cache.cache_hit:
        raise ValueError("Head study must reuse the existing CLS cache")
    if cache.metadata["cache_key"] != expected_metrics.get("cache_key"):
        raise ValueError("Head study cache is not the measured Baseline cache")
    reference = json.loads((baseline_path / "cache_reference.json").read_text())
    for name in ("cache_key", "index_sha256", "arrays_sha256", "manifest_rows_sha256"):
        if reference.get(name) != cache.metadata.get(name):
            raise ValueError("Existing CLS bytes differ from the original Phase 3 cache reference: " + name)
    if expected_metrics.get("protocol_sha256") != dataset.protocol_sha256:
        raise ValueError("Baseline and study dataset protocols differ")
    return dataset, identity, cache, expected_metrics, train_indices, validation_indices


def evaluation_metrics(evaluation: dict) -> dict:
    ranking, selection = evaluation["ranking"], evaluation["selection"]
    return {"top1_accuracy_known": ranking["top1_accuracy"], "mAP_known": ranking["mAP"],
        "threshold": selection["selected_threshold"],
        "open_set_identification": selection["selected_metrics"],
        "known_query_images": ranking["known_query_count"],
        "unknown_query_images": ranking["unknown_query_count"],
        "gallery_ids": len(evaluation["gallery"])}


def selection_score(metrics: dict, epoch: int) -> tuple:
    opened = metrics["open_set_identification"]
    return (float(metrics["mAP_known"]), float(metrics["top1_accuracy_known"]),
            float(opened["f1"]), -float(opened["fpir"]), -int(epoch))


def verify_baseline_reproduction(evaluation: dict, expected: dict) -> dict:
    actual = evaluation_metrics(evaluation)
    errors = {}
    for name in ("top1_accuracy_known", "mAP_known", "threshold"):
        errors[name] = abs(float(actual[name]) - float(expected[name]))
    for name in ("precision", "recall", "f1", "fpir", "fnir"):
        errors["open_set_identification." + name] = abs(float(actual["open_set_identification"][name])
            - float(expected["open_set_identification"][name]))
    if any(value > 1e-10 for value in errors.values()):
        raise ValueError("Baseline could not be reproduced from the shared cache/evaluator")
    return {"status": "reproduced", "absolute_errors": errors, "metrics": actual,
            "source": "existing_frozen_cache_no_new_inference", "test_used": False}


def project_features(model, features: np.ndarray, device) -> np.ndarray:
    before = features.copy()
    mode = model.training
    model.eval()
    try:
        with torch.inference_mode():
            tensor = torch.as_tensor(features.copy(), dtype=torch.float32, device=device)
            vectors = model(tensor).detach().float().cpu().numpy().copy()
    finally:
        model.train(mode)
    if (vectors.ndim != 2 or len(vectors) != len(features) or not np.isfinite(vectors).all()
            or np.any(np.linalg.norm(vectors.astype(np.float64), axis=1) < 1e-12)):
        raise ValueError("Head projection returned invalid/zero vectors")
    vectors = vectors / np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
    vectors = vectors.astype(np.float32)
    if not np.array_equal(features, before):
        raise ValueError("Head evaluation mutated the frozen source features")
    return vectors


def evaluate_head(dataset, source_cache: FeatureCache, model, device) -> tuple[dict, np.ndarray]:
    projected = project_features(model, source_cache.normalized, device)
    transformed = FeatureCache(projected, projected, source_cache.rows,
                              source_cache.metadata, True)
    return evaluate_validation(dataset, transformed), projected


def _compact_trial(trial: dict) -> dict:
    opened = trial["metrics"]["open_set_identification"]
    return {"architecture": trial["architecture"], "loss": trial["loss"], "seed": trial["seed"],
        "best_epoch": trial["best_epoch"], "top1_accuracy_known": trial["metrics"]["top1_accuracy_known"],
        "mAP_known": trial["metrics"]["mAP_known"], "f1": opened["f1"],
        "precision": opened["precision"], "recall": opened["recall"],
        "fpir": opened["fpir"], "fnir": opened["fnir"],
        "threshold": trial["metrics"]["threshold"], "directory": trial["directory"]}


def aggregate_trials(trials: list[dict], seeds=SEEDS) -> dict:
    grouped = defaultdict(list)
    for trial in trials:
        grouped[(trial["architecture"], trial["loss"])].append(_compact_trial(trial))
    if set(grouped) != {(a, loss) for a in ARCHITECTURES for loss in LOSSES}:
        raise ValueError("Study must include both Heads and both losses")
    family_rows = []
    fields = ("top1_accuracy_known", "mAP_known", "f1", "precision", "recall", "fpir", "fnir")
    for (architecture, loss), rows in sorted(grouped.items()):
        if sorted(r["seed"] for r in rows) != sorted(seeds) or len(rows) != len(seeds):
            raise ValueError("Every family needs exactly the declared independent seeds")
        row = {"architecture": architecture, "loss": loss, "seed_count": len(rows)}
        for field in fields:
            values = np.array([r[field] for r in rows], dtype=np.float64)
            row[field + "_mean"] = float(values.mean())
            row[field + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[field + "_min"] = float(values.min())
            row[field + "_max"] = float(values.max())
        family_rows.append(row)
    ranked = sorted(family_rows, key=lambda r: (-r["mAP_known_mean"], -r["top1_accuracy_known_mean"],
        -r["f1_mean"], r["fpir_mean"], r["architecture"], r["loss"]))
    selected_family = ranked[0]
    members = [t for t in trials if t["architecture"] == selected_family["architecture"]
               and t["loss"] == selected_family["loss"]]
    selected = max(members, key=lambda t: (*selection_score(t["metrics"], t["best_epoch"]), -t["seed"]))
    return {"families": family_rows, "selected_family": selected_family,
            "selected_trial": _compact_trial(selected), "selection_policy": FAMILY_SELECTION,
            "validation_selection_is_not_independent_test_evidence": True}


def save_trial(directory: Path, result, dataset, source_cache, evaluation: dict,
               config: dict, architecture: str, loss: str, seed: int) -> dict:
    require_actual_training(result.counters)
    directory.mkdir()
    checkpoint = directory / "head.safetensors"
    state = {name: value.detach().cpu().contiguous().clone()
             for name, value in result.best_state.items()}
    save_file(state, str(checkpoint), metadata={"architecture": architecture,
        "loss": loss, "seed": str(seed), "best_epoch": str(result.best_epoch),
        "backbone": "frozen_cached_cls_no_backbone_parameters"})
    metrics = {"schema": "carrier-head-validation-v1", "status": "completed",
        "scope": "validation_only_proxy_labels", **evaluation_metrics(evaluation),
        "architecture": architecture, "loss": loss, "seed": seed,
        "best_epoch": result.best_epoch, "protocol_sha256": dataset.protocol_sha256,
        "source_cache_key": source_cache.metadata["cache_key"],
        "threshold_fitted_on": "validation", "threshold_selection_policy": THRESHOLD_SELECTION_POLICY,
        "head_training_executed": True, "backbone_training_executed": False,
        "test_evaluated": False, "test_embeddings_extracted": 0,
        "validation_checkpoint_selection": CHECKPOINT_SELECTION,
        "proxy_is_physical_reid_accuracy": False}
    write_json(directory / "metrics.json", metrics)
    write_json(directory / "threshold.json", {"threshold": metrics["threshold"],
        "split": "validation", "selection_policy": THRESHOLD_SELECTION_POLICY,
        "head_weights_sha256": sha256_file(checkpoint), "test_used_for_selection": False})
    write_json(directory / "config.json", {**config, "architecture": architecture,
        "loss": loss, "seed": seed, "best_epoch": result.best_epoch,
        "head_weights_sha256": sha256_file(checkpoint)})
    write_json(directory / "history.json", result.history)
    write_json(directory / "training_counters.json", result.counters)
    write_json(directory / "untrained_epoch_zero_control.json", result.untrained_validation)
    write_csv(directory / "ranking_results.csv", evaluation["rank_rows"])
    write_csv(directory / "similarity_results.csv", evaluation["similarity_rows"])
    write_csv(directory / "threshold_metrics.csv", evaluation["selection"]["sweep_rows"])
    write_csv(directory / "retrieval_errors.csv", [r for r in evaluation["rank_rows"]
        if r["decision"] in {"known_misidentified", "known_rejected", "unknown_false_accept"}],
        fields=list(evaluation["rank_rows"][0]))
    record = {"architecture": architecture, "loss": loss, "seed": seed,
        "best_epoch": result.best_epoch, "metrics": metrics, "directory": directory.name}
    write_json(directory / "artifact_hashes.json", {p.name: sha256_file(p)
        for p in sorted(directory.iterdir()) if p.is_file()})
    return record


def require_actual_training(counters: dict) -> None:
    if any(counters.get(name, 0) < 1 for name in (
        "optimizer_updates", "backward_steps", "positive_gradient_steps")):
        raise ValueError("A trained result requires actual optimizer updates and nonzero Head gradients")
    if (counters.get("backbone_parameter_count_in_optimizer") != 0
            or counters.get("train_features_detached") is not True
            or counters.get("split_attestation") != "all_train"
            or counters.get("head_parameters_changed") is not True
            or counters.get("initial_head_state_sha256") == counters.get("selected_head_state_sha256")
            or counters.get("input_cls_sha256_before") != counters.get("input_cls_sha256_after")):
        raise ValueError("Training/freeze/input-integrity attestation failed")


def load_saved_head(directory: Path, device="cpu"):
    """Reconstruct the chosen Head from its persisted safe weights and config."""
    from head_training import ProjectionHead

    config = json.loads((directory / "config.json").read_text())
    checkpoint = directory / "head.safetensors"
    if sha256_file(checkpoint) != config.get("head_weights_sha256"):
        raise ValueError("Saved Head checkpoint digest differs from its configuration")
    training = config["training"]
    model = ProjectionHead(config["architecture"], 768, training["output_dim"], training["hidden_dim"])
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    return model.to(device).eval()


def run(args) -> dict:
    from head_training import HeadTrainingConfig, train_head

    started = time.monotonic()
    threading = configure_torch_threads(args.threads)
    device = choose_device(args.device)
    dataset, identity, cache, expected_baseline, train_indices, validation_indices = load_study_inputs(args)
    output = ensure_output_directory(args.output_dir, dataset, Path(args.cache_dir), Path(args.baseline_dir))
    before_cache = cache_file_hashes(Path(args.cache_dir))
    baseline_evaluation = evaluate_validation(dataset, cache)
    reproduced = verify_baseline_reproduction(baseline_evaluation, expected_baseline)
    original_features_digest = hashlib.sha256(cache.normalized.tobytes()).hexdigest()
    id_order = json.loads((dataset.phase2_dir / "train_id_order.json").read_text())["ids"]
    if len(id_order) != 73 or len(set(id_order)) != 73:
        raise ValueError("Training contract needs the fixed 73-ID order")
    with np.load(dataset.phase2_dir / "train_relations.npz", allow_pickle=False) as source:
        relations = {name: source[name].copy() for name in source.files}
    train_rows = [cache.rows[i] for i in train_indices]
    target_to_index = {target: i for i, target in enumerate(id_order)}
    labels = np.array([target_to_index[r["target_id"]] for r in train_rows], dtype=np.int64)
    if set(labels) != set(range(73)):
        raise ValueError("Training features disagree with the fixed relation matrix ID order")
    configuration = HeadTrainingConfig(epochs=args.epochs, learning_rate=.001, weight_decay=.0001,
        p=16, k=2, steps_per_epoch=12, temperature=.07, margin=.2,
        evaluation_interval=5, device=str(device), output_dim=128, hidden_dim=256)
    config = {"schema": STUDY_SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(),
        **identity, "training": asdict(configuration), "seeds": list(SEEDS),
        "architectures": list(ARCHITECTURES), "losses": list(LOSSES),
        "feature_input": "normalized_frozen_cls_768", "augmentation": False,
        "model_metadata": cache.metadata["binding"]["model"],
        "preprocessing": cache.metadata["binding"]["preprocessing"],
        "source_cache_directory": str(Path(args.cache_dir).resolve()),
        "source_cache_key": cache.metadata["cache_key"], "source_cache_file_sha256": before_cache,
        "phase2_hashes": dataset.hashes, "train_id_order": id_order,
        "training_sample_count": len(train_rows), "training_id_count": len(id_order),
        "validation_sample_count": len(validation_indices), "test_sample_count_in_cache": 0,
        "checkpoint_selection": CHECKPOINT_SELECTION, "family_selection": FAMILY_SELECTION,
        "threshold_selection": THRESHOLD_SELECTION_POLICY, "runtime_versions": runtime_versions(),
        "torch_threading": threading, "backbone_parameters_in_optimizer": 0,
        "backbone_instantiated_for_study": False, "test_evaluated": False,
        "code_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in (
            "head_study.py", "head_training.py", "proxy_baseline.py", "retrieval_metrics.py",
            "baseline_data.py", "dinov2_features.py")}}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="." + output.name + "-incomplete-", dir=output.parent))
    write_json(staging / "study_config.json", config)
    write_json(staging / "baseline_reproduction.json", reproduced)
    trials = []
    selected_embeddings = {}
    try:
        for architecture in ARCHITECTURES:
            for loss in LOSSES:
                for seed in SEEDS:
                    name = f"{architecture}-{loss}-seed{seed}"
                    print("Training " + name, flush=True)

                    def validation(model, epoch):
                        evaluation, _ = evaluate_head(dataset, cache, model, device)
                        metrics = evaluation_metrics(evaluation)
                        return {**metrics, "selection_score": selection_score(metrics, epoch)}

                    result = train_head(cache.normalized[train_indices].copy(), labels, relations,
                        architecture, loss, seed, configuration, validation,
                        sample_ids=[r["relative_path"] for r in train_rows],
                        sample_splits=[r["split"] for r in train_rows])
                    evaluation, projected = evaluate_head(dataset, cache, result.model, device)
                    if not np.allclose(selection_score(evaluation_metrics(evaluation), result.best_epoch),
                                       result.best_validation["selection_score"], atol=1e-10, rtol=0):
                        raise ValueError("Reloaded selected Head does not reproduce its checkpoint selection")
                    record = save_trial(staging / name, result, dataset, cache, evaluation,
                                        config, architecture, loss, seed)
                    trials.append(record)
                    selected_embeddings[name] = projected
                    print(json.dumps(_compact_trial(record), ensure_ascii=False), flush=True)
                    if hashlib.sha256(cache.normalized.tobytes()).hexdigest() != original_features_digest:
                        raise ValueError("Training mutated the frozen source feature cache")
        aggregation = aggregate_trials(trials)
        winner = aggregation["selected_trial"]
        selected = staging / "selected"
        shutil.copytree(staging / winner["directory"], selected)
        projected = selected_embeddings[winner["directory"]]
        restored = load_saved_head(selected, device)
        disk_evaluation, disk_projected = evaluate_head(dataset, cache, restored, device)
        disk_comparison = verify_baseline_reproduction(disk_evaluation,
            json.loads((selected / "metrics.json").read_text()))
        if not np.allclose(projected, disk_projected, atol=3e-7, rtol=1e-6):
            raise ValueError("Saved Head checkpoint does not reproduce the selected projected embeddings")
        write_json(selected / "checkpoint_roundtrip.json", {"status": "verified",
            "weights_loaded_from_disk_safetensors": True,
            "projection_max_absolute_error": float(np.max(np.abs(projected - disk_projected))),
            "validation_metric_absolute_errors": disk_comparison["absolute_errors"],
            "test_used": False})
        np.savez_compressed(selected / "embeddings.npz", normalized=projected)
        shutil.copyfile(Path(args.cache_dir) / "index.csv", selected / "index.csv")
        write_json(selected / "projection_binding.json", {"source_cache_key": cache.metadata["cache_key"],
            "head_weights_sha256": sha256_file(selected / "head.safetensors"),
            "arrays_sha256": sha256_file(selected / "embeddings.npz"),
            "index_sha256": sha256_file(selected / "index.csv"), "sample_count": 497,
            "feature_dim": 128, "splits": {"train": 378, "validation": 119}, "test_rows": 0})
        write_json(selected / "artifact_hashes.json", {p.name: sha256_file(p)
            for p in sorted(selected.iterdir()) if p.is_file() and p.name != "artifact_hashes.json"})
        checked, checked_identity = load_run_dataset(args)
        if checked.hashes != dataset.hashes or checked_identity != identity:
            raise ValueError("Dataset metadata/source changed during Head training")
        if cache_file_hashes(Path(args.cache_dir)) != before_cache:
            raise ValueError("Frozen source cache changed during Head training")
        summary = {"schema": STUDY_SCHEMA, "status": "completed", "dataset_identity": identity,
            "training_executed": True, "backbone_training_executed": False,
            "test_evaluated": False, "test_embeddings_extracted": 0,
            "trial_count": len(trials), **aggregation,
            "trials": [_compact_trial(t) for t in trials], "baseline": reproduced["metrics"],
            "source_cache_unchanged": True, "original_preprocessing_unchanged": True,
            "elapsed_seconds": time.monotonic() - started}
        for field in ("top1_accuracy_known", "mAP_known", "f1", "fpir", "fnir"):
            baseline_value = summary["baseline"].get(field, summary["baseline"]["open_set_identification"].get(field))
            summary.setdefault("selected_minus_baseline", {})[field] = float(winner[field]) - float(baseline_value)
        write_json(staging / "summary.json", summary)
        write_csv(staging / "trials.csv", summary["trials"])
        write_csv(staging / "families.csv", aggregation["families"])
        write_json(staging / "artifact_hashes.json", {p.relative_to(staging).as_posix(): sha256_file(p)
            for p in sorted(staging.rglob("*")) if p.is_file()})
        if output.exists():
            raise ValueError("Study output appeared concurrently; existing results were not overwritten")
        staging.rename(output)
        return summary
    except BaseException as error:
        write_json(staging / "failure.json", {"status": "failed_or_interrupted",
            "error_type": type(error).__name__, "completed_trials": len(trials),
            "test_evaluated": False, "partial_artifacts_are_not_completed_study": True})
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--recovery-contract", type=Path)
    parser.add_argument("--recovery-contract-sha256")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    try:
        summary = run(parse_args(argv))
    except Exception as error:
        print(f"Head study failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps({k: summary[k] for k in ("status", "trial_count", "selected_family",
        "selected_trial", "selected_minus_baseline", "test_evaluated")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
