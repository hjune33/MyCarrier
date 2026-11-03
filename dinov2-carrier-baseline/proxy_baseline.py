#!/usr/bin/env python3
"""Frozen DINOv2 CLS cache and Validation-only Proxy Baseline.

This entrypoint has no Test evaluation or training command. Phase 2 is read-only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from baseline_data import (FROZEN_PROTOCOL_SHA256, ensure_output_directory,
                           load_phase2_dataset, read_representative_image)
from dinov2_features import (DEFAULT_MODEL, Dinov2ImageProcessor, choose_device,
                            extract_cached_embeddings, load_frozen_model,
                            model_artifact_metadata)
from retrieval_metrics import (THRESHOLD_SELECTION_POLICY, open_set_metrics,
                               pairwise_threshold_metrics, rank_embeddings,
                               select_validation_threshold)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                               indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv(path: Path, rows: list[dict], fields=None) -> None:
    if not rows and fields is None:
        raise ValueError("An evaluation output must not silently contain no rows")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def runtime_versions() -> dict:
    names = ("torch", "transformers", "numpy", "Pillow", "pillow-heif",
             "safetensors", "huggingface-hub")
    return {name: importlib.metadata.version(name) for name in names}


def configure_torch_threads(threads: int) -> dict:
    import torch

    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError("threads must be a positive integer")
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # A caller may have already used the process-wide worker pool.
            # Preserve it and record its actual value instead of breaking reuse.
            pass
    return {"intra_op": torch.get_num_threads(), "inter_op": torch.get_num_interop_threads()}


def model_state_sha256(model) -> str:
    """Verify parameters/buffers stay unchanged during the actual forward pass."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{list(tensor.shape)}:".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def resolve_model(model_dir: Path | None, revision: str | None, model_cache: Path):
    """Download public safetensors through the normal HF client/proxy, or read local files.

    Remote branch references are resolved to an immutable commit before any
    snapshot is downloaded. No remote code or pickle weights are used.
    """
    if model_dir is not None:
        snapshot = Path(model_dir).expanduser().resolve()
        metadata = model_artifact_metadata(snapshot, revision)
        return snapshot, metadata, {"origin": "user_supplied_local_snapshot",
                                    "remote_snapshot_download_invoked": False}
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(DEFAULT_MODEL, revision=revision or "main", files_metadata=True)
    commit = info.sha
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Hugging Face did not return an immutable model commit")
    snapshot = Path(snapshot_download(
        DEFAULT_MODEL, revision=commit, cache_dir=str(model_cache),
        allow_patterns=["config.json", "model.safetensors", "model-*.safetensors",
                        "model.safetensors.index.json"],
    ))
    metadata = model_artifact_metadata(snapshot, commit)
    siblings = {entry.rfilename: entry for entry in info.siblings or []}
    checks = {}
    for name, actual in metadata["weight_files"].items():
        entry = siblings.get(name)
        lfs = getattr(entry, "lfs", None)
        expected = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        if expected is None or expected != actual:
            raise ValueError(f"Downloaded weight SHA differs from the pinned HF metadata: {name}")
        checks[name] = actual
    return snapshot, metadata, {"origin": "huggingface_public_pinned_snapshot",
                                "requested_reference": revision or "main",
                                "resolved_revision": commit,
                                "verified_hub_weight_sha256": checks,
                                "remote_snapshot_download_invoked": True}


def evaluate_validation(dataset, cache) -> dict:
    """Shared evaluator for frozen Baseline and future Head-transformed embeddings."""
    expected = dataset.rows_for("train", "validation")
    if len(cache.rows) != len(expected) or any(
        any(a.get(key) != b.get(key) for key in
            ("relative_path", "sha256", "view_pixel_sha256", "target_id", "split", "role"))
        for a, b in zip(cache.rows, expected)
    ):
        raise ValueError("The feature cache is not the exact approved Train/Validation selection")
    if any(row["split"] == "test" for row in cache.rows):
        raise ValueError("Test embeddings are prohibited in this Baseline run")
    index = {row["relative_path"]: i for i, row in enumerate(cache.rows)}
    validation = dataset.rows_for("validation")
    gallery = [row for row in validation if row["role"] == "gallery"]
    queries = [row for row in validation if row["role"] in {"query", "unknown_query"}]
    if len(gallery) + len(queries) != len(validation) or not gallery or not queries:
        raise ValueError("Validation must contain only the fixed Gallery/Query roles")
    gallery_ids = [row["target_id"] for row in gallery]
    ranking = rank_embeddings(
        cache.normalized[[index[row["relative_path"]] for row in gallery]], gallery_ids,
        cache.normalized[[index[row["relative_path"]] for row in queries]],
        [row["target_id"] for row in queries],
    )
    known = ranking["is_known"]
    if any(bool(k) != (row["role"] == "query") for k, row in zip(known, queries)):
        raise ValueError("Known/Unknown retrieval membership disagrees with the fixed protocol")
    ranking["split"] = "validation"
    selection = select_validation_threshold(ranking)
    threshold = selection["selected_threshold"]
    score_rows, rank_rows = [], []
    for i, row in enumerate(queries):
        accepted = bool(ranking["top1_scores"][i] >= threshold)
        correct = bool(ranking["top1_correct"][i])
        if not known[i]:
            decision = "unknown_false_accept" if accepted else "unknown_rejected"
        elif not accepted:
            decision = "known_rejected"
        else:
            decision = "known_correct" if correct else "known_misidentified"
        relevant_rank = None
        if known[i]:
            relevant_rank = next(j + 1 for j, column in enumerate(ranking["order"][i])
                                 if gallery_ids[column] == row["target_id"])
        rank_rows.append({
            "query_path": row["relative_path"], "source_label": row["source_label"],
            "true_bag_id": row["target_id"], "role": row["role"],
            "top1_predicted_bag_id": ranking["top1_ids"][i],
            "top1_similarity": float(ranking["top1_scores"][i]), "correct": correct,
            "is_known": bool(known[i]), "true_identity_rank": relevant_rank,
            "average_precision": float(ranking["average_precision"][i]) if known[i] else None,
            "threshold": threshold, "accepted": accepted, "decision": decision,
        })
        for j, reference in enumerate(gallery):
            score_rows.append({"query_path": row["relative_path"], "true_bag_id": row["target_id"],
                               "reference_bag_id": reference["target_id"],
                               "is_same": row["target_id"] == reference["target_id"],
                               "similarity": float(ranking["scores"][i, j])})
    same = np.array([r["is_same"] for r in score_rows], dtype=bool)
    scores = np.array([r["similarity"] for r in score_rows], dtype=np.float64)
    pairwise = pairwise_threshold_metrics(same, scores, [threshold])[0]
    return {"ranking": ranking, "selection": selection, "rank_rows": rank_rows,
            "similarity_rows": score_rows, "gallery": gallery, "queries": queries,
            "pairwise_metrics_at_selected_threshold": pairwise}


def save_validation_results(output: Path, dataset, cache, evaluation: dict, run_config: dict) -> dict:
    """Publish a complete local result atomically; an error is never success."""
    output = Path(output)
    if output.exists():
        raise ValueError("Output exists; choose a new run directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        ranking, selection = evaluation["ranking"], evaluation["selection"]
        metrics = {"schema": "carrier-proxy-baseline-v1", "status": "completed",
                   "scope": "validation_only_proxy_labels", "model_id": DEFAULT_MODEL,
                   "protocol_sha256": dataset.protocol_sha256,
                   "cache_key": cache.metadata["cache_key"],
                   "gallery_ids": len(evaluation["gallery"]),
                   "known_query_images": ranking["known_query_count"],
                   "unknown_query_images": ranking["unknown_query_count"],
                   "top1_accuracy_known": ranking["top1_accuracy"], "mAP_known": ranking["mAP"],
                   "threshold": selection["selected_threshold"],
                   "open_set_identification": selection["selected_metrics"],
                   "legacy_pairwise_at_same_threshold": evaluation["pairwise_metrics_at_selected_threshold"],
                   "threshold_fitted_on": "validation",
                   "selection_policy": selection["selection_policy"],
                   "threshold_metrics_are_calibration_results": True,
                   "test_evaluated": False, "test_embeddings_extracted": 0,
                   "head_training_executed": False, "proxy_is_physical_reid_accuracy": False}
        _csv(temporary / "similarity_results.csv", evaluation["similarity_rows"])
        _csv(temporary / "ranking_results.csv", evaluation["rank_rows"])
        _csv(temporary / "threshold_metrics.csv", selection["sweep_rows"])
        _csv(temporary / "retrieval_errors.csv", [
            {**r, "error_analysis_status": "visual_review_pending"}
            for r in evaluation["rank_rows"]
            if r["decision"] in {"known_misidentified", "known_rejected", "unknown_false_accept"}
        ], fields=[*evaluation["rank_rows"][0], "error_analysis_status"])
        _json(temporary / "metrics.json", metrics)
        _json(temporary / "threshold.json", {
            "threshold": selection["selected_threshold"], "split": "validation",
            "selection_policy": selection["selection_policy"],
            "protocol_sha256": dataset.protocol_sha256, "cache_key": cache.metadata["cache_key"],
            "model_metadata": cache.metadata["binding"]["model"],
            "test_used_for_selection": False,
        })
        _json(temporary / "run_config.json", run_config)
        _json(temporary / "dataset_hashes.json", dataset.hashes)
        _json(temporary / "cache_reference.json", cache.metadata)
        train_indices = [i for i, row in enumerate(cache.rows) if row["split"] == "train"]
        validation_indices = [i for i, row in enumerate(cache.rows) if row["split"] == "validation"]
        _json(temporary / "head_preparation.json", {
            "ready_for_head_implementation": True, "head_training_executed": False,
            "train_indices": train_indices, "validation_indices": validation_indices,
            "feature_input_choices": ["raw_cls", "normalized"],
            "cache_key": cache.metadata["cache_key"],
            "cache_directory": run_config["cache_directory"],
            "protocol_sha256": dataset.protocol_sha256,
            "phase2_training_contract_sha256": dataset.hashes["training_contract.json"],
            "phase2_train_id_order_sha256": dataset.hashes["train_id_order.json"],
            "phase2_train_manifest_sha256": dataset.hashes["train_manifest.csv"],
            "common_evaluator": "retrieval_metrics.py",
            "common_threshold_policy": THRESHOLD_SELECTION_POLICY,
            "test_remains_untouched": True,
            "loss_gradient_tests_still_required": True,
        })
        report = ["# DINOv2 Proxy Validation Baseline", "",
                  f"- Model: {DEFAULT_MODEL}; frozen Backbone; no Head training.",
                  f"- Known Top-1: {ranking['top1_accuracy']:.6f}; mAP: {ranking['mAP']:.6f}.",
                  f"- Validation threshold: {selection['selected_threshold']!r}.",
                  "- Threshold fitted/evaluated on Validation; Test was not used.",
                  "- Proxy labels do not establish airport physical Re-ID accuracy.", "",
                  "Open-set metrics use query-level identity TP/FP/FN. An accepted wrong known identity counts as both FP and FN.",
                  "FPIR = accepted unknown / all unknown; FNIR = known not correctly accepted / all known.",
                  "Unknowns are excluded from the closed-set Top-1/mAP denominator.", ""]
        (temporary / "report.md").write_text("\n".join(report), encoding="utf-8")
        files = {p.name: sha256_file(p) for p in sorted(temporary.iterdir()) if p.is_file()}
        _json(temporary / "artifact_hashes.json", files)
        if output.exists():
            raise ValueError("Output appeared during evaluation; not overwritten")
        temporary.rename(output)
        return metrics
    finally:
        if temporary.exists():
            import shutil
            shutil.rmtree(temporary)


def run(args) -> dict:
    import torch

    if args.batch_size < 1 or args.threads < 1:
        raise ValueError("batch-size and threads must be positive")
    threading = configure_torch_threads(args.threads)
    started = time.monotonic()
    dataset = load_phase2_dataset(args.phase2_dir, args.data_root)
    historical = [p for p in dataset.phase2_dir.parent.iterdir()
                  if p.is_dir() and p.name.startswith(("phase1-", "phase2-"))]
    output = ensure_output_directory(args.output_dir, dataset, *historical)
    cache_dir = ensure_output_directory(args.cache_dir, dataset, output, *historical, allow_existing=True)
    model_cache = ensure_output_directory(args.model_cache_dir, dataset, output, cache_dir,
                                          *historical, allow_existing=True)
    device = choose_device(args.device)
    versions = runtime_versions()
    snapshot, artifact, provenance = resolve_model(args.model_dir, args.revision, model_cache)
    model_metadata = {**artifact, "library_versions": versions, "torch_threading": threading}
    processor = Dinov2ImageProcessor()
    selected = dataset.rows_for("train", "validation")
    if any(r["split"] == "test" for r in selected):
        raise ValueError("Test extraction is prohibited")
    model, before = None, None
    if not cache_dir.exists():
        model = load_frozen_model(snapshot, device, revision=artifact["revision"], local_files_only=True)
        before = model_state_sha256(model)
    print(f"Device={device}; selected={len(selected)} Train/Validation images; Test extraction=0", flush=True)
    cache = extract_cached_embeddings(
        selected, dataset.data_root, cache_dir, processor, model, device, model_metadata,
        batch_size=args.batch_size, image_loader=read_representative_image,
        context_metadata={"protocol_sha256": dataset.protocol_sha256,
                          "split_manifest_sha256": dataset.hashes["split_manifest.csv"],
                          "extractor_code_sha256": sha256_file(Path(__file__).with_name("dinov2_features.py")),
                          "image_loader_code_sha256": sha256_file(Path(__file__).with_name("baseline_data.py")),
                          "selection": ["train", "validation"]},
        progress_callback=lambda current, total: print(f"CLS {current}/{total}", flush=True),
    )
    after = model_state_sha256(model) if model is not None else None
    if model is not None and (before != after or model.training
                              or any(p.requires_grad or p.grad is not None for p in model.parameters())):
        raise ValueError("Backbone state/gradient changed during inference")
    evaluation = evaluate_validation(dataset, cache)
    # Revalidate pinned data and every original SHA before publishing results.
    checked = load_phase2_dataset(args.phase2_dir, args.data_root)
    if checked.hashes != dataset.hashes:
        raise ValueError("Dataset changed during feature extraction")
    config = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "model_id": DEFAULT_MODEL, "model_snapshot": str(snapshot),
              "model_provenance": provenance, "model_metadata": model_metadata,
              "device": str(device), "threads": args.threads, "torch_threading": threading,
              "batch_size": args.batch_size,
              "preprocessing": processor.configuration, "augmentation": False,
              "backbone_frozen": True, "trainable_parameters": 0,
              "backbone_state_sha256_before": before, "backbone_state_sha256_after": after,
              "backbone_hash_verified_this_run": before is not None and before == after,
              "cache_directory": str(cache_dir), "cache_hit": cache.cache_hit,
              "rows_by_split": dict(Counter(r["split"] for r in cache.rows)),
              "code_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in
                              ("proxy_baseline.py", "baseline_data.py", "dinov2_features.py", "retrieval_metrics.py")},
              "feature_dim": 768, "dtype": "float32", "test_evaluated": False,
              "test_embeddings_extracted": 0, "elapsed_seconds": time.monotonic() - started}
    return save_validation_results(output, dataset, cache, evaluation, config)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-cache-dir", type=Path, default=Path("/workspace/model-cache/huggingface"))
    parser.add_argument("--model-dir", type=Path, help="Existing facebook/dinov2-base safetensors snapshot")
    parser.add_argument("--revision", help="Remote reference resolved to an immutable commit; local snapshots need a commit or weight hashes")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    try:
        metrics = run(parse_args(argv))
    except Exception as exc:
        print(f"Baseline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
