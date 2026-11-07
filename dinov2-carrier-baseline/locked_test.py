#!/usr/bin/env python3
"""One-shot Test comparison of the already selected Baseline and Head.

No fitting, checkpoint search, threshold sweep, or augmentation is exposed. The
Phase 4 lock is historical evidence and is never rewritten by this entrypoint.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

from baseline_data import ensure_output_directory, read_representative_image
from dinov2_features import (Dinov2ImageProcessor, FeatureCache, choose_device,
                            extract_cached_embeddings, load_frozen_model,
                            model_artifact_metadata)
from head_study import (cache_file_hashes, load_saved_head, load_study_inputs,
                        project_features, write_csv, write_json)
from proxy_baseline import (configure_torch_threads, load_run_dataset,
                            model_state_sha256, runtime_versions, sha256_file)
from retrieval_metrics import open_set_metrics, rank_embeddings

LOCK_SHA256 = "46eb5178852170e1dbab613fd488ceb7f68ebff676469fb3c5eee23f13b5baeb"
BASELINE_THRESHOLD_SHA256 = "241e38c38cb5c23e99673937746301b3f7bd31308ad4de369e952cb6587e84f1"
SCHEMA = "carrier-locked-test-v1"
BACKUP_SCHEMA = "carrier-external-backup-verification-v1"


def read_json(path: Path) -> dict:
    def unique(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError("Duplicate JSON key")
            result[name] = value
        return result
    value = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    return value


def require_hash(path: Path, expected: str, description: str) -> str:
    path = Path(path)
    if not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
        raise ValueError("SHA-256 mismatch: " + description)
    return expected


def verify_backup(receipt_path: Path, required: dict[str, Path]) -> dict:
    """Verify actual externally fetched ZIP bytes, not just a success boolean."""
    receipt = read_json(receipt_path)
    digest = receipt.get("archive_sha256", "")
    if (receipt.get("schema") != BACKUP_SCHEMA
            or receipt.get("external_backup_verified") is not True
            or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
            or receipt.get("readback_sha256") != digest
            or not receipt.get("external_file_id")):
        raise ValueError("An external backup with SHA-256 readback is required")
    readback = Path(receipt.get("readback_local_path", ""))
    require_hash(readback, digest, "external backup readback ZIP")
    actual = {name: sha256_file(path) for name, path in required.items()}
    for name, expected in actual.items():
        if receipt.get("verified_files", {}).get(name) != expected:
            raise ValueError("External backup file binding mismatch: " + name)
    with zipfile.ZipFile(readback) as archive:
        if archive.testzip() is not None:
            raise ValueError("External backup ZIP CRC failure")
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate external backup ZIP entries")
        for name, expected in actual.items():
            if name not in archive.namelist() or hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError("External backup ZIP entry mismatch: " + name)
    return {"receipt_sha256": sha256_file(receipt_path),
            "external_file_id": receipt["external_file_id"],
            "archive_sha256": digest, "readback_sha256": digest,
            "external_backup_verified": True, "verified_files": actual}


def validate_test_rows(rows: list[dict], *, fixed_counts: bool = True) -> None:
    paths = [row["relative_path"] for row in rows]
    if not rows or len(paths) != len(set(paths)) or any(row["split"] != "test" for row in rows):
        raise ValueError("Test rows must be unique and Test-only")
    if any(row["role"] not in {"gallery", "query", "unknown_query"} for row in rows):
        raise ValueError("Test has an unexpected role")
    gallery = [row for row in rows if row["role"] == "gallery"]
    known = [row for row in rows if row["role"] == "query"]
    unknown = [row for row in rows if row["role"] == "unknown_query"]
    gallery_ids = {row["target_id"] for row in gallery}
    if (not gallery or not known or not unknown or len(gallery_ids) != len(gallery)
            or any(row["target_id"] not in gallery_ids for row in known)
            or any(row["target_id"] in gallery_ids for row in unknown)):
        raise ValueError("Test Gallery/known/unknown membership is invalid")
    if fixed_counts and (len(rows), len(gallery), len(known), len(unknown),
                          len({row["target_id"] for row in rows})) != (128, 19, 83, 26, 24):
        raise ValueError("Fixed Test 24 IDs/128 images/19 Gallery/83 known/26 unknown changed")


def evaluate_fixed(rows: list[dict], vectors: np.ndarray, threshold: float) -> dict:
    """Common pure ranking/identification evaluator at a PROVIDED threshold."""
    validate_test_rows(rows, fixed_counts=False)
    if len(vectors) != len(rows):
        raise ValueError("Feature count differs from fixed Test rows")
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    gi = [i for i, row in enumerate(rows) if row["role"] == "gallery"]
    qi = [i for i, row in enumerate(rows) if row["role"] != "gallery"]
    gallery = [rows[i] for i in gi]
    queries = [rows[i] for i in qi]
    gallery_ids = [row["target_id"] for row in gallery]
    ranking = rank_embeddings(vectors[gi], gallery_ids, vectors[qi],
                              [row["target_id"] for row in queries])
    opened = open_set_metrics(ranking["top1_scores"], ranking["top1_correct"],
                              ranking["is_known"], threshold)
    gallery_by_id = {row["target_id"]: row["relative_path"] for row in gallery}
    ranks, scores = [], []
    per_id = defaultdict(list)
    for i, row in enumerate(queries):
        known = bool(ranking["is_known"][i])
        if known != (row["role"] == "query"):
            raise ValueError("Known/unknown membership disagrees with fixed Test role")
        accepted = bool(ranking["top1_scores"][i] >= threshold)
        correct = bool(ranking["top1_correct"][i])
        if not known:
            decision = "unknown_false_accept" if accepted else "unknown_rejected"
        elif not accepted:
            decision = "known_rejected"
        else:
            decision = "known_correct" if correct else "known_misidentified"
        true_rank = (next(j + 1 for j, column in enumerate(ranking["order"][i])
                          if gallery_ids[column] == row["target_id"]) if known else None)
        ap = float(ranking["average_precision"][i]) if known else None
        if known:
            per_id[row["target_id"]].append((correct, ap))
        order = ranking["order"][i]
        ranks.append({"query_path": row["relative_path"], "source_label": row.get("source_label", ""),
            "true_bag_id": row["target_id"], "role": row["role"],
            "top1_predicted_bag_id": ranking["top1_ids"][i],
            "top1_gallery_path": gallery_by_id[ranking["top1_ids"][i]],
            "true_gallery_path": gallery_by_id.get(row["target_id"], ""),
            "top1_similarity": float(ranking["top1_scores"][i]),
            "top2_similarity": float(ranking["scores"][i, order[1]]) if len(order) > 1 else None,
            "correct": correct, "is_known": known, "true_identity_rank": true_rank,
            "average_precision": ap, "threshold": threshold, "accepted": accepted,
            "decision": decision})
        for j, reference in enumerate(gallery):
            scores.append({"query_path": row["relative_path"], "true_bag_id": row["target_id"],
                "reference_bag_id": reference["target_id"], "reference_path": reference["relative_path"],
                "is_same": row["target_id"] == reference["target_id"],
                "similarity": float(ranking["scores"][i, j])})
    identities = [{"target_id": name, "known_query_count": len(values),
                    "top1_accuracy": float(np.mean([v[0] for v in values])),
                    "mAP": float(np.mean([v[1] for v in values]))}
                  for name, values in sorted(per_id.items())]
    metrics = {"status": "completed", "scope": "locked_independent_test_proxy_labels",
        "top1_accuracy_known": ranking["top1_accuracy"], "mAP_known": ranking["mAP"],
        "macro_top1_known": float(np.mean([row["top1_accuracy"] for row in identities])),
        "macro_mAP_known": float(np.mean([row["mAP"] for row in identities])),
        "threshold": threshold, "open_set_identification": opened,
        "gallery_ids": len(gallery), "query_images": len(queries),
        "known_query_images": ranking["known_query_count"],
        "unknown_query_images": ranking["unknown_query_count"],
        "threshold_fitted_on": "validation", "threshold_retuned_on_test": False,
        "model_selected_on_test": False, "head_training_executed": False,
        "backbone_training_executed": False, "test_evaluated": True,
        "proxy_is_physical_reid_accuracy": False,
        "mAP_definition": "known-query mean reciprocal true-ID rank; one prototype per Gallery ID"}
    return {"metrics": metrics, "rank_rows": ranks, "similarity_rows": scores,
            "per_identity_rows": identities}


def claim_run(ledger: Path, record: dict) -> None:
    """An existing ledger blocks retry even when another output path is chosen."""
    ledger.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(ledger, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ValueError("Test one-shot ledger already exists; reuse saved results, never rerun") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_ledger(path: Path, record: dict) -> None:
    temporary = path.with_name(path.name + ".update")
    write_json(temporary, record)
    os.replace(temporary, path)


def preflight(args):
    require_hash(args.candidate_lock, LOCK_SHA256, "historical Phase 4 candidate lock")
    lock = read_json(args.candidate_lock)
    required = {"selected/head.safetensors": args.selected_dir / "head.safetensors",
                "selected/config.json": args.selected_dir / "config.json",
                "selected/threshold.json": args.selected_dir / "threshold.json",
                "test-candidate-lock.json": args.candidate_lock,
                "baseline/threshold.json": args.baseline_dir / "threshold.json"}
    for name, key in (("selected/head.safetensors", "head_weights_sha256"),
                      ("selected/config.json", "head_config_sha256"),
                      ("selected/threshold.json", "threshold_sha256")):
        require_hash(required[name], lock[key], name)
    require_hash(required["baseline/threshold.json"], BASELINE_THRESHOLD_SHA256, "Baseline threshold")
    backup = verify_backup(args.backup_receipt, required)
    dataset, identity, original_cache, baseline_metrics, _, _ = load_study_inputs(args)
    config = read_json(args.selected_dir / "config.json")
    baseline_config = read_json(args.baseline_dir / "run_config.json")
    head_threshold = read_json(args.selected_dir / "threshold.json")
    baseline_threshold = read_json(args.baseline_dir / "threshold.json")
    if args.cache_dir.resolve() != Path(config["source_cache_directory"]).resolve():
        raise ValueError("Original source cache location changed; cannot relocate the one-shot ledger")
    if (lock["protocol_sha256"] != dataset.protocol_sha256
            or lock["split_manifest_sha256"] != dataset.hashes["split_manifest.csv"]
            or lock["source_cache_key"] != original_cache.metadata["cache_key"]
            or config["phase2_hashes"] != dataset.hashes
            or config["source_cache_file_sha256"] != cache_file_hashes(args.cache_dir)):
        raise ValueError("Phase 4 source protocol/split/cache binding changed")
    processor = Dinov2ImageProcessor()
    versions = runtime_versions()
    if (config["model_metadata"] != baseline_config["model_metadata"]
            or config["preprocessing"] != lock["preprocessing"]
            or config["preprocessing"] != processor.configuration
            or versions != config["runtime_versions"]):
        raise ValueError("Model/preprocessing/runtime provenance differs from locked experiment")
    if any(sha256_file(Path(__file__).with_name(name)) != digest
           for name, digest in config["code_sha256"].items()):
        raise ValueError("Original Phase 4 shared code changed")
    for threshold in (head_threshold, baseline_threshold):
        if threshold.get("split") != "validation" or threshold.get("test_used_for_selection") is not False:
            raise ValueError("Threshold must have been fitted on Validation only")
    if (head_threshold["threshold"] != lock["threshold"]
            or head_threshold["head_weights_sha256"] != lock["head_weights_sha256"]
            or baseline_threshold["threshold"] != baseline_metrics["threshold"]):
        raise ValueError("Locked thresholds changed")
    for field in ("architecture", "loss", "seed", "best_epoch"):
        if config[field] != lock["selected_trial"][field]:
            raise ValueError("Selected Head differs from locked candidate")
    rows = dataset.rows_for("test")
    validate_test_rows(rows)
    snapshot = args.model_dir or Path(baseline_config["model_snapshot"])
    artifact = model_artifact_metadata(snapshot, config["model_metadata"]["revision"])
    if any(artifact.get(k) != config["model_metadata"].get(k) for k in artifact):
        raise ValueError("Actual Backbone checkpoint/config differs from locked model")
    protected = [args.selected_dir, args.baseline_dir, args.cache_dir, snapshot,
                 Path(__file__).resolve().parent.parent, args.backup_receipt,
                 Path(read_json(args.backup_receipt)["readback_local_path"])]
    output = ensure_output_directory(args.output_dir, dataset, *protected)
    for parent in (output, *output.parents):
        if parent.is_symlink():
            raise ValueError("Output parent symlink is not allowed")
    model_metadata = config["model_metadata"]
    frozen_inputs = {str(path.resolve()): sha256_file(path) for path in required.values()}
    for name, digest in cache_file_hashes(args.cache_dir).items():
        frozen_inputs[str((args.cache_dir / name).resolve())] = digest
    # This ledger location is tied to the authenticated source cache, not the
    # chosen Test output directory. Changing --output-dir cannot bypass it.
    ledger_key = hashlib.sha256((LOCK_SHA256 + lock["split_manifest_sha256"]).encode()).hexdigest()
    ledger = args.cache_dir.resolve().parent / (".locked-test-" + ledger_key[:24] + ".json")
    if ledger.exists():
        raise ValueError("Test one-shot ledger already exists; no new Test inference is allowed")
    return dataset, identity, rows, snapshot, model_metadata, processor, lock, backup, output, ledger, frozen_inputs


def run(args) -> dict:
    started = time.monotonic()
    if not args.authorized_final_test:
        raise ValueError("Explicit --authorized-final-test is required")
    if args.threads != 4 or args.batch_size != 8:
        raise ValueError("Use locked CPU provenance threads=4 and batch-size=8")
    threading = configure_torch_threads(args.threads)
    device = choose_device(args.device)
    if device.type != "cpu":
        raise ValueError("The locked source cache provenance uses CPU float32")
    dataset, identity, rows, snapshot, metadata, processor, lock, backup, output, ledger, frozen_inputs = preflight(args)
    preconditions = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "preflight_passed", "candidate_lock_sha256": LOCK_SHA256,
        "protocol_sha256": dataset.protocol_sha256, "phase2_hashes": dataset.hashes,
        "fixed_test_counts": dict(Counter(row["role"] for row in rows)),
        "test_rows_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "head_weights_sha256": lock["head_weights_sha256"],
        "head_threshold": lock["threshold"],
        "baseline_threshold": read_json(args.baseline_dir / "threshold.json")["threshold"],
        "model_metadata": metadata, "preprocessing": processor.configuration,
        "device": str(device), "torch_threading": threading, "batch_size": args.batch_size,
        "backup": backup, "input_file_sha256": frozen_inputs, **identity,
        "code_sha256": sha256_file(Path(__file__)), "output_directory": str(output),
        "user_authorized_final_test": True, "model_or_threshold_tuning_allowed": False}
    claim_run(ledger, {**preconditions, "status": "claimed", "inference_started": False})
    state = {**preconditions, "status": "claimed", "inference_started": False}
    try:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "preconditions.json", preconditions)
        model = load_frozen_model(snapshot, device, revision=metadata["revision"], local_files_only=True)
        before = model_state_sha256(model)
        expected_state = read_json(args.baseline_dir / "run_config.json")["backbone_state_sha256_before"]
        if before != expected_state:
            raise ValueError("Loaded Backbone tensor state differs from original Baseline")
        head = load_saved_head(args.selected_dir, device)
        head.requires_grad_(False)
        head_before = model_state_sha256(head)
        state.update(status="inference_started", inference_started=True)
        write_ledger(ledger, state)
        cache = extract_cached_embeddings(rows, dataset.data_root, output / "test-cls-cache",
            processor, model, device, metadata, batch_size=args.batch_size,
            image_loader=read_representative_image,
            context_metadata={**identity, "selection": ["test"],
                "protocol_sha256": dataset.protocol_sha256,
                "split_manifest_sha256": dataset.hashes["split_manifest.csv"],
                "candidate_lock_sha256": LOCK_SHA256,
                "extractor_code_sha256": sha256_file(Path(__file__).with_name("dinov2_features.py")),
                "image_loader_code_sha256": sha256_file(Path(__file__).with_name("baseline_data.py"))},
            progress_callback=lambda current, total: print(f"Locked Test CLS {current}/{total}", flush=True))
        if cache.cache_hit:
            raise ValueError("A one-shot Test run must not silently reuse an existing Test cache")
        after = model_state_sha256(model)
        if before != after or model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
            raise ValueError("Backbone state/freeze/gradient changed")
        projected = project_features(head, cache.normalized, device)
        head_after = model_state_sha256(head)
        if head_before != head_after or any(p.requires_grad or p.grad is not None for p in head.parameters()):
            raise ValueError("Locked Head changed during Test projection")
        np.savez_compressed(output / "head-test-projections.npz", normalized=projected)
        summary = {}
        for name, vectors, threshold in (
                ("baseline", cache.normalized, preconditions["baseline_threshold"]),
                ("head", projected, preconditions["head_threshold"])):
            result = evaluate_fixed(rows, vectors, threshold)
            directory = output / name
            directory.mkdir()
            result["metrics"].update(model=name, protocol_sha256=dataset.protocol_sha256,
                split_manifest_sha256=dataset.hashes["split_manifest.csv"],
                candidate_lock_sha256=LOCK_SHA256, test_embeddings_extracted=len(rows))
            write_json(directory / "metrics.json", result["metrics"])
            write_csv(directory / "ranking_results.csv", result["rank_rows"])
            write_csv(directory / "similarity_results.csv", result["similarity_rows"])
            write_csv(directory / "per_identity.csv", result["per_identity_rows"])
            errors = [r for r in result["rank_rows"] if r["decision"] in
                      {"known_misidentified", "known_rejected", "unknown_false_accept"}]
            write_csv(directory / "retrieval_errors.csv", errors, fields=list(result["rank_rows"][0]))
            summary[name] = result["metrics"]
        checked, checked_identity = load_run_dataset(args)
        if checked.hashes != dataset.hashes or checked_identity != identity:
            raise ValueError("Dataset changed during Test")
        for path, digest in frozen_inputs.items():
            require_hash(Path(path), digest, "preserved input " + path)
        integrity = {"backbone_state_sha256_before": before, "backbone_state_sha256_after": after,
            "head_state_sha256_before": head_before, "head_state_sha256_after": head_after,
            "backbone_frozen": True, "backbone_gradient_count": 0,
            "head_frozen": True, "head_gradient_count": 0,
            "original_inputs_unchanged": True, "original_phase2_hashes_unchanged": True,
            "test_feature_extraction_count": 1, "shared_cls_between_models": True,
            "test_embeddings_extracted": len(rows), "threshold_tuning_executed": False,
            "head_training_executed": False, "elapsed_seconds": time.monotonic() - started}
        write_json(output / "integrity.json", integrity)
        write_json(output / "summary.json", {"schema": SCHEMA, "status": "completed",
            "models": summary, "integrity": integrity, "external_backup_verified": True})
        comparison = []
        for name, metrics in summary.items():
            comparison.append({"model": name, "top1_accuracy_known": metrics["top1_accuracy_known"],
                "mAP_known": metrics["mAP_known"], "threshold": metrics["threshold"],
                **{k: metrics["open_set_identification"][k] for k in
                   ("precision", "recall", "f1", "fpir", "fnir", "tp", "fp", "fn", "tn")}})
        write_csv(output / "comparison.csv", comparison)
        hashes = {str(path.relative_to(output)): sha256_file(path)
                  for path in sorted(output.rglob("*")) if path.is_file()}
        write_json(output / "artifact_hashes.json", hashes)
        # Re-read each saved artifact before the final completion marker.
        for name, digest in hashes.items():
            require_hash(output / name, digest, "saved Test artifact " + name)
        state.update(status="completed", test_evaluated=True,
                     artifact_hashes_sha256=sha256_file(output / "artifact_hashes.json"), integrity=integrity)
        write_json(output / "COMPLETED.json", state)
        write_ledger(ledger, state)
        return {"status": "completed", "output_directory": str(output),
                "one_shot_ledger": str(ledger), "models": summary}
    except BaseException as exc:
        state.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                     rerun_automatically_allowed=False)
        write_ledger(ledger, state)
        if output.is_dir():
            write_json(output / "FAILURE.json", state)
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("phase2-dir", "data-root", "cache-dir", "baseline-dir", "selected-dir",
                 "candidate-lock", "backup-receipt", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--recovery-contract", type=Path)
    parser.add_argument("--recovery-contract-sha256")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--authorized-final-test", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    try:
        result = run(parse_args(argv))
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except Exception as exc:
        print(f"Locked Test failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
