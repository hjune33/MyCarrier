"""Synthetic final-Test contracts: no real Test inputs or model are read here."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
import torch

import locked_test as locked
from dinov2_features import FeatureCache


def toy():
    records = [("gallery", "B", "gb"), ("gallery", "A", "ga"),
               ("query", "A", "qa"), ("query", "B", "qb-wrong"),
               ("query", "A", "qa-rejected"),
               ("unknown_query", "U", "qu-accepted"),
               ("unknown_query", "V", "qv-rejected")]
    rows = [{"relative_path": path, "role": role, "split": "test",
             "target_id": target, "source_label": target}
            for role, target, path in records]
    vectors = np.asarray([[0, 1], [1, 0], [1, 0], [1, 0], [.6, .8],
                          [1, 0], [-1, -1]], dtype=np.float32)
    return rows, vectors


def test_fixed_metrics_count_wrong_known_as_false_positive_and_false_negative():
    rows, vectors = toy()
    before = vectors.copy()
    result = locked.evaluate_fixed(rows, vectors, .9)
    metrics = result["metrics"]
    opened = metrics["open_set_identification"]
    assert metrics["top1_accuracy_known"] == pytest.approx(1 / 3)
    assert metrics["mAP_known"] == pytest.approx(2 / 3)
    assert [opened[k] for k in ("tp", "fp", "fn", "tn")] == [1, 2, 2, 1]
    for key in ("precision", "recall", "f1"):
        assert opened[key] == pytest.approx(1 / 3)
    assert opened["fpir"] == .5
    assert opened["fnir"] == pytest.approx(2 / 3)
    assert opened["known_misidentified"] == 1
    assert opened["known_rejected"] == 1
    assert metrics["threshold"] == .9
    assert not metrics["threshold_retuned_on_test"]
    assert not metrics["model_selected_on_test"]
    assert np.array_equal(vectors, before)
    assert len(result["similarity_rows"]) == 5 * 2
    assert [row["decision"] for row in result["rank_rows"]] == [
        "known_correct", "known_misidentified", "known_rejected",
        "unknown_false_accept", "unknown_rejected"]
    assert result["rank_rows"][-1]["average_precision"] is None


def test_exact_score_threshold_is_accepted_and_ties_use_identity_order():
    rows, vectors = toy()
    result = locked.evaluate_fixed(rows, vectors, 1)
    assert result["rank_rows"][0]["accepted"] is True
    vectors[2] = [1, 1]
    result = locked.evaluate_fixed(rows, vectors, .5)
    assert result["rank_rows"][0]["top1_predicted_bag_id"] == "A"
    assert result["rank_rows"][0]["top1_gallery_path"] == "ga"
    assert result["rank_rows"][0]["true_identity_rank"] == 1


@pytest.mark.parametrize("mutation", ["train", "unknown-in-gallery", "missing-known", "duplicate-path", "bad-role"])
def test_partition_errors_never_become_reported_test_metrics(mutation):
    rows, vectors = toy()
    if mutation == "train":
        rows[-1]["split"] = "train"
    elif mutation == "unknown-in-gallery":
        rows[-1]["target_id"] = "A"
    elif mutation == "missing-known":
        rows[2]["target_id"] = "absent"
    elif mutation == "duplicate-path":
        rows[-1]["relative_path"] = rows[0]["relative_path"]
    else:
        rows[-1]["role"] = "ignored"
    with pytest.raises(ValueError):
        locked.evaluate_fixed(rows, vectors, .9)


def test_real_run_count_gate_cannot_accept_synthetic_or_truncated_partition():
    rows, _ = toy()
    with pytest.raises(ValueError, match="Fixed Test"):
        locked.validate_test_rows(rows)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), "invalid"])
def test_nonfinite_threshold_rejected(threshold):
    rows, vectors = toy()
    with pytest.raises(ValueError):
        locked.evaluate_fixed(rows, vectors, threshold)


def backup(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    required = {}
    for name in ("selected/head.safetensors", "selected/config.json", "selected/threshold.json",
                 "test-candidate-lock.json", "baseline/threshold.json"):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic fixture " + name)
        required[name] = path
    archive = tmp_path / "fetched.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name, path in required.items():
            z.write(path, name)
    digest = locked.sha256_file(archive)
    receipt = {"schema": locked.BACKUP_SCHEMA, "external_backup_verified": True,
        "archive_sha256": digest, "readback_sha256": digest,
        "external_file_id": "synthetic-only-no-service-call", "readback_local_path": str(archive),
        "verified_files": {name: locked.sha256_file(path) for name, path in required.items()}}
    path = tmp_path / "receipt.json"
    locked.write_json(path, receipt)
    return path, receipt, required


def test_backup_verifies_actual_fetched_zip_and_each_locked_entry(tmp_path):
    path, receipt, required = backup(tmp_path)
    evidence = locked.verify_backup(path, required)
    assert evidence["external_backup_verified"] is True
    assert evidence["archive_sha256"] == receipt["archive_sha256"]
    assert len(evidence["verified_files"]) == 5


@pytest.mark.parametrize("mutation", ["false-status", "digest", "missing-id", "input-tamper", "archive-tamper", "entry-tamper"])
def test_backup_failure_or_tamper_is_not_success(tmp_path, mutation):
    path, receipt, required = backup(tmp_path)
    if mutation == "false-status":
        receipt["external_backup_verified"] = False
    elif mutation == "digest":
        receipt["readback_sha256"] = "0" * 64
    elif mutation == "missing-id":
        receipt["external_file_id"] = ""
    elif mutation == "input-tamper":
        next(iter(required.values())).write_text("changed")
    elif mutation == "archive-tamper":
        with Path(receipt["readback_local_path"]).open("ab") as f:
            f.write(b"changed")
    else:
        with zipfile.ZipFile(receipt["readback_local_path"], "w") as z:
            for name, value in required.items():
                z.writestr(name, b"changed" if name.endswith("safetensors") else value.read_bytes())
        receipt["archive_sha256"] = receipt["readback_sha256"] = locked.sha256_file(Path(receipt["readback_local_path"]))
    locked.write_json(path, receipt)
    with pytest.raises(ValueError):
        locked.verify_backup(path, required)


def test_one_shot_ledger_rejects_replay_and_preserves_original(tmp_path):
    path = tmp_path / "ledger.json"
    locked.claim_run(path, {"inference_started": True})
    before = path.read_bytes()
    with pytest.raises(ValueError, match="one-shot ledger"):
        locked.claim_run(path, {"inference_started": False})
    assert path.read_bytes() == before


def test_duplicate_json_keys_cannot_override_failed_backup(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"external_backup_verified":false,"external_backup_verified":true}')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        locked.read_json(path)


def test_hash_pin_blocks_changed_candidate_before_any_dataset_read(tmp_path, monkeypatch):
    path = tmp_path / "lock.json"
    path.write_text("{}")
    monkeypatch.setattr(locked, "load_study_inputs", lambda _: pytest.fail("Dataset read before lock verification"))
    with pytest.raises(ValueError, match="historical Phase 4"):
        locked.preflight(SimpleNamespace(candidate_lock=path))


def test_unauthorized_call_never_enters_preflight(monkeypatch):
    monkeypatch.setattr(locked, "preflight", lambda _: pytest.fail("Unauthorized preflight"))
    with pytest.raises(ValueError, match="authorized-final-test"):
        locked.run(SimpleNamespace(authorized_final_test=False))


def test_failed_inference_consumes_ledger_and_records_failure(tmp_path, monkeypatch):
    rows, _ = toy()
    dataset = SimpleNamespace(protocol_sha256="a" * 64, hashes={"split_manifest.csv": "b" * 64},
                              data_root=tmp_path / "source")
    selected = tmp_path / "selected"
    baseline = tmp_path / "baseline"
    selected.mkdir()
    baseline.mkdir()
    locked.write_json(baseline / "threshold.json", {"threshold": .9})
    output = tmp_path / "result"
    ledger = tmp_path / "ledger.json"
    lock = {"head_weights_sha256": "c" * 64, "threshold": .8}
    metadata = {"revision": "d" * 40}
    monkeypatch.setattr(locked, "configure_torch_threads", lambda _: {"inter_op": 1, "intra_op": 4})
    monkeypatch.setattr(locked, "preflight", lambda _: (dataset, {}, rows, tmp_path / "model", metadata,
        SimpleNamespace(configuration={"synthetic": True}), lock, {}, output, ledger, {}))
    backbone = torch.nn.Linear(2, 2).requires_grad_(False).eval()
    locked.write_json(baseline / "run_config.json", {"backbone_state_sha256_before": locked.model_state_sha256(backbone)})
    monkeypatch.setattr(locked, "load_frozen_model", lambda *a, **k: backbone)
    monkeypatch.setattr(locked, "load_saved_head", lambda *a, **k: torch.nn.Linear(2, 2).eval())
    calls = []
    def fail_extraction(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("synthetic interrupted inference")
    monkeypatch.setattr(locked, "extract_cached_embeddings", fail_extraction)
    args = SimpleNamespace(authorized_final_test=True, threads=4, batch_size=8, device="cpu",
                           baseline_dir=baseline, selected_dir=selected)
    with pytest.raises(RuntimeError, match="synthetic interrupted"):
        locked.run(args)
    assert calls == [1]
    assert locked.read_json(ledger)["inference_started"] is True
    assert locked.read_json(ledger)["status"] == "failed"
    assert not (output / "COMPLETED.json").exists()
    assert (output / "FAILURE.json").is_file()
    with pytest.raises(ValueError, match="one-shot ledger"):
        locked.run(args)
    assert calls == [1]
