"""Synthetic recovery-gate proofs; no model or dataset inference is executed."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import proxy_baseline as baseline


def write_json(path, value):
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    source = tmp_path / "source.json"
    originals = [{"id":f"drive_{i}", "name":f"image_{i}.jpg", "bytes":1,
                  "relative_path":f"C01/session01/image_{i}.jpg", "source_label":"C01", "session":"session01"}
                 for i in range(850)]
    source_sha = write_json(source, {"files":originals})
    monkeypatch.setattr(baseline, "RECOVERED_SOURCE_MANIFEST_SHA256", source_sha)
    new = {"protocol.json":"a"*64, "training_contract.json":"b"*64, "review_inventory.csv":"c"*64}
    reviewed = {name:hashlib.sha256(name.encode()).hexdigest() for name in baseline.REVIEW_INPUT_SCHEMAS}
    proof = {"schema":"carrier-phase2-recovery-v1", "source_map_historical_sha_verified":True, "human_decisions_replayed":True,
             "no_unrecorded_human_approval":True, "historical_manifest_byte_equality_verified":False,
             "source_manifest_sha256":source_sha, "reconstructed_file_sha256":new,
             "current_review_inputs_sha256":reviewed}
    proof_path = tmp_path / "proof.json"
    proof_sha = write_json(proof_path, proof)
    document = {"schema":"mycarrier-recovery-contract-v1", "source_manifest_path":"source.json",
                "source_manifest_sha256":source_sha, "historical_protocol_sha256":baseline.FROZEN_PROTOCOL_SHA256,
                "model_input_splits":["train","validation"], "expected_protocol_sha256":new["protocol.json"],
                "expected_contract_sha256":new["training_contract.json"], "expected_inventory_sha256":new["review_inventory.csv"],
                "reconstruction_proof_path":"proof.json", "reconstruction_proof_sha256":proof_sha}
    contract_path = tmp_path / "contract.json"
    write_json(contract_path, document)
    inventory = [{"relative_path":row["relative_path"], "drive_file_id":row["id"], "original_name":row["name"],
                  "bytes":str(row["bytes"]), "source_label":row["source_label"], "session":row["session"]}
                 for row in originals]
    rows = [{"split":"train"} for _ in range(378)] + [{"split":"validation"} for _ in range(119)]
    dataset = SimpleNamespace(inventory_rows=inventory, rows_for=lambda *splits:rows,
                              hashes={"review_inputs/"+name:digest for name,digest in reviewed.items()})
    calls = []
    def loader(*args, **kwargs):
        calls.append((args,kwargs))
        return dataset
    monkeypatch.setattr(baseline,"load_phase2_dataset",loader)
    args = SimpleNamespace(phase2_dir=tmp_path/"phase2", data_root=tmp_path/"originals",
                           recovery_contract=contract_path, recovery_contract_sha256=None)
    return SimpleNamespace(args=args, source=source, proof=proof, proof_path=proof_path,
                           document=document, contract_path=contract_path, calls=calls, dataset=dataset)


def test_historical_default_keeps_loader_pins_unchanged(evidence):
    evidence.args.recovery_contract=None
    dataset, identity = baseline.load_run_dataset(evidence.args)
    assert dataset is evidence.dataset
    assert evidence.calls[0][1] == {}
    assert identity["dataset_identity"] == "historical_phase2_r08_verified"
    assert identity["historical_manifest_byte_equality_verified"] is True


def test_new_recovery_pins_need_bound_proof_and_authentic_source_map(evidence):
    dataset, identity = baseline.load_run_dataset(evidence.args)
    assert dataset is evidence.dataset
    assert evidence.calls[0][1] == {"expected_protocol_sha256":"a"*64,
                                   "expected_contract_sha256":"b"*64,
                                   "expected_inventory_sha256":"c"*64}
    assert identity["dataset_identity"] == "reconstructed_recovery_version"
    assert identity["historical_manifest_byte_equality_verified"] is False


def test_arbitrary_hash_configuration_without_proof_is_rejected(evidence):
    del evidence.document["reconstruction_proof_path"]
    write_json(evidence.contract_path,evidence.document)
    with pytest.raises(ValueError,match="evidence path"):
        baseline.load_run_dataset(evidence.args)
    assert not evidence.calls


@pytest.mark.parametrize("flag",["source_map_historical_sha_verified","human_decisions_replayed","no_unrecorded_human_approval"])
def test_unverified_human_or_source_claims_are_rejected(evidence,flag):
    evidence.proof[flag]=False
    evidence.document["reconstruction_proof_sha256"]=write_json(evidence.proof_path,evidence.proof)
    write_json(evidence.contract_path,evidence.document)
    with pytest.raises(ValueError,match="recorded human decisions"):
        baseline.load_run_dataset(evidence.args)
    assert not evidence.calls


def test_reconstruction_cannot_claim_exact_historical_manifest(evidence):
    evidence.proof["historical_manifest_byte_equality_verified"]=True
    evidence.document["reconstruction_proof_sha256"]=write_json(evidence.proof_path,evidence.proof)
    write_json(evidence.contract_path,evidence.document)
    with pytest.raises(ValueError,match="disclaim"):
        baseline.load_run_dataset(evidence.args)


def test_proof_file_bytes_are_authenticated(evidence):
    evidence.proof_path.write_text("{}")
    with pytest.raises(ValueError,match="proof SHA-256"):
        baseline.load_run_dataset(evidence.args)
    assert not evidence.calls


def test_original_source_map_bytes_are_authenticated(evidence):
    evidence.source.write_text('{"files":[]}')
    with pytest.raises(ValueError,match="source map bytes"):
        baseline.load_run_dataset(evidence.args)
    assert not evidence.calls


def test_proof_must_bind_each_reconstructed_input_hash(evidence):
    evidence.document["expected_inventory_sha256"]="d"*64
    write_json(evidence.contract_path,evidence.document)
    with pytest.raises(ValueError,match="review_inventory.csv"):
        baseline.load_run_dataset(evidence.args)
    assert not evidence.calls


def test_reconstructed_inventory_must_retain_original_drive_id(evidence):
    evidence.dataset.inventory_rows[0]["drive_file_id"]="invented-id"
    with pytest.raises(ValueError,match="Drive identity"):
        baseline.load_run_dataset(evidence.args)


def test_actual_human_review_csvs_must_match_replay_proof(evidence):
    evidence.dataset.hashes["review_inputs/id_reviews.csv"]="0"*64
    with pytest.raises(ValueError,match="human-decision proof"):
        baseline.load_run_dataset(evidence.args)


def test_test_input_cannot_be_enabled_by_recovery_contract(evidence):
    evidence.document["model_input_splits"]=["train","validation","test"]
    write_json(evidence.contract_path,evidence.document)
    with pytest.raises(ValueError,match="Train and Validation only"):
        baseline.load_run_dataset(evidence.args)
    assert not evidence.calls


def test_optional_recovery_contract_document_digest_is_checked(evidence):
    evidence.args.recovery_contract_sha256="0"*64
    with pytest.raises(ValueError,match="document SHA-256"):
        baseline.load_run_dataset(evidence.args)
    assert not evidence.calls
