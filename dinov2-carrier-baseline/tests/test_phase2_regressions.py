"""Integration regressions use synthetic records, never real-data approvals."""
import csv
import hashlib
import json

import numpy as np
import pytest

from test_phase2_protocol import arrays, relation, reservation_rows, rows_for, run
from split_dataset import validate_training_contract


def test_required_hard_negative_cannot_be_dropped_even_if_array_hash_is_updated(tmp_path):
    rows = rows_for(["A", "B"], product="same_model")
    output, _ = run(tmp_path, rows, [relation(rows, "A", "B", "confirmed_distinct")])
    _, matrices = arrays(output)
    matrices["hard_negative"][:] = False
    np.savez_compressed(output / "train_relations.npz", **matrices)
    contract_path = output / "training_contract.json"
    contract = json.loads(contract_path.read_text())
    contract["files"]["train_relations.npz"] = hashlib.sha256((output / "train_relations.npz").read_bytes()).hexdigest()
    contract_path.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="Hard Negative"):
        validate_training_contract(output)


def test_physical_evaluation_identity_cannot_reappear_in_proxy_training(tmp_path):
    rows = rows_for(["A", "B"], product="same_model")
    pair = relation(rows, "A", "B", "confirmed_same")
    for row in rows:
        if row["target_id"] == "proxy:B":
            row.update(review_state="verified_physical", target_id="physical:B")
    output, summary = run(tmp_path, rows, [pair])
    with (output / "split_manifest.csv").open(encoding="utf-8-sig") as f:
        proxy = [r for r in csv.DictReader(f) if r["protocol"] == "proxy_listing_v1"]
    assert proxy and {r["role"] for r in proxy} == {"physical_evaluation_group_reserved"}
    assert json.loads((output / "train_id_order.json").read_text())["ids"] == []
    assert not summary["proxy_ready"]


def test_five_placeholder_names_cannot_reserve_one_source_five_times(tmp_path):
    rows = rows_for(["A"])
    _, holds = reservation_rows()
    for hold in holds:
        hold["source_labels"] = "CA"
        hold["source_state"] = "existing"
    with pytest.raises(ValueError, match="five distinct"):
        run(tmp_path, rows, holdouts=holds)


def test_formal_physical_readiness_requires_explicit_independent_sessions(tmp_path):
    rows = rows_for([str(i) for i in range(120)])
    for i, row in enumerate(rows):
        row.update(review_state="verified_physical", target_id=row["target_id"].replace("proxy:", "physical:"),
                   evidence_tier="source_verified", capture_session_id="capture_A" if i % 2 == 0 else "capture_B",
                   independent_session_verified="yes")
    _, summary = run(tmp_path, rows)
    assert summary["physical_reid_ready"] is True
    assert summary["proxy_ready"] is False
    assert summary["physical_aux_ready"] is False
    missing = tmp_path / "missing_session_evidence"
    missing.mkdir()
    for row in rows:
        row["independent_session_verified"] = ""
    _, summary = run(missing, rows)
    assert summary["physical_reid_ready"] is False
    assert any("independent_session" in reason for reason in summary["block_reasons"]["physical_reid"])


def test_static_invalid_anchor_counts_are_not_claimed_as_batch_execution(tmp_path):
    rows = rows_for(["A", "B"], product="same_model")
    _, summary = run(tmp_path, rows, [relation(rows, "A", "B", "possible_same")])
    anchors = summary["static_anchor_summary"]
    assert anchors == {"sample_count": 4, "without_positive": 0, "without_negative": 4,
                       "potential_valid_anchors": 0, "actual_batches_evaluated": False}
    assert not summary["loss_gradient_tested"]
    assert not summary["proxy_ready"]


def test_cross_label_nonduplicate_review_does_not_resolve_identity_question(tmp_path):
    rows = rows_for([str(i) for i in range(120)])
    pair = relation(rows, "0", "1", "unreviewed", product_relation="same", image_relation="not_duplicate")
    _, summary = run(tmp_path, rows, [pair])
    assert not summary["proxy_ready"]
    assert "selected_images_have_unreviewed_candidate_relations" in summary["block_reasons"]["proxy"]
    # Holding readiness is separate from inventing an uncertain relation/mask.
    assert summary["relation_counts"]["accepted_identity_pairs"]["uncertain_excluded"] == 0
