"""Pure protocol fixtures; synthetic labels/evidence do not approve real photos."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from split_dataset import build_protocol, validate_training_contract


def rows_for(labels, *, product=None):
    rows = []
    for label in labels:
        for view in range(2):
            path = f"C{label}/session01/view{view}.jpg"
            digest = hashlib.sha256(path.encode()).hexdigest()
            rows.append({"relative_path": path, "source_label": f"C{label}", "session": "session01",
                         "sha256": digest, "pixel_sha256": digest, "view_pixel_sha256": digest,
                         "review_state": "provisional_listing", "target_id": "proxy:" + label,
                         "product_model_id": product or "model_" + label, "evidence_tier": "folder_reviewed",
                         "source_type": "fixture_only"})
    return rows


def reservation_rows():
    rows = []
    holds = []
    for index in range(2):
        row = rows_for([f"900{index}"])[0]
        row.update(review_state="review_required", target_id="")
        rows.append(row)
        holds.append({"aux_id": f"aux{index}", "source_labels": row["source_label"], "video_ids": "",
                      "source_state": "existing",
                      "reservation_status": "reserved", "reviewer": "fixture_only", "reviewed_at": "2026-11-02",
                      "evidence": "Synthetic reservation for software test", "capture_status": "pending"})
    for index in range(2, 5):
        holds.append({"aux_id": f"aux{index}", "source_labels": "", "video_ids": "",
                      "source_state": "awaiting_photos", "reservation_status": "reserved",
                      "reviewer": "fixture_only", "reviewed_at": "2026-11-02",
                      "evidence": "Synthetic future suitcase registration, no photos yet", "capture_status": "pending"})
    return rows, holds


def relation(rows, a, b, identity="unreviewed", **kwargs):
    left = next(r for r in rows if r["target_id"] == "proxy:" + a)
    right = next(r for r in rows if r["target_id"] == "proxy:" + b)
    return {"left_path": left["relative_path"], "right_path": right["relative_path"],
            "identity_relation": identity, "product_relation": "unknown", "source_relation": "unknown",
            "image_relation": "not_duplicate", "reviewed": True, "reviewer": "fixture_only",
            "evidence": "Synthetic pair test, no actual data judgment", **kwargs}


def run(tmp_path, rows, relations=(), holdouts=None, evaluation=(), context=None):
    output = tmp_path / "protocol"
    output.mkdir()
    extra, default_holds = reservation_rows()
    summary = build_protocol(rows + extra, list(relations), default_holds if holdouts is None else holdouts,
                             list(evaluation), output, context=context)
    return output, summary


def arrays(output):
    ids = json.loads((output / "train_id_order.json").read_text())["ids"]
    with np.load(output / "train_relations.npz") as data:
        return ids, {k: data[k].copy() for k in data.files}


def test_same_product_distinct_instances_are_hard_negatives(tmp_path):
    rows = rows_for(["A", "B"], product="same_model")
    output, _ = run(tmp_path, rows, [relation(rows, "A", "B", "confirmed_distinct")])
    ids, data = arrays(output)
    assert ids == ["proxy:A", "proxy:B"]
    assert data["negative_allowed"][0, 1] and data["hard_negative"][0, 1]
    assert not data["uncertain"].any()


def test_product_and_leakage_membership_do_not_mask_negatives(tmp_path):
    rows = rows_for(["A", "B"], product="same_model")
    output, _ = run(tmp_path, rows)
    ids, data = arrays(output)
    assert len(ids) == 2 and data["negative_allowed"][0, 1]
    assert not data["hard_negative"].any()


def test_uncertainty_is_not_transitive_and_distinct_edge_survives(tmp_path):
    rows = rows_for(["A", "B", "C"], product="same_model")
    pairs = [relation(rows, "A", "B", "possible_same"), relation(rows, "B", "C", "possible_same"),
             relation(rows, "A", "C", "confirmed_distinct")]
    output, summary = run(tmp_path, rows, pairs)
    ids, data = arrays(output)
    index = {label: ids.index("proxy:" + label) for label in ("A", "B", "C")}
    assert data["uncertain"][index["A"], index["B"]]
    assert data["uncertain"][index["B"], index["C"]]
    assert not data["uncertain"][index["A"], index["C"]]
    assert data["negative_allowed"][index["A"], index["C"]]
    assert data["hard_negative"][index["A"], index["C"]]
    assert summary["static_anchor_summary"]["actual_batches_evaluated"] is False


def test_confirmed_same_aliases_propagate_uncertainty_without_scope_upgrade(tmp_path):
    rows = rows_for(["A", "B", "C"], product="same_model")
    output, _ = run(tmp_path, rows, [relation(rows, "A", "B", "confirmed_same"),
                                   relation(rows, "B", "C", "possible_same")])
    aliases = json.loads((output / "graph_groups.json").read_text())["identity_aliases"]
    assert aliases["proxy:A"] == ["proxy:A", "proxy:B"]
    ids, data = arrays(output)
    assert ids == ["proxy:A", "proxy:C"]
    assert data["uncertain"][0, 1] and not data["negative_allowed"][0, 1]
    with (output / "train_manifest.csv").open(encoding="utf-8-sig") as stream:
        assert {r["review_state"] for r in csv.DictReader(stream)} == {"provisional_listing"}


def test_same_and_distinct_conflict_fails(tmp_path):
    rows = rows_for(["A", "B"])
    with pytest.raises(ValueError, match="distinct"):
        run(tmp_path, rows, [relation(rows, "A", "B", "confirmed_same"), relation(rows, "A", "B", "confirmed_distinct")])


def test_uncertain_candidates_cannot_both_be_retained(tmp_path):
    rows = rows_for(["A", "B"])
    with pytest.raises(ValueError, match="compete"):
        run(tmp_path, rows, [relation(rows, "A", "B", "possible_same")], evaluation=[
            {"target_id": "proxy:A", "selection": "retain"}, {"target_id": "proxy:B", "selection": "retain"}])


def test_default_evaluation_hold_does_not_merge_positives(tmp_path):
    rows = rows_for(["A", "B"], product="same_model")
    output, summary = run(tmp_path, rows, [relation(rows, "A", "B", "possible_same")])
    held = json.loads((output / "protocol.json").read_text())["analyses"]["proxy_listing_v1"]["evaluation_held_labels"]
    assert set(held) == {"proxy:A", "proxy:B"}
    assert len(json.loads((output / "train_id_order.json").read_text())["ids"]) == 2
    assert summary["proxy_ready"] is False


def test_pure_different_views_remain_but_explicit_repeats_are_represented(tmp_path):
    rows = rows_for(["A"])
    pair = {"left_path": rows[0]["relative_path"], "right_path": rows[1]["relative_path"], "reviewed": True,
            "identity_relation": "unreviewed", "image_relation": "different_view"}
    output, _ = run(tmp_path, rows, [pair])
    with (output / "split_manifest.csv").open(encoding="utf-8-sig") as f:
        assert not any(r["role"] == "repeated_view_representative_not_selected" for r in csv.DictReader(f))
    other = tmp_path / "other"; other.mkdir()
    output, summary = run(other, rows, [{**pair, "image_relation": "repeated"}])
    assert summary["protocols"]["proxy_listing_v1"]["repeated_views_removed"] == 1
    assert summary["protocols"]["proxy_listing_v1"]["insufficient_view_labels"] == ["proxy:A"]


def test_reservation_complete_without_capture_allows_proxy_ready(tmp_path):
    output, summary = run(tmp_path, rows_for([str(i) for i in range(120)]))
    assert summary["reservation_complete"]
    assert summary["proxy_ready"]
    assert not summary["physical_aux_ready"]
    assert not summary["physical_reid_ready"]
    assert summary["block_reasons"]["proxy"] == []
    assert validate_training_contract(output)["valid"]


def test_incomplete_reservations_block_only_protocol_readiness(tmp_path):
    _, summary = run(tmp_path, rows_for([str(i) for i in range(120)]), holdouts=[])
    assert not summary["proxy_ready"]
    assert "exactly_five_auxiliary_reservations_required" in summary["block_reasons"]["proxy"]


def test_reservation_expands_connected_product_group(tmp_path):
    rows = rows_for(["A", "B"], product="same_model")
    extra, holds = reservation_rows()
    holds[0]["source_labels"] = "CA"
    output = tmp_path / "output"; output.mkdir()
    summary = build_protocol(rows + extra, [], holds, [], output)
    assert summary["protocols"]["proxy_listing_v1"]["reserved_images"] == 4
    assert not json.loads((output / "train_id_order.json").read_text())["ids"]


def test_stable_order_and_hashes_ignore_input_iteration_order(tmp_path):
    rows = rows_for([str(i) for i in range(20)])
    first, a = run(tmp_path, rows)
    other = tmp_path / "other"; other.mkdir()
    second, b = run(other, list(reversed(rows)))
    for name in ("train_id_order.json", "train_manifest.csv", "protocol.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    assert a["protocol_sha256"] == b["protocol_sha256"]


def test_training_contract_rejects_tampered_order_and_expected_hash(tmp_path):
    output, _ = run(tmp_path, rows_for(["A", "B"], product="same_model"))
    with pytest.raises(ValueError, match="Expected manifest"):
        validate_training_contract(output, expected_manifest_sha256="0" * 64)
    order = output / "train_id_order.json"
    order.write_text('{"ids": ["proxy:B", "proxy:A"]}')
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_training_contract(output)


def test_empty_real_review_has_no_invented_negatives(tmp_path):
    rows = rows_for(["A"])
    for row in rows:
        row.update(review_state="review_required", target_id="")
    output, summary = run(tmp_path, rows, holdouts=[])
    assert not summary["proxy_ready"]
    assert summary["relation_counts"]["train_pairs"]["valid_negative"] == 0
    assert summary["static_anchor_summary"]["sample_count"] == 0
    assert not summary["loss_gradient_tested"]
    assert arrays(output)[1]["negative_allowed"].shape == (0, 0)


def test_product_only_candidate_review_cannot_bypass_image_review(tmp_path):
    rows = rows_for([str(i) for i in range(120)])
    candidate = {"left_path": rows[0]["relative_path"], "right_path": rows[1]["relative_path"],
                 "identity_relation": "unreviewed", "product_relation": "same", "source_relation": "unknown",
                 "image_relation": "unreviewed", "reviewed": True, "candidate_review_pending": True,
                 "reviewer": "fixture_only", "evidence": "Only product relation was reviewed"}
    _, summary = run(tmp_path, rows, [candidate])
    assert summary["reservation_complete"]
    assert not summary["proxy_ready"]
    assert summary["block_reasons"]["proxy"] == ["selected_images_have_unreviewed_candidate_relations"]
    assert summary["relation_counts"]["unreviewed_candidate_pairs"] == 1
