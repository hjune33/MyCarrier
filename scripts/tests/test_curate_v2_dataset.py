"""Integrity regressions for the evidence-only v2 curation overlay."""
import csv
import importlib.util
import io
import json
from pathlib import Path
import shutil

import pytest

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("curate_v2_dataset", REPO / "scripts/curate_v2_dataset.py")
CURATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CURATE)


@pytest.fixture(scope="module")
def bundle():
    return CURATE.build(REPO)


def rows(bundle):
    return list(csv.DictReader(io.StringIO(bundle["curation.csv"].decode())))


def test_conservation_and_historical_approval_scope(bundle):
    actual = rows(bundle)
    assert len(actual) == len({x["relative_path"] for x in actual}) == 2539
    selected = [x for x in actual if x["cohort"] == "historical_development"]
    assert len(selected) == 497
    assert len({x["source_label"] for x in selected}) == 97
    assert all(x["decision"] == "include" and x["partition_constraint"] == "train_only" for x in selected)
    reserved = [x for x in actual if x["cohort"] == "reserved"]
    assert len(reserved) == 140
    assert len({x["source_label"] for x in reserved}) == 26
    assert all(x["decision"] == "exclude" for x in reserved)
    assert all(x["decision"] == "exclude" for x in actual if x["cohort"] == "historical_unselected")


def test_physical_confirmation_never_becomes_source_independence(bundle):
    relation = json.loads(bundle["relations.json"])
    actual = rows(bundle)
    assert relation["physical_identity_merges"] == []
    assert relation["source_independence_verified"] is False
    for pair in CURATE.USER_DISTINCT:
        confirmed = [x for x in relation["confirmed_distinct_pairs"] if x["source_labels"] == list(pair)]
        assert len(confirmed) == 1
        assert confirmed[0]["source_relation"] == "unknown"
        assert confirmed[0]["members"]
        assert any(set(x["source_labels"]) == set(pair) for x in relation["leakage_groups"])
    assert len(relation["confirmed_distinct_pairs"]) == 36  # 35 new + old C98/C103
    assert relation["uncertain_identity_pairs"] == []
    assert all(x["physical_identity_verified"] == "false" for x in actual if x["source_label"] != "C435")
    assert all(x["physical_identity_verified"] == "true" for x in actual if x["source_label"] == "C435")


def test_whole_object_gate_does_not_admit_detail_or_known_near_repeat(bundle):
    actual = rows(bundle)
    ineligible = CURATE.NOT_EVAL_FLAGS | CURATE.NEAR_VIEW_FLAGS
    assert all(x["eligible_gallery_query"] == "false" for x in actual
               if set(x["visual_flags"].split(";")) & ineligible)
    assert any(x["decision"] == "include" and "partial_component_view" in x["visual_flags"] for x in actual)
    c435 = [x for x in actual if x["source_label"] == "C435"]
    assert sum(x["decision"] == "include" for x in c435) == 7
    assert sum(x["decision"] == "exclude" for x in c435) == 2
    assert all(x["eligible_gallery_query"] == "false" for x in c435)
    assert all(x["decision"] != "include" for x in actual if "multi_panel_collage" in x["visual_flags"])


def test_whole_body_gate_requires_explicit_positive_viewing(bundle):
    actual = rows(bundle)
    reviewed = {row["relative_path"]: row for row in json.loads((REPO / CURATE.VIEW_REVIEW_INPUT).read_text())["image_reviews"]}
    assert len(reviewed) == 654
    for row in actual:
        if row["eligible_gallery_query"] == "true":
            record = reviewed[row["relative_path"]]
            assert record["actually_viewed"] is True
            assert record["eligible_gallery_query"] is True
            assert record["raw_sha256"] == row["raw_sha256"]
    assert all(row["eligible_gallery_query"] == "false" for row in actual
               if row["relative_path"] not in reviewed)


def test_invalid_or_unviewed_evaluation_approval_rejected():
    inventory = {"C200/session01/synthetic.jpg": {"source_label": "C200", "sha256": "a" * 64}}
    record = {"source_label": "C200", "relative_path": "C200/session01/synthetic.jpg",
              "raw_sha256": "a" * 64, "actually_viewed": True, "eligible_gallery_query": True,
              "reason": "Synthetic schema fixture only", "evidence_sheet": "synthetic-only.png",
              "evidence_sheet_sha256": "b" * 64}
    value = {"schema": "carrier-v2-evaluation-view-review-v1", "image_reviews": [record]}
    assert CURATE.validate_view_review(value, inventory)
    record["actually_viewed"] = False
    with pytest.raises(ValueError, match="explicitly record actual viewing"):
        CURATE.validate_view_review(value, inventory)
    record["actually_viewed"] = True
    record["raw_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="raw hash/label mismatch"):
        CURATE.validate_view_review(value, inventory)


def test_visual_evidence_tampering_rejected(tmp_path):
    for source in CURATE.INPUTS:
        dest = tmp_path / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / source, dest)
    path = tmp_path / CURATE.AUDIT / "visual-a.json"
    value = json.loads(path.read_text())
    value["image_reviews"][0]["raw_sha256"] = "0" * 64
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Visual A byte/view mismatch"):
        CURATE.build(tmp_path)


def test_existing_curation_not_overwritten(tmp_path):
    path = tmp_path / "curation.csv"
    CURATE.write_new_or_identical(path, b"frozen\n")
    CURATE.write_new_or_identical(path, b"frozen\n")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        CURATE.write_new_or_identical(path, b"changed\n")
    assert path.read_bytes() == b"frozen\n"
