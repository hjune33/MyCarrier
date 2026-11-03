"""Cross-stage safety fixtures only; no real-data decisions or model execution."""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit_core import run_audit, sha256_file


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def _write_csv(path, fields, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _hash_tree(path):
    return {p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(path).rglob("*") if p.is_file()}


@pytest.fixture
def staged_audit(tmp_path):
    root = tmp_path / "source"
    for label in range(1, 4):
        for view in range(2):
            path = root / f"C{label:02d}" / "session01" / f"view{view}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            im = Image.new("RGB", (90, 70), (label * 50, view * 70, 120))
            draw = ImageDraw.Draw(im)
            draw.rectangle((label * 4, view * 11, 60 + view * 5, 56), fill=(30, label * 30, 200))
            draw.line((0, label * 7, 85, 65 - view * 9), fill="white", width=3)
            im.save(path)
    excluded = root / "C01/session01/view0.png"
    manual = tmp_path / "prior.csv"
    fields = ["relative_path", "sha256", "decision", "reviewer", "reviewed_at", "evidence"]
    _write_csv(manual, fields, [{"relative_path": excluded.relative_to(root).as_posix(),
        "sha256": sha256_file(excluded), "decision": "excluded", "reviewer": "synthetic_fixture",
        "reviewed_at": "2026-11-02", "evidence": "Software fixture exclusion; no real review asserted."}])
    audit = tmp_path / "phase1"
    summary = run_audit(root, audit, expected_ids=0, expected_images=0, decisions=manual)
    assert summary["integrity_passed"]
    return root, audit


def test_templates_are_unreviewed_and_phase1_stays_immutable(staged_audit, tmp_path):
    from review_dataset import prepare_reviews, compile_reviews
    root, audit = staged_audit
    before_audit, before_source = _hash_tree(audit), _hash_tree(root)
    reviews = tmp_path / "reviews"
    prepare_reviews(audit, root, reviews)
    _, ids = _read_csv(reviews / "id_reviews.csv")
    assert len(ids) == 3
    assert {r["review_state"] for r in ids} == {"review_required"}
    assert all(not r.get(k) for r in ids for k in ("reviewer", "reviewed_at", "evidence"))
    result = compile_reviews(audit, root, reviews, tmp_path / "compiled")
    assert result["proxy_ready"] is False
    assert result["physical_reid_ready"] is False
    assert result["physical_aux_ready"] is False
    assert before_audit == _hash_tree(audit)
    assert before_source == _hash_tree(root)


def test_phase1_artifact_tamper_after_prepare_is_rejected(staged_audit, tmp_path):
    from review_dataset import prepare_reviews, compile_reviews
    root, audit = staged_audit
    reviews = tmp_path / "reviews"
    prepare_reviews(audit, root, reviews)
    original = (audit / "report.md").read_bytes()
    (audit / "report.md").write_bytes(original + b"\nfixture tampering\n")
    with pytest.raises(ValueError):
        compile_reviews(audit, root, reviews, tmp_path / "compiled")


@pytest.mark.parametrize("field,value", [("source_label", "C02"), ("session", "session99")])
def test_inventory_labels_cannot_disagree_with_source_paths(staged_audit, tmp_path, field, value):
    from review_dataset import prepare_reviews
    root, audit = staged_audit
    fields, inventory = _read_csv(audit / "inventory.csv")
    next(r for r in inventory if r["relative_path"] == "C01/session01/view1.png")[field] = value
    _write_csv(audit / "inventory.csv", fields, inventory)
    with pytest.raises(ValueError):
        prepare_reviews(audit, root, tmp_path / "reviews")


def test_new_source_member_after_prepare_is_rejected(staged_audit, tmp_path):
    from review_dataset import prepare_reviews, compile_reviews
    root, audit = staged_audit
    reviews = tmp_path / "reviews"
    prepare_reviews(audit, root, reviews)
    Image.new("RGB", (10, 10), "blue").save(root / "C02/session01/added.png")
    with pytest.raises(ValueError):
        compile_reviews(audit, root, reviews, tmp_path / "compiled")


def test_missing_pair_review_file_cannot_erase_obligations(staged_audit, tmp_path):
    from review_dataset import prepare_reviews, compile_reviews
    root, audit = staged_audit
    reviews = tmp_path / "reviews"
    prepare_reviews(audit, root, reviews)
    (reviews / "pair_reviews.csv").unlink()
    with pytest.raises((ValueError, OSError)):
        compile_reviews(audit, root, reviews, tmp_path / "compiled")


def test_legacy_exclusion_cannot_be_undone_by_image_review(staged_audit, tmp_path):
    from review_dataset import prepare_reviews, compile_reviews
    root, audit = staged_audit
    reviews = tmp_path / "reviews"
    prepare_reviews(audit, root, reviews)
    fields, images = _read_csv(reviews / "image_reviews.csv")
    row = next(r for r in images if r["relative_path"] == "C01/session01/view0.png")
    row.update(review_state="provisional_listing", proxy_label_id="fixture_listing",
        source_type="marketplace", evidence_tier="folder_reviewed", provenance="reviewed_photo",
        ai_status="reviewed_no_ai",
        reviewer="synthetic_fixture", reviewed_at="2026-11-02",
        evidence="Software fixture attempt to undo an existing exclusion.")
    _write_csv(reviews / "image_reviews.csv", fields, images)
    with pytest.raises(ValueError):
        compile_reviews(audit, root, reviews, tmp_path / "compiled")


def test_folder_reviewed_cannot_be_promoted_to_verified_physical(staged_audit, tmp_path):
    from review_dataset import prepare_reviews, compile_reviews
    root, audit = staged_audit
    reviews = tmp_path / "reviews"
    prepare_reviews(audit, root, reviews)
    fields, ids = _read_csv(reviews / "id_reviews.csv")
    row = next(r for r in ids if r["source_label"] == "C02")
    row.update(review_state="verified_physical", physical_instance_id="fixture_physical",
        source_type="marketplace", evidence_tier="folder_reviewed", provenance="verified_real",
        ai_status="reviewed_no_ai",
        reviewer="synthetic_fixture", reviewed_at="2026-11-02",
        evidence="Fixture low-confidence folder evidence is insufficient for physical approval.")
    _write_csv(reviews / "id_reviews.csv", fields, ids)
    with pytest.raises(ValueError):
        compile_reviews(audit, root, reviews, tmp_path / "compiled")


@pytest.mark.parametrize("destination", ["source", "phase1"])
def test_prepare_output_cannot_modify_source_or_phase1(staged_audit, tmp_path, destination):
    from review_dataset import prepare_reviews
    root, audit = staged_audit
    before_audit, before_source = _hash_tree(audit), _hash_tree(root)
    output = (root if destination == "source" else audit) / "forbidden_review_output"
    with pytest.raises(ValueError):
        prepare_reviews(audit, root, output)
    assert not output.exists()
    assert before_audit == _hash_tree(audit)
    assert before_source == _hash_tree(root)


def _protocol_rows(labels):
    """Static, synthetic reviewed metadata; never an image dataset approval."""
    return [{"relative_path": f"C{i + 1:02d}/session01/v{view}.png",
             "source_label": f"C{i + 1:02d}", "session": "session01",
             "sha256": hashlib.sha256(f"fixture bytes {label} {view}".encode()).hexdigest(),
             "pixel_sha256": hashlib.sha256(f"fixture pixels {label} {view}".encode()).hexdigest(),
             "view_pixel_sha256": hashlib.sha256(f"fixture pixels {label} {view}".encode()).hexdigest(),
             "review_state": "provisional_listing", "target_id": f"proxy:{label}",
             "product_model_id": "", "evidence_tier": "folder_reviewed", "source_type": "marketplace"}
            for i, label in enumerate(labels) for view in range(2)]


def test_reviewed_same_product_relation_preserves_hard_negative_without_sku(tmp_path):
    from split_dataset import build_protocol
    rows = _protocol_rows(["A", "B"])
    relation = {"left_path": rows[0]["relative_path"], "right_path": rows[2]["relative_path"],
                "identity_relation": "confirmed_distinct", "product_relation": "same",
                "source_relation": "different", "image_relation": "different_view", "reviewed": True,
                "reviewer": "synthetic_fixture", "reviewed_at": "2026-11-02", "evidence": "Fixture relation assertion."}
    out = tmp_path / "protocol"
    out.mkdir()
    summary = build_protocol(rows, [relation], [], [], out, context={"integrity_ok": True})
    counts = summary["relation_counts"]["accepted_identity_pairs"]
    assert counts["valid_negative"] == 1
    assert counts["confirmed_distinct"] == 1
    assert counts["hard_negative"] == 1


def test_mpo_auxiliary_frame_cannot_be_selected_as_an_extra_photo(staged_audit, tmp_path):
    from review_dataset import prepare_reviews, compile_reviews
    root, _ = staged_audit
    path = root / "C02/session01/primary.jpg"
    Image.new("RGB", (80, 60), "purple").save(path, format="MPO", save_all=True,
        append_images=[Image.new("L", (40, 30), 120)])
    audit = tmp_path / "phase1_with_mpo"
    run_audit(root, audit, expected_ids=0, expected_images=0, decisions=tmp_path / "prior.csv")
    reviews = tmp_path / "reviews"
    prepare_reviews(audit, root, reviews)
    fields, frames = _read_csv(reviews / "frame_reviews.csv")
    assert len(frames) == 1
    frames[0].update(frame_index="1", frame_decision="approved", reviewer="synthetic_fixture",
        reviewed_at="2026-11-02", evidence="Fixture attempt to select the L auxiliary frame.")
    _write_csv(reviews / "frame_reviews.csv", fields, frames)
    with pytest.raises(ValueError, match="frame 0"):
        compile_reviews(audit, root, reviews, tmp_path / "compiled")
