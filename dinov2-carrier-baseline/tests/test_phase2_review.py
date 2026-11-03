"""Phase 2 review compiler tests use synthetic photos, not research labels."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_core import AuditError, run_audit
from review_dataset import compile_reviews, prepare_reviews


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def edit(path, changes):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    changes(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def prepared(tmp_path, mpo=False, repeated=False):
    data = tmp_path / "data"
    folder = data / "C05/session01"
    folder.mkdir(parents=True)
    for i in range(2):
        image = Image.new("RGB", (64, 48), (20, i * 90, 120))
        ImageDraw.Draw(image).rectangle((4, 8, 20 + i * 8, 39), fill="white")
        if mpo and i == 0:
            image.save(folder / "primary.jpg", format="MPO", save_all=True,
                       append_images=[Image.new("L", (32, 24), 128)])
        else:
            image.save(folder / f"photo{i}.png")
    if repeated:
        (folder / "photo1.png").write_bytes((folder / "photo0.png").read_bytes())
    audit = tmp_path / "audit"
    run_audit(data, audit, expected_ids=0, expected_images=0)
    reviews = tmp_path / "reviews"
    prepare_reviews(audit, data, reviews)
    return data, audit, reviews


def proxy_review(row):
    row.update(review_state="provisional_listing", proxy_label_id="fixture_proxy",
               source_type="marketplace", evidence_tier="folder_reviewed", provenance="reviewed_photo",
               ai_status="reviewed_no_ai", reviewer="synthetic_fixture_reviewer", reviewed_at="2026-11-02",
               evidence="Synthetic software fixture only; not a real data approval.")


def test_valid_folder_proxy_is_not_physical_approval_and_preserves_priority_flags(tmp_path):
    data, audit, reviews = prepared(tmp_path)
    edit(reviews / "id_reviews.csv", lambda rows: proxy_review(rows[0]))
    output = tmp_path / "compiled"
    summary = compile_reviews(audit, data, reviews, output)
    assert summary["review_counts"]["provisional_listing"] == 2
    assert summary["review_counts"]["verified_physical"] == 0
    assert read(output / "physical_manifest.csv") == []
    proxy = read(output / "proxy_manifest.csv")
    assert {r["decision"] for r in proxy} == {"review_required"}
    assert {r["evidence_tier"] for r in proxy} == {"folder_reviewed"}
    assert {r["provenance"] for r in proxy} == {"reviewed_photo"}
    assert all("known_size_variants_or_multiple_targets" in r["audit_reason"] for r in proxy)
    assert not summary["proxy_ready"]  # no three reserved original suitcase mappings


@pytest.mark.parametrize("ai_status", ["", "unknown", "confirmed_ai"])
def test_proxy_acceptance_requires_explicit_non_ai_review(tmp_path, ai_status):
    data, audit, reviews = prepared(tmp_path)
    def change(rows):
        proxy_review(rows[0])
        rows[0]["ai_status"] = ai_status
    edit(reviews / "id_reviews.csv", change)
    with pytest.raises(AuditError, match="reviewed_no_ai"):
        compile_reviews(audit, data, reviews, tmp_path / "compiled")


def test_image_exclusion_wins_over_id_proxy_and_other_views_remain(tmp_path):
    data, audit, reviews = prepared(tmp_path)
    edit(reviews / "id_reviews.csv", lambda rows: proxy_review(rows[0]))
    def exclude(rows):
        rows[0].update(review_state="excluded", reviewer="fixture", reviewed_at="2026-11-02",
                       evidence="Synthetic bad-view assertion", reason="multiple_targets")
    edit(reviews / "image_reviews.csv", exclude)
    output = tmp_path / "compiled"
    summary = compile_reviews(audit, data, reviews, output)
    assert summary["review_counts"]["excluded"] == 1
    assert summary["review_counts"]["provisional_listing"] == 1
    assert len(read(output / "review_inventory.csv")) == 2


def test_image_label_split_is_explicit_without_source_folder_rename(tmp_path):
    data, audit, reviews = prepared(tmp_path)
    edit(reviews / "id_reviews.csv", lambda rows: proxy_review(rows[0]))
    def split(rows):
        proxy_review(rows[0])
        rows[0]["proxy_label_id"] = "fixture_other"
    edit(reviews / "image_reviews.csv", split)
    output = tmp_path / "compiled"
    compile_reviews(audit, data, reviews, output)
    assert {r["target_id"] for r in read(output / "proxy_manifest.csv")} == {"proxy:fixture_proxy", "proxy:fixture_other"}
    assert len(list((data / "C05/session01").glob("*"))) == 2


def test_mpo_needs_explicit_primary_frame_review(tmp_path):
    data, audit, reviews = prepared(tmp_path, mpo=True)
    edit(reviews / "id_reviews.csv", lambda rows: proxy_review(rows[0]))
    first = tmp_path / "pending"
    summary = compile_reviews(audit, data, reviews, first)
    assert summary["review_counts"]["provisional_listing"] == 1
    pending = read(first / "review_required.csv")
    assert "representative_frame_review_pending" in pending[0]["reason"]
    def approve(rows):
        rows[0].update(frame_decision="approved", reviewer="fixture", reviewed_at="2026-11-02",
                       evidence="Synthetic primary RGB / auxiliary L review")
    edit(reviews / "frame_reviews.csv", approve)
    output = tmp_path / "reviewed"
    summary = compile_reviews(audit, data, reviews, output)
    assert summary["review_counts"]["provisional_listing"] == 2
    row = next(r for r in read(output / "proxy_manifest.csv") if r["format"] == "MPO")
    assert row["view_policy"] == "reviewed-mpo-primary-rgb-v1"
    assert row["frame_index"] == "0"
    assert len(row["view_pixel_sha256"]) == 64


def test_mpo_stale_view_pixel_hash_rejected(tmp_path):
    data, audit, reviews = prepared(tmp_path, mpo=True)
    def approve(rows):
        rows[0].update(frame_decision="approved", view_pixel_sha256="0" * 64,
                       reviewer="fixture", reviewed_at="2026-11-02", evidence="Synthetic stale test")
    edit(reviews / "frame_reviews.csv", approve)
    with pytest.raises(AuditError, match="pixel SHA"):
        compile_reviews(audit, data, reviews, tmp_path / "compiled")


def test_id_membership_hash_cannot_be_reused_for_different_collection(tmp_path):
    data, audit, reviews = prepared(tmp_path)
    edit(reviews / "id_reviews.csv", lambda rows: rows[0].update(membership_sha256="0" * 64))
    with pytest.raises(AuditError, match="membership SHA"):
        compile_reviews(audit, data, reviews, tmp_path / "compiled")


def test_independent_session_is_explicit_verified_physical_metadata(tmp_path):
    data, audit, reviews = prepared(tmp_path)
    def bad(rows):
        proxy_review(rows[0])
        rows[0].update(independent_session_verified="yes", capture_session_id="fixture_session_A")
    edit(reviews / "id_reviews.csv", bad)
    with pytest.raises(AuditError, match="Independent session"):
        compile_reviews(audit, data, reviews, tmp_path / "invalid")
    def physical(rows):
        rows[0].update(review_state="verified_physical", proxy_label_id="", physical_instance_id="fixture_physical",
                       source_type="own_capture", source_ref="synthetic capture log", evidence_tier="source_verified",
                       provenance="verified_real", independent_session_verified="yes", capture_session_id="fixture_session_A")
    edit(reviews / "id_reviews.csv", physical)
    output = tmp_path / "physical"
    compile_reviews(audit, data, reviews, output)
    rows = read(output / "physical_manifest.csv")
    assert len(rows) == 2
    assert {r["capture_session_id"] for r in rows} == {"fixture_session_A"}
    assert {r["session"] for r in rows} == {"session01"}  # original name is not proof


def test_compiled_review_inputs_are_versioned_byte_snapshots(tmp_path):
    data, audit, reviews = prepared(tmp_path)
    output = tmp_path / "compiled"
    compile_reviews(audit, data, reviews, output)
    for name in ("id_reviews.csv", "image_reviews.csv", "pair_reviews.csv", "frame_reviews.csv",
                 "holdouts.csv", "evaluation_reviews.csv", "review_context.json"):
        assert (output / "review_inputs" / name).read_bytes() == (reviews / name).read_bytes()
    before = (output / "review_inputs/id_reviews.csv").read_bytes()
    edit(reviews / "id_reviews.csv", lambda rows: proxy_review(rows[0]))
    assert (output / "review_inputs/id_reviews.csv").read_bytes() == before


def test_product_only_review_does_not_resolve_phase1_image_candidate(tmp_path):
    data, audit, reviews = prepared(tmp_path, repeated=True)
    assert len(read(reviews / "pair_reviews.csv")) == 1
    edit(reviews / "id_reviews.csv", lambda rows: proxy_review(rows[0]))
    def product_review(rows):
        rows[0].update(product_relation="same", reviewer="fixture", reviewed_at="2026-11-02",
                       evidence="Synthetic same model observation; repeated-view decision not made")
    edit(reviews / "pair_reviews.csv", product_review)
    output = tmp_path / "compiled"
    summary = compile_reviews(audit, data, reviews, output)
    assert summary["reviewed_pair_count"] == 0
    assert summary["pending_pair_count"] == 1
    assert "selected_images_have_unreviewed_candidate_relations" in summary["block_reasons"]["proxy"]
