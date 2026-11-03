"""Real-photo evidence does not imply a source channel or a physical label."""
import pytest

from audit_core import AuditError
from review_dataset import compile_reviews
from test_phase2_review import edit, prepared, proxy_review, read


def unknown_source_proxy(row):
    proxy_review(row)
    row.update(source_type="unknown",
               evidence="Synthetic fixture: human reviewed this folder; photo origin channel unavailable.")


def test_unknown_channel_folder_proxy_remains_low_confidence_and_nonphysical(tmp_path):
    data, audit, reviews = prepared(tmp_path)
    edit(reviews / "id_reviews.csv", lambda rows: unknown_source_proxy(rows[0]))
    output = tmp_path / "compiled"
    summary = compile_reviews(audit, data, reviews, output)
    proxy = read(output / "proxy_manifest.csv")
    assert len(proxy) == 2
    assert {r["source_type"] for r in proxy} == {"unknown"}
    assert {r["evidence_tier"] for r in proxy} == {"folder_reviewed"}
    assert {r["provenance"] for r in proxy} == {"reviewed_photo"}
    assert not read(output / "physical_manifest.csv")
    assert summary["review_counts"]["verified_physical"] == 0
    assert all(not r["physical_instance_id"] for r in proxy)


@pytest.mark.parametrize("state", ["provisional_listing", "verified_physical"])
def test_unknown_channel_cannot_claim_source_verified_or_physical_evidence(tmp_path, state):
    data, audit, reviews = prepared(tmp_path)

    def claim(rows):
        unknown_source_proxy(rows[0])
        rows[0].update(review_state=state, evidence_tier="source_verified",
                       source_ref="Synthetic fixture source claim", provenance="verified_real")
        if state == "verified_physical":
            rows[0].update(proxy_label_id="", physical_instance_id="fixture_physical")

    edit(reviews / "id_reviews.csv", claim)
    with pytest.raises(AuditError, match="source_type"):
        compile_reviews(audit, data, reviews, tmp_path / "compiled")


@pytest.mark.parametrize("ai_status", ["", "unknown", "confirmed_ai"])
def test_unknown_channel_does_not_bypass_non_ai_evidence(tmp_path, ai_status):
    data, audit, reviews = prepared(tmp_path)

    def change(rows):
        unknown_source_proxy(rows[0])
        rows[0]["ai_status"] = ai_status

    edit(reviews / "id_reviews.csv", change)
    with pytest.raises(AuditError, match="reviewed_no_ai"):
        compile_reviews(audit, data, reviews, tmp_path / "compiled")


@pytest.mark.parametrize("missing_field", ["reviewer", "reviewed_at", "evidence"])
def test_unknown_channel_still_requires_explicit_human_review(tmp_path, missing_field):
    data, audit, reviews = prepared(tmp_path)

    def change(rows):
        unknown_source_proxy(rows[0])
        rows[0][missing_field] = ""

    edit(reviews / "id_reviews.csv", change)
    with pytest.raises(AuditError):
        compile_reviews(audit, data, reviews, tmp_path / "compiled")


@pytest.mark.parametrize("source_type", ["", "looks_like_catalog"])
def test_unknown_channel_must_be_explicit_and_not_an_unreviewed_guess(tmp_path, source_type):
    data, audit, reviews = prepared(tmp_path)

    def change(rows):
        unknown_source_proxy(rows[0])
        rows[0]["source_type"] = source_type

    edit(reviews / "id_reviews.csv", change)
    with pytest.raises(AuditError, match="source_type"):
        compile_reviews(audit, data, reviews, tmp_path / "compiled")


def test_real_photo_confirmation_alone_does_not_approve_a_proxy_folder(tmp_path):
    data, audit, reviews = prepared(tmp_path)

    def attest(rows):
        rows[0].update(ai_status="reviewed_no_ai", reviewer="synthetic_fixture_reviewer",
                       reviewed_at="2026-11-02",
                       evidence="Synthetic fixture confirms real photos only; folder approval remains pending.")

    edit(reviews / "id_reviews.csv", attest)
    output = tmp_path / "compiled"
    summary = compile_reviews(audit, data, reviews, output)
    assert not read(output / "proxy_manifest.csv")
    assert not read(output / "physical_manifest.csv")
    assert summary["review_counts"]["review_required"] == 2
    assert {r["ai_status"] for r in read(output / "review_inventory.csv")} == {"reviewed_no_ai"}
