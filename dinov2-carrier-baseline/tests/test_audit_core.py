"""Synthetic-fixture audit tests. Their approvals are not real dataset approvals."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_core import AuditError, hamming_distance, load_rgb, perceptual_hash, run_audit, sha256_file


def image_file(root: Path, name="C01/session01/photo.png", *, color="orange", size=(96, 72)) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((3, 5, size[0] // 2, size[1] - 6), fill="navy")
    draw.ellipse((size[0] // 3, 2, size[0] - 4, size[1] // 2), fill="white")
    image.save(path)
    return path


def csv_rows(output: Path, name="inventory.csv") -> list[dict[str, str]]:
    with (output / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def audit(root: Path, output: Path, **kwargs):
    return run_audit(root, output, expected_ids=0, expected_images=0, contacts=False, **kwargs)


def decisions_file(path: Path, rows: list[dict[str, str]]) -> Path:
    fields = ["relative_path", "sha256", "decision", "label_scope", "listing_id", "product_model_id",
              "physical_instance_id", "reviewer", "reviewed_at", "evidence", "provenance", "reason", "duplicates_reviewed"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def approved_row(path: Path, root: Path, instance="fixture_instance_1"):
    return {"relative_path": path.relative_to(root).as_posix(), "sha256": sha256_file(path),
            "decision": "approved", "label_scope": "verified_physical", "listing_id": "fixture_listing",
            "product_model_id": "fixture_same_model", "physical_instance_id": instance,
            "reviewer": "synthetic_fixture", "reviewed_at": "2026-11-02",
            "evidence": "Synthetic test assertion only; no real dataset identity claimed.",
            "provenance": "verified_real", "reason": "software_test_fixture", "duplicates_reviewed": "yes"}


@pytest.mark.parametrize("extension", ["jpg", "PNG", "webp", "HEIC"])
def test_supported_formats_decode_and_never_autoapprove(tmp_path, extension):
    root = tmp_path / "data"
    if extension.lower() == "heic":
        heif = pytest.importorskip("pillow_heif")
        heif.register_heif_opener()
        path = root / "C01/session01/fixture.HEIC"
        path.parent.mkdir(parents=True)
        heif.from_pillow(Image.new("RGB", (54, 38), "purple")).save(path, quality=90)
    else:
        path = image_file(root, f"C01/session01/fixture.{extension}")
    before = path.read_bytes()
    output = tmp_path / "audit"
    summary = audit(root, output)
    row = csv_rows(output)[0]
    assert summary["integrity_passed"] is True
    assert summary["exit_code"] == 0
    assert row["decode_status"] == "ok"
    assert row["decision"] == "review_required"
    assert row["label_scope"] in {"unknown", "provisional_listing"}
    assert not row["physical_instance_id"]
    assert len(row["sha256"]) == 64
    assert len(row["pixel_sha256"]) == 64
    assert len(row["phash"]) == 16
    assert csv_rows(output, "approved_manifest.csv") == []
    assert summary["next_stage_ready"] is False
    assert path.read_bytes() == before


def test_load_rgb_applies_exif_and_white_alpha_background(tmp_path):
    rgba = tmp_path / "transparent.png"
    Image.new("RGBA", (20, 30), (255, 0, 0, 0)).save(rgba)
    rgb = load_rgb(rgba)
    assert rgb.mode == "RGB" and rgb.size == (20, 30)
    assert rgb.getpixel((0, 0)) == (255, 255, 255)
    rotated = tmp_path / "orientation.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (40, 20), "blue").save(rotated, exif=exif)
    assert load_rgb(rotated).size == (20, 40)
    grayscale = tmp_path / "gray.png"
    Image.new("L", (5, 7), 45).save(grayscale)
    assert load_rgb(grayscale).getpixel((0, 0)) == (45, 45, 45)


def test_byte_and_pixel_duplicates_are_candidates_not_label_merges(tmp_path):
    root = tmp_path / "data"
    original = image_file(root)
    exact = root / "C02/session01/copied.png"
    exact.parent.mkdir(parents=True)
    exact.write_bytes(original.read_bytes())
    reencoded = root / "C03/session01/reencoded.png"
    reencoded.parent.mkdir(parents=True)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("fixture", "different container metadata, same pixels")
    with Image.open(original) as image:
        image.save(reencoded, pnginfo=metadata, compress_level=0)
    output = tmp_path / "audit"
    audit(root, output)
    rows = csv_rows(output)
    assert len(rows) == 3
    assert len({r["sha256"] for r in rows}) == 2
    assert len({r["pixel_sha256"] for r in rows}) == 1
    assert len(csv_rows(output, "duplicate_candidates.csv")) >= 3
    assert {r["decision"] for r in rows} == {"review_required"}
    assert {r["source_label"] for r in rows} == {"C01", "C02", "C03"}
    assert {r["physical_instance_id"] for r in rows} == {""}


def test_dct_perceptual_hash_recognizes_recompression(tmp_path):
    path = image_file(tmp_path / "data", size=(320, 240))
    with Image.open(path) as image:
        image.save(tmp_path / "recompressed.jpg", quality=82)
    a, b = perceptual_hash(load_rgb(path)), perceptual_hash(load_rgb(tmp_path / "recompressed.jpg"))
    assert len(a) == 16
    assert 0 <= hamming_distance(a, b) <= 6
    assert hamming_distance("0" * 16, "f" * 16) == 64


def test_corrupt_image_has_artifacts_and_nonzero_status(tmp_path):
    root = tmp_path / "data"
    image_file(root)
    bad = root / "C01/session01/broken.jpg"
    bad.write_bytes(b"corrupt fixture JPEG")
    output = tmp_path / "audit"
    summary = audit(root, output)
    assert summary["integrity_passed"] is False and summary["exit_code"] != 0
    assert len(csv_rows(output)) == 2
    failed = next(r for r in csv_rows(output) if r["relative_path"].endswith("broken.jpg"))
    assert failed["decode_status"] == "corrupt"
    assert failed["decision"] != "approved"
    assert (output / "summary.json").exists() and (output / "report.md").exists()


def test_missing_root_output_overlap_and_overwrite_are_rejected(tmp_path):
    with pytest.raises(AuditError):
        audit(tmp_path / "absent", tmp_path / "output")
    root = tmp_path / "data"
    image_file(root)
    with pytest.raises(AuditError):
        audit(root, root / "output")
    with pytest.raises(AuditError):
        audit(root, tmp_path)
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(AuditError):
        audit(root, existing)


def test_reference_count_mismatch_does_not_claim_completion(tmp_path):
    root = tmp_path / "data"
    image_file(root)
    output = tmp_path / "audit"
    summary = run_audit(root, output, expected_ids=174, expected_images=850, contacts=False)
    assert summary["integrity_passed"] is False
    assert summary["exit_code"] != 0 and summary["next_stage_ready"] is False
    assert len(csv_rows(output)) == 1


def test_empty_id_and_multiple_sessions_are_explicit(tmp_path):
    root = tmp_path / "data"
    image_file(root, "C15/session01/a.png")
    image_file(root, "C15/session02/a.png", color="green")
    (root / "C16/session01").mkdir(parents=True)
    output = tmp_path / "audit"
    summary = audit(root, output)
    assert summary["next_stage_ready"] is False
    assert {r["session"] for r in csv_rows(output)} == {"session01", "session02"}
    assert {r["source_label"] for r in csv_rows(output, "id_summary.csv")} == {"C15", "C16"}


def test_known_issue_ids_stay_unapproved(tmp_path):
    root = tmp_path / "data"
    for label in ("C05", "C06", "C15", "C21"):
        image_file(root, f"{label}/session01/fixture.png")
    output = tmp_path / "audit"
    audit(root, output)
    assert {r["decision"] for r in csv_rows(output)} == {"review_required"}
    assert all(r["reason"] for r in csv_rows(output))
    assert csv_rows(output, "approved_manifest.csv") == []
    by_label = {r["source_label"]: r["reason"] for r in csv_rows(output)}
    assert "known_size_variants_or_multiple_targets" in by_label["C05"]
    assert "known_size_variants_or_multiple_targets" in by_label["C06"]
    assert "known_mixed_legacy_ids_across_sessions" in by_label["C15"]
    assert "known_original_filename_collision" in by_label["C21"]


@pytest.mark.parametrize("missing", ["reviewer", "reviewed_at", "evidence", "physical_instance_id", "provenance"])
def test_approval_requires_human_identity_and_provenance_evidence(tmp_path, missing):
    root = tmp_path / "data"
    path = image_file(root)
    row = approved_row(path, root)
    row[missing] = ""
    decision_path = decisions_file(tmp_path / "decisions.csv", [row])
    with pytest.raises(AuditError):
        audit(root, tmp_path / "audit", decisions=decision_path)


def test_listing_or_same_product_does_not_count_as_verified_physical_id(tmp_path):
    root = tmp_path / "data"
    path = image_file(root)
    row = approved_row(path, root)
    row["label_scope"] = "provisional_listing"
    decision_path = decisions_file(tmp_path / "decisions.csv", [row])
    with pytest.raises(AuditError):
        audit(root, tmp_path / "audit", decisions=decision_path)


def test_verified_distinct_instances_keep_same_product_model_separate(tmp_path):
    root = tmp_path / "data"
    a = image_file(root)
    b = image_file(root, "C02/session01/different.png", color="green")
    decision_path = decisions_file(tmp_path / "decisions.csv", [
        approved_row(a, root, "physical_A"), approved_row(b, root, "physical_B")])
    output = tmp_path / "audit"
    audit(root, output, decisions=decision_path)
    rows = csv_rows(output, "approved_manifest.csv")
    assert len(rows) == 2
    assert {r["physical_instance_id"] for r in rows} == {"physical_A", "physical_B"}
    assert {r["product_model_id"] for r in rows} == {"fixture_same_model"}


def test_stale_or_unknown_decision_keys_are_rejected(tmp_path):
    root = tmp_path / "data"
    path = image_file(root)
    row = approved_row(path, root)
    row["sha256"] = "0" * 64
    decision_path = decisions_file(tmp_path / "decisions.csv", [row])
    with pytest.raises(AuditError):
        audit(root, tmp_path / "audit", decisions=decision_path)


def test_manifest_size_mismatch_blocks_integrity(tmp_path):
    root = tmp_path / "data"
    path = image_file(root)
    manifest = tmp_path / "source.json"
    manifest.write_text(json.dumps({"files": [{"relative_path": path.relative_to(root).as_posix(),
        "id": "fixture_drive_id", "name": path.name, "bytes": path.stat().st_size + 1,
        "source_label": "C01", "session": "session01"}]}))
    summary = audit(root, tmp_path / "audit", source_manifest=manifest)
    assert summary["integrity_passed"] is False
    assert summary["exit_code"] != 0


def test_symlink_input_never_passes_as_a_clean_dataset(tmp_path):
    root = tmp_path / "data"
    image_file(root)
    outside = image_file(tmp_path / "elsewhere")
    (root / "C01/session01/linked.png").symlink_to(outside)
    try:
        summary = audit(root, tmp_path / "audit")
    except AuditError:
        return
    assert summary["integrity_passed"] is False and summary["exit_code"] != 0


def test_contact_integration_accounts_for_all_audited_rows(tmp_path):
    root = tmp_path / "data"
    image_file(root, "C01/session01/one.png")
    image_file(root, "C01/session02/two.png", color="green")
    before = {p.relative_to(root).as_posix(): sha256_file(p) for p in root.rglob("*") if p.is_file()}
    output = tmp_path / "audit"
    summary = run_audit(root, output, expected_ids=0, expected_images=0)
    assert summary["integrity_passed"]
    assert len(csv_rows(output, "contact_index.csv")) == 2
    assert (output / "index.html").exists()
    assert before == {p.relative_to(root).as_posix(): sha256_file(p) for p in root.rglob("*") if p.is_file()}


def test_empty_dataset_cannot_complete_even_when_reference_counts_disabled(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    summary = audit(root, tmp_path / "audit")
    assert summary["image_count"] == 0
    assert not summary["integrity_passed"]
    assert summary["exit_code"] != 0
    assert not summary["next_stage_ready"]


def test_missing_heic_decoder_is_blocked_not_silently_skipped(tmp_path, monkeypatch):
    import audit_core
    heif = pytest.importorskip("pillow_heif")
    root = tmp_path / "data"
    path = root / "C21/session01/fixture.HEIC"
    path.parent.mkdir(parents=True)
    heif.from_pillow(Image.new("RGB", (32, 24), "purple")).save(path)
    monkeypatch.setattr(audit_core, "HEIF_AVAILABLE", False)
    output = tmp_path / "audit"
    summary = audit(root, output)
    rows = csv_rows(output)
    assert len(rows) == 1
    assert rows[0]["decode_status"] == "decoder_blocked"
    assert rows[0]["decision"] == "review_required"
    assert not summary["integrity_passed"] and summary["exit_code"] != 0


def test_source_mutation_is_detected_after_contact_generation(tmp_path, monkeypatch):
    import audit_contacts
    root = tmp_path / "data"
    path = image_file(root)
    def mutating_renderer(rows, data_root, output_dir):
        # Deliberate fixture fault; this is not the real contact renderer.
        path.write_bytes(path.read_bytes() + b"fixture mutation")
        return {}
    monkeypatch.setattr(audit_contacts, "generate_contact_sheets", mutating_renderer)
    summary = run_audit(root, tmp_path / "audit", expected_ids=0, expected_images=0)
    assert not summary["source_unchanged"]
    assert not summary["integrity_passed"] and summary["exit_code"] != 0
    assert any("source_content_changed" in error for error in summary["errors"])


def test_multiframe_webp_requires_review_and_cannot_be_approved(tmp_path):
    root = tmp_path / "data"
    path = root / "C01/session01/animation.webp"
    path.parent.mkdir(parents=True)
    a, b = Image.new("RGB", (20, 20), "red"), Image.new("RGB", (20, 20), "blue")
    a.save(path, save_all=True, append_images=[b], duration=100, loop=0, lossless=True)
    output = tmp_path / "audit"
    summary = audit(root, output)
    row = csv_rows(output)[0]
    assert summary["integrity_passed"]
    assert int(row["frame_count"]) == 2
    assert row["decision"] == "review_required"
    assert "multiframe_requires_review" in row["reason"]
    manual = decisions_file(tmp_path / "decisions.csv", [approved_row(path, root)])
    with pytest.raises(AuditError):
        audit(root, tmp_path / "approved", decisions=manual)


def test_cli_missing_data_root_returns_failure(tmp_path):
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "CARRIER_DATA_ROOT"}
    script = Path(__file__).resolve().parents[1] / "audit_dataset.py"
    result = subprocess.run([sys.executable, str(script), "--output-dir", str(tmp_path / "audit")],
                            env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "CARRIER_DATA_ROOT" in result.stderr
    assert not (tmp_path / "audit").exists()


@pytest.mark.parametrize("extension,passes", [("mov", True), ("png", False)])
def test_root_movie_is_ignored_but_unassigned_image_blocks_integrity(tmp_path, extension, passes):
    root = tmp_path / "data"
    path = image_file(root)
    stray = root / f"unassigned.{extension}"
    stray.write_bytes(path.read_bytes() if extension == "png" else b"synthetic movie placeholder")
    output = tmp_path / "audit"
    summary = audit(root, output)
    assert summary["integrity_passed"] is passes
    assert summary["exit_code"] == (0 if passes else 2)
    ignored = csv_rows(output, "ignored_files.csv")
    assert any(row["relative_path"] == stray.name for row in ignored)
    if not passes:
        assert any("unexpected_image_depth" in error for error in summary["errors"])


@pytest.mark.parametrize("defect", ["render_error", "missing_cell", "missing_sheet"])
def test_contact_artifact_failures_block_success(tmp_path, monkeypatch, defect):
    import audit_contacts
    root = tmp_path / "data"
    image_file(root)
    original_renderer = audit_contacts.generate_contact_sheets
    def faulty_renderer(rows, data_root, output_dir):
        mapping = original_renderer(rows, data_root, output_dir)
        if defect == "missing_sheet":
            (output_dir / mapping["C01"]).unlink()
        else:
            csv_path = output_dir / "contact_index.csv"
            with csv_path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                fields = reader.fieldnames
                cells = list(reader)
            if defect == "render_error":
                cells[0]["render_error"] = "Synthetic injected renderer failure"
            else:
                cells.pop()
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(cells)
        return mapping
    monkeypatch.setattr(audit_contacts, "generate_contact_sheets", faulty_renderer)
    summary = run_audit(root, tmp_path / "audit", expected_ids=0, expected_images=0)
    assert not summary["integrity_passed"]
    assert summary["exit_code"] != 0
    assert not summary["next_stage_ready"]
    assert summary["source_unchanged"]
    assert any("contact_" in error for error in summary["errors"])


@pytest.mark.parametrize("header", [
    "relative_path,sha256", "relative_path,sha256,decision,decison", "relative_path,sha256,decision,decision",
])
def test_malformed_manual_decision_headers_fail_even_when_empty(tmp_path, header):
    root = tmp_path / "data"
    image_file(root)
    manual = tmp_path / "decisions.csv"
    manual.write_text(header + "\n")
    with pytest.raises(AuditError):
        audit(root, tmp_path / "audit", decisions=manual)


def test_readiness_needs_explicit_physical_review_and_contact_artifacts(tmp_path):
    root = tmp_path / "data"
    paths = [
        image_file(root, "C01/session01/a.png", color="red"),
        image_file(root, "C01/session01/b.png", color="green"),
        image_file(root, "C02/session01/c.png", color="yellow"),
        image_file(root, "C02/session01/d.png", color="black"),
    ]
    manual = decisions_file(tmp_path / "decisions.csv", [
        approved_row(path, root, "fixture_physical_1" if path.parent.parent.name == "C01" else "fixture_physical_2")
        for path in paths
    ])
    no_contacts = audit(root, tmp_path / "no_contacts", decisions=manual)
    assert no_contacts["integrity_passed"]
    assert no_contacts["next_stage_ready"] is False
    assert "index.html" not in (tmp_path / "no_contacts/report.md").read_text()
    with_contacts = run_audit(root, tmp_path / "with_contacts", expected_ids=0, expected_images=0, decisions=manual)
    assert with_contacts["integrity_passed"], with_contacts["errors"]
    assert with_contacts["next_stage_ready"] is True
    assert with_contacts["approved_physical_instance_count"] == 2
    assert with_contacts["decision_counts"] == {"approved": 4, "excluded": 0, "review_required": 0}
