"""Synthetic binary-audit safeguards; no dataset or model access."""
import importlib.util
from pathlib import Path
import sys

from PIL import Image
import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import audit_v2_media as audit


def entry(root, name, source="C176", color="red", mode="RGB"):
    path = root / source / "session01" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new(mode, (32, 32), color) as image:
        image.save(path)
    return {"id": source + name, "relative_path": path.relative_to(root).as_posix(),
            "name": name, "bytes": path.stat().st_size, "mime_type": "image/png"}


def test_decode_is_not_label_or_split_approval(tmp_path):
    item = entry(tmp_path, "a.png")
    row = audit.inspect_file(tmp_path, item)
    assert row["decode_status"] == "ok"
    assert row["byte_count_matches_drive"] is True
    assert row["pixel_sha256"]
    assert row["decision"] == "review_required"
    assert row["v2_label_approved"] is False
    assert row["v2_split_assigned"] is False


def test_corruption_and_size_mismatch_are_reported_not_skipped(tmp_path):
    item = entry(tmp_path, "a.png")
    (tmp_path / item["relative_path"]).write_bytes(b"corrupt")
    row = audit.inspect_file(tmp_path, item)
    assert row["decode_status"] == "decoder_failed"
    assert row["byte_count_matches_drive"] is False
    assert row["sha256"]
    assert row["v2_label_approved"] is False


def test_alpha_background_pixel_identity_matches_rgb_white(tmp_path):
    left = entry(tmp_path, "a.png", mode="RGBA", color=(0, 0, 0, 0))
    right = entry(tmp_path, "b.png", source="C177", color="white")
    a, b = (audit.inspect_file(tmp_path, item) for item in (left, right))
    assert a["sha256"] != b["sha256"]
    assert a["pixel_sha256"] == b["pixel_sha256"]
    groups, candidates = audit.duplicate_evidence([a, b])
    assert len(groups) == 1
    assert groups[0]["match_type"] == "pixel_exact"
    assert groups[0]["cross_label"] is True
    assert groups[0]["label_resolution"] == "review_required_no_automatic_merge"
    assert candidates[0]["resolution"].startswith("candidate_only")
    assert a["v2_label_approved"] is False


@pytest.mark.parametrize("path", ["../x.png", "/tmp/a.png", "C176/a.png", "C176/session01/../a.png", "C176/session01/a\\b.png"])
def test_manifest_path_escape_or_bad_structure_rejected(path):
    with pytest.raises(ValueError):
        audit.safe_relative(path)


def test_manifest_duplicate_drive_id_and_parent_disagreement_rejected(tmp_path):
    item = entry(tmp_path, "a.png")
    with pytest.raises(ValueError, match="Duplicate"):
        audit.validate_membership([item, dict(item)])
    with pytest.raises(ValueError, match="source label"):
        audit.validate_membership([{**item, "source_label": "C177"}])


def test_decodable_unknown_discovery_extension_is_compatibility_warning(tmp_path):
    item = entry(tmp_path, "a.png")
    original = tmp_path / item["relative_path"]
    renamed = original.with_suffix(".jfif")
    original.rename(renamed)
    item.update(relative_path=renamed.relative_to(tmp_path).as_posix(), name=renamed.name)
    row = audit.inspect_file(tmp_path, item)
    assert row["decode_status"] == "ok"
    assert row["discovery_extension_supported"] is False
    assert "extension_not_in_existing_discovery_allowlist" in row["reason"]


def test_png_bytes_with_avif_name_are_a_format_mismatch_not_a_decode_failure(tmp_path):
    item = entry(tmp_path, "a.png")
    original = tmp_path / item["relative_path"]
    renamed = original.with_suffix(".avif")
    original.rename(renamed)
    item.update(relative_path=renamed.relative_to(tmp_path).as_posix(), name=renamed.name,
                mime_type="image/avif")
    row = audit.inspect_file(tmp_path, item)
    assert row["decode_status"] == "ok"
    assert row["format"] == "PNG"
    assert "extension_format_mismatch" in row["reason"]
    assert row["discovery_extension_supported"] is False
    assert row["v2_label_approved"] is False


def test_audit_outputs_cannot_overlap_each_other_or_historical_evidence(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    with pytest.raises(ValueError, match="overlap"):
        audit.validate_outputs(source, tmp_path / "new", tmp_path / "new" / "nested")
    with pytest.raises(ValueError, match="overlap"):
        audit.validate_outputs(source, tmp_path / "history" / "new", protected=(tmp_path / "history",))
    audit.validate_outputs(source, tmp_path / "metadata", tmp_path / "visuals")


def test_all_frames_are_decoded_but_new_representative_not_approved(tmp_path):
    path = tmp_path / "C176/session01/a.gif"
    path.parent.mkdir(parents=True)
    first, second = Image.new("RGB", (32, 32), "red"), Image.new("RGB", (32, 32), "blue")
    first.save(path, save_all=True, append_images=[second], duration=50, loop=0)
    first.close()
    second.close()
    row = audit.inspect_file(tmp_path, {"id": "gif", "relative_path": path.relative_to(tmp_path).as_posix(),
                             "name": path.name, "bytes": path.stat().st_size, "mime_type": "image/gif"})
    assert row["decode_status"] == "ok"
    assert row["frame_count"] == 2
    assert "multiple_frames_need_representative_review" in row["reason"]
    assert row["v2_label_approved"] is False
