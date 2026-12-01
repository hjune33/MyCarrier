"""Regression checks for the continuation's role, overlap, and upload gates."""
from pathlib import Path
import sys

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import last2_continuation_split as split
from v2_data import pixel_sha256, sha256_file


def test_upload_archive_layout_is_supported_with_exact_pixels(tmp_path, monkeypatch):
    path = tmp_path / "A" / "reviewed group" / "image.webp"
    path.parent.mkdir(parents=True)
    with Image.new("RGB", (64, 64), (120, 40, 10)) as img:
        img.save(path, lossless=True)
        pixel = pixel_sha256(img)
    monkeypatch.setattr(split, "NEW_SOURCE", tmp_path)
    monkeypatch.setitem(split.SOURCE_ROOTS, "added", tmp_path)
    row = dict(origin="added", relative_path=path.relative_to(tmp_path).as_posix(),
               frame_policy="single_frame", frame_count=1, bytes=path.stat().st_size,
               raw_sha256=sha256_file(path), pixel_sha256=pixel, crop=None)
    with split.read_media(row, []) as decoded:
        assert pixel_sha256(decoded) == pixel
    with pytest.raises(ValueError, match="raw/pixel"):
        split.read_media({**row, "pixel_sha256": "0" * 64}, [])


def row(label, number, partition, role):
    key = f"{label}-{number}"
    return dict(source_label=label, raw_sha256=key, pixel_sha256=key,
                leakage_group=label, view_group=key, partition=partition, role=role)


@pytest.mark.parametrize("mutation, error", [
    ("cross_source", "overlap"),
    ("protected_hash", "Protected"),
    ("blocked_label", "Excluded"),
    ("repeated_view", "roles"),
    ("evaluation_crop", "crop policy"),
])
def test_seal_rejects_invalid_roles_or_leakage(mutation, error):
    tr = [row("train", i, "train", "train") for i in range(2)]
    val = [row("validation", 0, "validation", "gallery")]
    hold = [row("known", 0, "proxy", "gallery"), row("known", 1, "proxy", "gallery"),
            row("known", 2, "proxy", "query_known"), row("new", 0, "proxy", "query_unknown")]
    blocked = set()
    protected = {"raw_sha256": set(), "pixel_sha256": set()}
    split.check_partition(tr, val, hold, blocked, protected)
    if mutation == "cross_source":
        hold[0]["leakage_group"] = "train"
    elif mutation == "protected_hash":
        protected["pixel_sha256"].add(tr[0]["pixel_sha256"])
    elif mutation == "blocked_label":
        blocked.add("train")
    elif mutation == "repeated_view":
        hold[1]["view_group"] = hold[2]["view_group"]
    elif mutation == "evaluation_crop":
        hold[1]["crop"] = [1, 1, 30, 30]
    with pytest.raises(ValueError, match=error):
        split.check_partition(tr, val, hold, blocked, protected)
