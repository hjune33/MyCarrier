"""Synthetic contract tests; no research identity decisions or model execution."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2_data import (FIELDS, LEGACY_TEST_LABELS, V2DataError, load_v2_dataset,
                     partition_counts, pixel_sha256, read_v2_image, sha256_file,
                     validate_records)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def image_row(root, label, view, partition, role, *, suffix=".png", mode="RGB"):
    relative = f"{label}/session01/view{view}{suffix}"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    color = (int(label[1:]) % 255, view * 55, 73)
    if mode == "RGBA":
        color += (100,)
    image = Image.new(mode, (24 + view, 20 + view), color)
    image.save(path)
    with Image.open(path) as source:
        oriented = ImageOps.exif_transpose(source)
        if "A" in oriented.getbands():
            rgba = oriented.convert("RGBA")
            representative = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
        else:
            representative = oriented.convert("RGB")
        pixels = pixel_sha256(representative)
        frames = getattr(source, "n_frames", 1)
    return {"source_label": label, "relative_path": relative, "raw_sha256": sha256_file(path),
            "pixel_sha256": pixels, "partition": partition, "role": role,
            "leakage_group": "source:" + label, "view_group": f"view:{label}:{view}",
            "label_scope": "proxy", "frame_policy": "single_frame", "frame_count": str(frames),
            "bytes": str(path.stat().st_size), "eligible_gallery_query": "true",
            "gallery_query_reviewed": "true"}


def protocol_for(rows):
    return {"schema_version": "carrier-v2-protocol-v1", "negative_policy": "mask_uncertain",
            "preprocessing": {"representative": "exif_rgb_white_alpha", "resize_shorter": 256,
                              "center_crop": 224, "augmentation": False},
            "reserved_source_labels": sorted(LEGACY_TEST_LABELS | {"C09", "C10"}),
            "reserved_raw_sha256": [], "reserved_pixel_sha256": [], "reserved_leakage_groups": [],
            "approved_frame0_raw_sha256": [], "historical_development_source_labels": ["C201"],
            "uncertain_id_pairs": [], "confirmed_distinct_id_pairs": [],
            "leakage_groups": {row["source_label"]: row["leakage_group"] for row in rows},
            "source_relation_groups": [], "partition_counts": partition_counts(rows)}


def bundle_write(bundle, rows, protocol, *, external=None):
    bundle.mkdir(exist_ok=True)
    with (bundle / "dataset.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*FIELDS, "eligible_gallery_query", "gallery_query_reviewed"])
        writer.writeheader()
        writer.writerows(rows)
    write_json(bundle / "protocol.json", protocol)
    lock = {"schema_version": "carrier-v2-lock-v1", "manifest_path": "dataset.csv",
            "protocol_path": "protocol.json", "locked_before_model_selection": True,
            "new_test_inference_executed": False,
            "files": {name: sha256_file(bundle / name) for name in ("dataset.csv", "protocol.json")},
            "external_files": external or {}}
    write_json(bundle / "dataset-lock.json", lock)
    return sha256_file(bundle / "dataset-lock.json")


@pytest.fixture
def fixture(tmp_path):
    source = tmp_path / "source"
    rows = []
    for label, partition, roles in (
        ("C201", "train", ("train", "train")),
        ("C202", "validation", ("gallery", "query_known")),
        ("C203", "validation", ("query_unknown", "query_unknown")),
        ("C204", "test", ("gallery", "query_known")),
        ("C205", "test", ("query_unknown", "query_unknown")),
    ):
        for view, role in enumerate(roles):
            rows.append(image_row(source, label, view, partition, role))
    protocol = protocol_for(rows)
    bundle = tmp_path / "bundle"
    digest = bundle_write(bundle, rows, protocol)
    return source, bundle, rows, protocol, digest


def test_locked_load_is_read_only_and_returns_copies(fixture):
    source, bundle, rows, protocol, digest = fixture
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for root in (source, bundle) for p in root.rglob("*") if p.is_file()}
    dataset = load_v2_dataset(bundle, source, expected_lock_sha256=digest)
    assert len(dataset.rows) == 10
    assert len(dataset.rows_for("train")) == 2
    assert dataset.lock_sha256 == digest
    copy_rows = dataset.rows
    copy_rows[0]["source_label"] = "C999"
    assert dataset.rows[0]["source_label"] == "C201"
    assert dataset.protocol == protocol
    with dataset.read(dataset.rows[0]) as image:
        assert image.mode == "RGB"
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".webp", ".heic", ".avif"])
def test_supported_formats_really_decode(tmp_path, suffix):
    # The test environment intentionally includes pillow-heif and native AVIF.
    row = image_row(tmp_path, "C201", 0, "train", "train", suffix=suffix)
    with read_v2_image(tmp_path, row) as image:
        assert image.mode == "RGB"
        assert pixel_sha256(image) == row["pixel_sha256"]


def test_white_alpha_and_exif_representative_match_audit(tmp_path):
    row = image_row(tmp_path, "C201", 0, "train", "train", mode="RGBA")
    with read_v2_image(tmp_path, row) as image:
        assert image.getpixel((0, 0)) == (234, 155, 184)
    path = tmp_path / row["relative_path"]
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (13, 19), (21, 32, 43)).save(path, exif=exif)
    row.update(raw_sha256=sha256_file(path), bytes=str(path.stat().st_size))
    with Image.open(path) as original:
        representative = ImageOps.exif_transpose(original).convert("RGB")
        row["pixel_sha256"] = pixel_sha256(representative)
    with read_v2_image(tmp_path, row) as image:
        assert image.size == (19, 13)


@pytest.mark.parametrize("change,error", [
    (lambda rows, p: rows[0].update(partition="test"), "Train/evaluation"),
    (lambda rows, p: rows[1].update(partition="validation", role="query_unknown"), "Historical development"),
    (lambda rows, p: rows[3].update(view_group=rows[2]["view_group"]), "two reviewed distinct views"),
    (lambda rows, p: rows[2].update(role="query_unknown"), "Known ID"),
    (lambda rows, p: rows[4].update(role="gallery"), "Known ID"),
    (lambda rows, p: rows[2].update(eligible_gallery_query="false"), "whole-object"),
    (lambda rows, p: rows[0].update(label_scope="verified_physical"), "proxy scope"),
    (lambda rows, p: rows[0].update(leakage_group="invented"), "pinned protocol"),
    (lambda rows, p: rows[0].update(source_label="C202"), "Folder label"),
    (lambda rows, p: rows[0].update(raw_sha256=rows[1]["raw_sha256"]), "Duplicate manifest"),
    (lambda rows, p: rows[0].update(pixel_sha256=rows[1]["pixel_sha256"]), "Duplicate manifest"),
    (lambda rows, p: rows[0].update(frame_count="2"), "Multiple frames"),
    (lambda rows, p: rows[0].update(frame_count="1.0"), "Invalid integer"),
    (lambda rows, p: p["partition_counts"]["train"].update(images=3), "count mismatch"),
    (lambda rows, p: p.update(negative_policy="all_different_ids_are_confirmed_distinct"), "remain masked"),
    (lambda rows, p: p.update(reserved_source_labels=[]), "omitted old Test"),
    (lambda rows, p: p["reserved_raw_sha256"].append(rows[0]["raw_sha256"]), "Reserved evaluation"),
    (lambda rows, p: p["reserved_pixel_sha256"].append(rows[0]["pixel_sha256"]), "Reserved evaluation"),
    (lambda rows, p: p["reserved_leakage_groups"].append(rows[0]["leakage_group"]), "Reserved evaluation"),
])
def test_contract_rejects_leaks_and_false_approvals(fixture, change, error):
    _, _, rows, protocol, _ = fixture
    change(rows, protocol)
    with pytest.raises(V2DataError, match=error):
        validate_records(rows, protocol)


def test_reservation_and_old_development_propagate_through_absent_ids(fixture):
    _, _, rows, protocol, _ = fixture
    protocol["leakage_groups"]["C09"] = rows[2]["leakage_group"]
    with pytest.raises(V2DataError, match="Reserved evaluation"):
        validate_records(rows, protocol)
    del protocol["leakage_groups"]["C09"]
    protocol["historical_development_source_labels"].append("C206")
    protocol["leakage_groups"]["C206"] = rows[2]["leakage_group"]
    with pytest.raises(V2DataError, match="development source component"):
        validate_records(rows, protocol)


def test_source_group_cannot_cross_partition_or_unknown_enrollment(fixture):
    _, _, rows, protocol, _ = fixture
    for row in rows:
        if row["source_label"] == "C204":
            row["leakage_group"] = "source:C202"
    protocol["leakage_groups"]["C204"] = "source:C202"
    with pytest.raises(V2DataError, match="component crossed partitions"):
        validate_records(rows, protocol)
    for row in rows:
        if row["source_label"] == "C204":
            row["leakage_group"] = "source:C204"
        if row["source_label"] == "C203":
            row["leakage_group"] = "source:C202"
    protocol["leakage_groups"].update(C204="source:C204", C203="source:C202")
    with pytest.raises(V2DataError, match="Unknown and enrolled"):
        validate_records(rows, protocol)


def test_declared_source_components_cannot_be_relabelled_independently(fixture):
    _, _, rows, protocol, _ = fixture
    protocol["source_relation_groups"] = [["C202", "C204"]]
    with pytest.raises(V2DataError, match="Declared source relationship"):
        validate_records(rows, protocol)


def test_uncertain_pairs_mask_positive_denominator_and_mining_relation(fixture):
    source, bundle, rows, protocol, _ = fixture
    rows.extend(image_row(source, "C206", view, "train", "train") for view in (0, 1))
    protocol["leakage_groups"]["C206"] = "source:C206"
    protocol["partition_counts"] = partition_counts(rows)
    protocol["uncertain_id_pairs"] = [["C201", "C206"]]
    digest = bundle_write(bundle, rows, protocol)
    dataset = load_v2_dataset(bundle, source, expected_lock_sha256=digest)
    assert dataset.relation("C201", "C206") == "masked"
    assert dataset.relation("C206", "C201") == "masked"
    assert dataset.relation("C201", "C201") == "positive"
    assert dataset.relation("C201", "C204") == "negative"
    assert dataset.pair_relation(dataset.rows[0], dataset.rows[0]) == "masked"
    assert dataset.pair_relation(dataset.rows[0], dataset.rows[1]) == "positive"
    assert dataset.pair_relation(dataset.rows[0], dataset.rows[-1]) == "masked"
    with pytest.raises(V2DataError, match="outside locked membership"):
        dataset.pair_relation(dict(dataset.rows[0], view_group="fabricated"), dataset.rows[1])
    with pytest.raises(V2DataError, match="outside locked membership"):
        dataset.relation("C999", "C201")
    protocol["confirmed_distinct_id_pairs"] = [["C206", "C201"]]
    with pytest.raises(V2DataError, match="Conflicting"):
        validate_records(rows, protocol)


def test_unresolved_identity_component_cannot_enter_evaluation(fixture):
    _, _, rows, protocol, _ = fixture
    protocol["uncertain_id_pairs"] = [["C202", "C299"]]
    with pytest.raises(V2DataError, match="Train-only and masked"):
        validate_records(rows, protocol)


def test_pinned_minimum_known_unknown_population_is_enforced(fixture):
    _, _, rows, protocol, _ = fixture
    protocol["minimum_known_unknown_ids_per_eval_split"] = 5
    with pytest.raises(V2DataError, match="minimum known/unknown"):
        validate_records(rows, protocol)


@pytest.mark.parametrize("reviewed", [None, "false", "", "yes"])
def test_evaluation_eligibility_cannot_replace_explicit_image_review(fixture, reviewed):
    _, _, rows, protocol, _ = fixture
    row = rows[2]  # A synthetic eligible gallery photo; no research approval.
    assert row["eligible_gallery_query"] == "true"
    if reviewed is None:
        row.pop("gallery_query_reviewed")
    else:
        row["gallery_query_reviewed"] = reviewed
    with pytest.raises(V2DataError, match="explicit per-image"):
        validate_records(rows, protocol)


@pytest.mark.parametrize("relative", ["/etc/passwd", "../x.png", "C201/session01/../../x.png",
                                     "C201\\session01\\x.png", "C201//session01/x.png"])
def test_unsafe_source_paths_rejected(fixture, relative):
    source, _, rows, _, _ = fixture
    row = dict(rows[0], relative_path=relative)
    with pytest.raises(V2DataError, match="Unsafe relative path"):
        read_v2_image(source, row)


def test_symlink_source_and_root_rejected(fixture, tmp_path):
    source, _, rows, _, _ = fixture
    path = source / rows[0]["relative_path"]
    original = path.read_bytes()
    outside = tmp_path / "outside.png"
    outside.write_bytes(original)
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(V2DataError, match="Symlink"):
        read_v2_image(source, rows[0])
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(V2DataError, match="root must not be a symlink"):
        read_v2_image(alias, rows[1])


def test_byte_pixel_and_extension_mismatch_rejected(fixture):
    source, _, rows, _, _ = fixture
    row = dict(rows[0], pixel_sha256="0" * 64)
    with pytest.raises(V2DataError, match="pixel hash mismatch"):
        read_v2_image(source, row)
    path = source / rows[0]["relative_path"]
    path.write_bytes(path.read_bytes() + b"unexpected bytes")
    with pytest.raises(V2DataError, match="byte/hash mismatch"):
        read_v2_image(source, rows[0])
    jpg_path = path.with_suffix(".jpg")
    jpg_path.write_bytes(path.read_bytes())
    row.update(relative_path=str(jpg_path.relative_to(source)), raw_sha256=sha256_file(jpg_path),
               bytes=str(jpg_path.stat().st_size))
    with pytest.raises(V2DataError, match="extension/format mismatch"):
        read_v2_image(source, row)


def test_frame0_cannot_be_self_authorized(fixture):
    source, _, rows, protocol, _ = fixture
    row = rows[0]
    row.update(frame_policy="frame0_approved", relative_path=row["relative_path"].replace(".png", ".jpg"))
    with pytest.raises(V2DataError, match="pinned historical approval"):
        validate_records(rows, protocol)
    with pytest.raises(V2DataError):
        read_v2_image(source, row)


def test_lock_and_bundle_tampering_fail_even_without_media_readback(fixture):
    source, bundle, rows, protocol, digest = fixture
    with pytest.raises(V2DataError, match="lock SHA"):
        load_v2_dataset(bundle, source, expected_lock_sha256="0" * 64, verify_images=False)
    (bundle / "dataset.csv").write_bytes((bundle / "dataset.csv").read_bytes() + b"\n")
    with pytest.raises(V2DataError, match="Bundle member hash"):
        load_v2_dataset(bundle, source, expected_lock_sha256=digest, verify_images=False)


def test_external_evidence_requires_explicit_root_and_readback(fixture, tmp_path):
    source, bundle, rows, protocol, _ = fixture
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "evidence.json").write_text("original historical evidence", encoding="utf-8")
    external = {"evidence.json": sha256_file(repo / "evidence.json")}
    digest = bundle_write(bundle, rows, protocol, external=external)
    with pytest.raises(V2DataError, match="repository_root"):
        load_v2_dataset(bundle, source, expected_lock_sha256=digest)
    load_v2_dataset(bundle, source, expected_lock_sha256=digest, repository_root=repo)
    (repo / "evidence.json").write_text("changed evidence", encoding="utf-8")
    with pytest.raises(V2DataError, match="External evidence hash"):
        load_v2_dataset(bundle, source, expected_lock_sha256=digest, repository_root=repo)


@pytest.mark.parametrize("location", ["lock", "protocol"])
def test_duplicate_json_keys_rejected(fixture, location):
    source, bundle, _, _, _ = fixture
    if location == "lock":
        path = bundle / "dataset-lock.json"
        path.write_text('{"schema_version":"carrier-v2-lock-v1",' + path.read_text()[1:], encoding="utf-8")
    else:
        path = bundle / "protocol.json"
        path.write_text('{"schema_version":"carrier-v2-protocol-v1",' + path.read_text()[1:], encoding="utf-8")
        lock = json.loads((bundle / "dataset-lock.json").read_text())
        lock["files"]["protocol.json"] = sha256_file(path)
        write_json(bundle / "dataset-lock.json", lock)
    digest = sha256_file(bundle / "dataset-lock.json")
    with pytest.raises(V2DataError, match="Duplicate JSON key"):
        load_v2_dataset(bundle, source, expected_lock_sha256=digest)


@pytest.mark.parametrize("flag,value", [("locked_before_model_selection", "true"),
                                        ("new_test_inference_executed", "false"),
                                        ("new_test_inference_executed", True)])
def test_lock_requires_real_boolean_preselection_flags(fixture, flag, value):
    source, bundle, _, _, _ = fixture
    lock = json.loads((bundle / "dataset-lock.json").read_text())
    lock[flag] = value
    write_json(bundle / "dataset-lock.json", lock)
    with pytest.raises(V2DataError, match="pre-model-selection"):
        load_v2_dataset(bundle, source, expected_lock_sha256=sha256_file(bundle / "dataset-lock.json"))
