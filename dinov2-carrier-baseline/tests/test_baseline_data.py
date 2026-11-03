"""Frozen dataset guards tested with synthetic photos, never research approvals."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_core import _rgb, sha256_file
from baseline_data import _validate_splits, ensure_output_directory, load_phase2_dataset, read_representative_image
from review_dataset import REVIEW_FIELDS, SCHEMAS, membership_hash
from split_dataset import build_protocol


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def rgb_digest(image):
    result = hashlib.sha256(f"RGB:{image.width}:{image.height}:".encode("ascii"))
    result.update(image.tobytes())
    return result.hexdigest()


def image_row(data, relative):
    path = data / relative
    with Image.open(path) as image:
        frames = getattr(image, "n_frames", 1)
        frame = _rgb(image)
        pixels = rgb_digest(frame)
        frame.close()
        return {"relative_path": relative, "sha256": sha256_file(path),
                "frame_index": "0", "frame_count": str(frames),
                "view_pixel_sha256": pixels,
                "view_policy": "reviewed-mpo-primary-rgb-v1" if frames > 1 else "single-frame-rgb-v1",
                "frame_review_approved": "yes" if frames > 1 else "not_required"}


@pytest.fixture(scope="module")
def frozen_synthetic(tmp_path_factory):
    """120 eligible IDs meet the unchanged 5-known/5-unknown evaluation rule."""
    root = tmp_path_factory.mktemp("baseline-data-fixture")
    data, phase2 = root / "source", root / "phase2"
    phase2.mkdir()
    reviews = phase2 / "review_inputs"
    reviews.mkdir()
    rows, id_groups = [], {}
    for index in range(1, 123):
        label = f"C{index:02d}"
        eligible = label not in {"C09", "C10"}
        group = []
        for view in range(2):
            relative = f"{label}/session01/photo{view}.png"
            path = data / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 12), (index, view * 90, 37)).save(path)
            raw = image_row(data, relative)
            row = {field: "" for field in REVIEW_FIELDS}
            row.update(raw, source_label=label, session="session01", pixel_sha256=raw["view_pixel_sha256"],
                       decode_status="ok", format="PNG", mode="RGB", width="16", height="12",
                       bytes=str(path.stat().st_size), review_state="provisional_listing" if eligible else "review_required",
                       proxy_label_id=label if eligible else "", target_id="proxy:" + label if eligible else "",
                       evidence_tier="folder_reviewed" if eligible else "", source_type="unknown" if eligible else "",
                       provenance="reviewed_photo", ai_status="reviewed_no_ai",
                       reviewer="synthetic_fixture_only", reviewed_at="2026-11-02",
                       evidence="Synthetic software fixture; no research label is approved.")
            # The derived reader-only flag is not a Phase 2 inventory column.
            row.pop("frame_review_approved")
            rows.append(row); group.append(row)
        id_groups[label] = group
    context = {"schema_version": "carrier-review-v2", "phase1_artifacts": {},
               "source_membership_sha256": membership_hash(rows),
               "id_memberships": {label: membership_hash(group) for label, group in id_groups.items()}}
    write_json(reviews / "review_context.json", context)
    ids = [{"source_label": label, "membership_sha256": context["id_memberships"][label],
            **{field: group[0].get(field, "") for field in REVIEW_FIELDS}} for label, group in id_groups.items()]
    images = [{"relative_path": row["relative_path"], "sha256": row["sha256"],
               **{field: "" for field in REVIEW_FIELDS}} for row in rows]
    holdouts = []
    for index in range(5):
        h = {field: "" for field in SCHEMAS["holdouts.csv"]}
        h.update(aux_id=f"aux{index + 1}", source_labels=("C09", "C10")[index] if index < 2 else "",
                 source_state="existing" if index < 2 else "awaiting_photos",
                 reservation_status="reserved", capture_status="pending", reviewer="synthetic_fixture_only",
                 reviewed_at="2026-11-02", evidence="Synthetic reserved source or future empty registration.")
        holdouts.append(h)
    values = {"id_reviews.csv": ids, "image_reviews.csv": images, "holdouts.csv": holdouts}
    for name, fields in SCHEMAS.items():
        write_csv(reviews / name, values.get(name, []), fields)
    hashes = {name: sha256_file(reviews / name) for name in (*SCHEMAS, "review_context.json")}
    summary = build_protocol(rows, [], holdouts, [], phase2, context={"input_hashes": hashes, "integrity_ok": True})
    assert summary["proxy_ready"]
    assert summary["protocols"]["proxy_listing_v1"]["target_counts"] == [72, 24, 24]
    write_csv(phase2 / "review_inventory.csv", rows)
    write_csv(phase2 / "proxy_manifest.csv", [r for r in rows if r["review_state"] == "provisional_listing"])
    states = Counter(r["review_state"] for r in rows)
    summary.update(schema_version="carrier-review-v2", image_count=len(rows), id_count=len(id_groups), input_hashes=hashes,
                   review_counts={state: states[state] for state in ("excluded", "provisional_listing", "review_required", "verified_physical")},
                   accepted_images=states["provisional_listing"])
    write_json(phase2 / "summary.json", summary)
    args = {"expected_protocol_sha256": sha256_file(phase2 / "protocol.json"),
            "expected_contract_sha256": sha256_file(phase2 / "training_contract.json"),
            "expected_inventory_sha256": sha256_file(phase2 / "review_inventory.csv"),
            "expected_counts": (72, 24, 24)}
    return root, args


@pytest.fixture
def frozen_copy(tmp_path, frozen_synthetic):
    root, args = frozen_synthetic
    shutil.copytree(root, tmp_path / "fixture")
    clone = tmp_path / "fixture"
    return clone / "phase2", clone / "source", dict(args)


def test_fixed_membership_and_requested_folds_are_read_only(frozen_copy):
    phase2, data, args = frozen_copy
    before = {p: p.read_bytes() for p in (*phase2.rglob("*"), *data.rglob("*")) if p.is_file()}
    dataset = load_phase2_dataset(phase2, data, **args)
    assert len(dataset.rows) == len(dataset.all_split_rows) == 240
    assert len(dataset.inventory_rows) == 244
    assert [len(dataset.rows_for(fold)) for fold in ("train", "validation", "test")] == [144, 48, 48]
    subset = dataset.rows_for("train", "validation")
    assert len(subset) == 192 and {r["split"] for r in subset} == {"train", "validation"}
    assert not any(r["source_label"] in {"C09", "C10"} for r in dataset.rows)
    assert dataset.rows_for("validation", "train") == subset
    subset[0]["target_id"] = "mutated_copy"
    assert dataset.rows[0]["target_id"] != "mutated_copy"
    assert all(p.read_bytes() == blob for p, blob in before.items())
    with pytest.raises(ValueError, match="Only train"):
        dataset.rows_for("unused")


@pytest.mark.parametrize("field,file_name", [("expected_protocol_sha256", "protocol.json"),
                                               ("expected_contract_sha256", "training_contract.json"),
                                               ("expected_inventory_sha256", "review_inventory.csv")])
def test_every_trusted_anchor_is_checked(frozen_copy, field, file_name):
    phase2, data, args = frozen_copy
    args[field] = "0" * 64
    with pytest.raises(ValueError, match=file_name.replace(".", r"\.")):
        load_phase2_dataset(phase2, data, **args)


def test_changed_split_cannot_be_authorized_by_a_ready_boolean(frozen_copy):
    phase2, data, args = frozen_copy
    rows = read_csv(phase2 / "split_manifest.csv")
    rows[0]["split"] = "train" if rows[0]["split"] != "train" else "test"
    write_csv(phase2 / "split_manifest.csv", rows)
    assert json.loads((phase2 / "summary.json").read_text())["proxy_ready"]
    with pytest.raises(ValueError, match="file/hash mismatch"):
        load_phase2_dataset(phase2, data, **args)


def test_rehashed_contract_is_rejected_without_a_new_trusted_contract(frozen_copy):
    phase2, data, args = frozen_copy
    contract = json.loads((phase2 / "training_contract.json").read_text())
    contract["files"]["split_manifest.csv"] = "1" * 64
    write_json(phase2 / "training_contract.json", contract)
    with pytest.raises(ValueError, match="training_contract.json hash mismatch"):
        load_phase2_dataset(phase2, data, **args)


@pytest.mark.parametrize("change", ["modified", "missing", "extra"])
def test_source_integrity_is_measured_not_taken_from_summary(frozen_copy, change):
    phase2, data, args = frozen_copy
    path = data / "C01/session01/photo0.png"
    if change == "modified":
        Image.new("RGB", (16, 12), "magenta").save(path)
    elif change == "missing":
        path.unlink()
    else:
        Image.new("RGB", (16, 12), "orange").save(path.with_name("extra.png"))
    with pytest.raises(ValueError, match="Source (SHA-256|structure/membership)"):
        load_phase2_dataset(phase2, data, **args)


def test_source_symlink_is_rejected_even_for_identical_bytes(frozen_copy):
    phase2, data, args = frozen_copy
    path = data / "C01/session01/photo0.png"
    external = data.parent / "same.png"
    shutil.copyfile(path, external); path.unlink(); path.symlink_to(external)
    with pytest.raises(ValueError, match="Source structure/membership"):
        load_phase2_dataset(phase2, data, **args)


def test_phase2_artifact_symlink_is_rejected(frozen_copy):
    phase2, data, args = frozen_copy
    path = phase2 / "split_manifest.csv"
    external = phase2.parent / "split.csv"
    shutil.copyfile(path, external); path.unlink(); path.symlink_to(external)
    with pytest.raises(ValueError, match="Symlink"):
        load_phase2_dataset(phase2, data, **args)


def test_ancestor_alias_is_canonicalized_but_selected_source_root_symlink_is_rejected(frozen_copy):
    phase2, data, args = frozen_copy
    alias = phase2.parent.parent / "ancestor-alias"
    alias.symlink_to(phase2.parent, target_is_directory=True)
    dataset = load_phase2_dataset(alias / phase2.name, alias / data.name, **args)
    assert dataset.phase2_dir == phase2.resolve() and dataset.data_root == data.resolve()
    direct_alias = phase2.parent / "source-link"
    direct_alias.symlink_to(data, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        load_phase2_dataset(phase2, direct_alias, **args)


def test_wrong_expected_split_counts_are_not_silently_relaxed(frozen_copy):
    phase2, data, args = frozen_copy
    args["expected_counts"] = (71, 24, 25)
    with pytest.raises(ValueError, match="ID counts differ"):
        load_phase2_dataset(phase2, data, **args)


def test_false_readiness_still_blocks_correctly_hashed_files(frozen_copy):
    phase2, data, args = frozen_copy
    summary = json.loads((phase2 / "summary.json").read_text())
    summary["proxy_ready"] = False
    write_json(phase2 / "summary.json", summary)
    with pytest.raises(ValueError, match="proxy_ready"):
        load_phase2_dataset(phase2, data, **args)


@pytest.mark.parametrize("change,match", [("analysis", "Summary analysis"),
                                          ("reservation", "Summary reservation"),
                                          ("review_counts", "Summary label counts"),
                                          ("accepted_images", "Summary label counts")])
def test_summary_claims_are_cross_checked_against_frozen_evidence(frozen_copy, change, match):
    phase2, data, args = frozen_copy
    summary = json.loads((phase2 / "summary.json").read_text())
    if change == "analysis":
        summary["protocols"]["proxy_listing_v1"]["target_counts"][0] += 1
    elif change == "reservation":
        summary["reservation_registry"][0]["reserved"] = False
    elif change == "review_counts":
        summary["review_counts"]["excluded"] = 1
    else:
        summary["accepted_images"] += 1
    write_json(phase2 / "summary.json", summary)
    with pytest.raises(ValueError, match=match):
        load_phase2_dataset(phase2, data, **args)


def trust_changed_split_contract(phase2, args):
    """A fixture caller explicitly trusts the new bytes, not their semantics."""
    contract = json.loads((phase2 / "training_contract.json").read_text())
    contract["files"]["split_manifest.csv"] = sha256_file(phase2 / "split_manifest.csv")
    write_json(phase2 / "training_contract.json", contract)
    digest = sha256_file(phase2 / "training_contract.json")
    args["expected_contract_sha256"] = digest
    summary = json.loads((phase2 / "summary.json").read_text())
    summary["training_contract_sha256"] = digest
    write_json(phase2 / "summary.json", summary)


def test_even_a_retrusted_contract_cannot_allow_a_leakage_group_crossing(frozen_copy):
    phase2, data, args = frozen_copy
    rows = read_csv(phase2 / "split_manifest.csv")
    train = next(r for r in rows if r["split"] == "train")
    validation = next(r for r in rows if r["split"] == "validation")
    validation["leakage_group_id"] = train["leakage_group_id"]
    write_csv(phase2 / "split_manifest.csv", rows)
    trust_changed_split_contract(phase2, args)
    with pytest.raises(ValueError, match="leakage group crosses"):
        load_phase2_dataset(phase2, data, **args)


@pytest.mark.parametrize("query_fold", ["validation", "test"])
def test_even_a_retrusted_contract_cannot_split_repeated_views_across_gallery_query(frozen_copy, query_fold):
    phase2, data, args = frozen_copy
    rows = read_csv(phase2 / "split_manifest.csv")
    gallery = next(r for r in rows if r["split"] == "validation" and r["role"] == "gallery")
    query = next(r for r in rows if r["split"] == query_fold and r["role"] == "query")
    query["duplicate_view_group_id"] = gallery["duplicate_view_group_id"]
    write_csv(phase2 / "split_manifest.csv", rows)
    trust_changed_split_contract(phase2, args)
    with pytest.raises(ValueError, match="Repeated view"):
        load_phase2_dataset(phase2, data, **args)


def test_split_semantics_reject_known_unknown_overlap_with_unchanged_id_count(frozen_copy):
    phase2, data, args = frozen_copy
    dataset = load_phase2_dataset(phase2, data, **args)
    rows = dataset.rows_for()
    gallery = next(r for r in rows if r["split"] == "validation" and r["role"] == "gallery")
    unknown = next(r for r in rows if r["split"] == "validation" and r["role"] == "unknown_query")
    original_unknown = unknown["target_id"]
    assert sum(r["target_id"] == original_unknown for r in rows) == 2
    # Keep the other image of this unknown ID, so the fold's total ID count
    # stays unchanged and cannot itself explain the rejection.
    unknown["target_id"] = gallery["target_id"]
    with pytest.raises(ValueError, match="identity definitions are ambiguous"):
        _validate_splits(rows, rows, dataset.protocol, args["expected_counts"])


def test_even_a_retrusted_contract_cannot_relabel_a_canonical_target(frozen_copy):
    phase2, data, args = frozen_copy
    rows = read_csv(phase2 / "split_manifest.csv")
    gallery = next(r for r in rows if r["split"] == "validation" and r["role"] == "gallery")
    query = next(r for r in rows if r["split"] == "validation" and r["role"] == "query"
                 and r["target_id"] != gallery["target_id"])
    query["target_id"] = gallery["target_id"]
    write_csv(phase2 / "split_manifest.csv", rows)
    trust_changed_split_contract(phase2, args)
    with pytest.raises(ValueError, match="Canonical target differs"):
        load_phase2_dataset(phase2, data, **args)


def test_output_guard_protects_inputs_ancestors_and_existing_results(frozen_copy):
    phase2, data, args = frozen_copy
    dataset = load_phase2_dataset(phase2, data, **args)
    for output in (data / "cache", phase2 / "result", phase2.parent):
        with pytest.raises(ValueError, match="overlap"):
            ensure_output_directory(output, dataset)
    output = phase2.parent / "new-output"
    assert ensure_output_directory(output, dataset) == output
    assert not output.exists()
    output.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        ensure_output_directory(output, dataset)
    assert ensure_output_directory(output, dataset, allow_existing=True) == output


@pytest.mark.parametrize("kind", ["rgb", "exif", "alpha", "webp", "heic"])
def test_representative_decode_matches_audited_rgb_and_preserves_bytes(tmp_path, kind):
    data = tmp_path / "source"
    folder = data / "C01/session01"
    folder.mkdir(parents=True)
    if kind == "exif":
        path = folder / "orientation.jpg"
        exif = Image.Exif(); exif[274] = 6
        Image.new("RGB", (40, 20), "blue").save(path, exif=exif)
    elif kind == "alpha":
        path = folder / "transparent.png"
        Image.new("RGBA", (20, 30), (255, 0, 0, 0)).save(path)
    elif kind == "heic":
        heif = pytest.importorskip("pillow_heif")
        heif.register_heif_opener()
        path = folder / "fixture.HEIC"
        heif.from_pillow(Image.new("RGB", (24, 18), "purple")).save(path, quality=90)
    else:
        path = folder / ("photo.webp" if kind == "webp" else "photo.png")
        Image.new("RGB", (24, 18), (24, 150, 73)).save(path)
    before = path.read_bytes()
    row = image_row(data, path.relative_to(data).as_posix())
    image = read_representative_image(data, row)
    assert image.mode == "RGB"
    assert rgb_digest(image) == row["view_pixel_sha256"]
    if kind == "exif":
        assert image.size == (20, 40)
    if kind == "alpha":
        assert image.getpixel((0, 0)) == (255, 255, 255)
    image.close()
    assert path.read_bytes() == before


def mpo_row(tmp_path):
    data = tmp_path / "source"; path = data / "C01/session01/photo.jpg"
    path.parent.mkdir(parents=True)
    Image.new("RGB", (40, 30), "orange").save(path, format="MPO", save_all=True,
                                                append_images=[Image.new("L", (20, 15), 126)])
    return data, path, image_row(data, path.relative_to(data).as_posix())


def test_mpo_returns_only_the_explicitly_approved_rgb_primary(tmp_path):
    data, path, row = mpo_row(tmp_path)
    before = path.read_bytes()
    image = read_representative_image(data, row)
    assert image.mode == "RGB" and image.size == (40, 30)
    assert rgb_digest(image) == row["view_pixel_sha256"]
    image.close()
    assert path.read_bytes() == before


@pytest.mark.parametrize("field,value,match", [("frame_review_approved", "no", "Unapproved"),
                                               ("frame_index", "1", "frame 0"),
                                               ("view_pixel_sha256", "0" * 64, "pixel SHA"),
                                               ("frame_count", "1", "frame count")])
def test_mpo_cannot_bypass_representative_policy_or_stale_hash(tmp_path, field, value, match):
    data, _, row = mpo_row(tmp_path)
    row[field] = value
    with pytest.raises(ValueError, match=match):
        read_representative_image(data, row)


def test_corrupt_representative_is_an_error_not_a_skipped_sample(tmp_path):
    data = tmp_path / "source"; path = data / "C01/session01/bad.png"
    path.parent.mkdir(parents=True); path.write_bytes(b"corrupt image")
    row = {"relative_path": path.relative_to(data).as_posix(), "sha256": sha256_file(path),
           "frame_index": "0", "frame_count": "1", "view_policy": "single-frame-rgb-v1",
           "view_pixel_sha256": "0" * 64}
    with pytest.raises(ValueError, match="Cannot read approved representative"):
        read_representative_image(data, row)


@pytest.mark.parametrize("relative", ["../outside.png", "/outside.png", "C01\\session01\\photo.png"])
def test_representative_rejects_unsafe_paths_before_opening(tmp_path, relative):
    data = tmp_path / "source"; data.mkdir()
    with pytest.raises(ValueError, match="Unsafe relative path"):
        read_representative_image(data, {"relative_path": relative})
