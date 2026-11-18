#!/usr/bin/env python3
"""Read-only binary/duplicate audit of the expanded Drive mirror.

No model is imported or executed. Decoder success, an exact duplicate, and a
similarity candidate are evidence; none approves a new identity or a v2 split.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import warnings

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "dinov2-carrier-baseline"))
from audit_core import IMAGE_EXTENSIONS, _rgb, perceptual_hash, sha256_file
from audit_contacts import generate_contact_sheets


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def safe_relative(value):
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or ".." in path.parts or "\\" in value
            or path.as_posix() != value or len(path.parts) != 3
            or not re.fullmatch(r"C\d{2,3}", path.parts[0])
            or not re.fullmatch(r"session\d{2,}", path.parts[1])):
        raise ValueError("Unsafe ID/session relative path: " + value)
    return path


def validate_membership(files):
    ids, paths = set(), set()
    for row in files:
        relative = safe_relative(row["relative_path"])
        if row["id"] in ids or str(relative) in paths:
            raise ValueError("Duplicate Drive ID or local path in source manifest")
        if row.get("source_label", relative.parts[0]) != relative.parts[0]:
            raise ValueError("Manifest source label differs from parent path")
        ids.add(row["id"])
        paths.add(str(relative))


def validate_outputs(root, *destinations, protected=()):
    resolved = [dest.resolve() for dest in destinations]
    for index, (dest, target) in enumerate(zip(destinations, resolved)):
        for keep in (root, *map(Path.resolve, protected), *resolved[:index]):
            if target == keep or keep in target.parents or target in keep.parents:
                raise ValueError("Audit outputs must not overlap sources, historical evidence, or each other")
        if dest.exists():
            raise ValueError("Audit output must be new")
        if any(path.is_symlink() for path in (dest, *dest.parents)):
            raise ValueError("Output symlink is not allowed")


def inspect_file(root, entry):
    relative = safe_relative(entry["relative_path"])
    path = root / str(relative)
    ext = path.suffix.lower()
    expected = int(entry.get("bytes", entry.get("size", 0)))
    row = {"relative_path": str(relative), "source_label": relative.parts[0],
        "session": relative.parts[1], "original_name": entry.get("name", path.name),
        "drive_file_id": entry["id"], "expected_bytes": expected,
        "bytes": "", "byte_count_matches_drive": False, "extension": ext,
        "drive_mime_type": entry.get("mime_type", ""), "format": "", "mode": "",
        "width": "", "height": "", "frame_count": "", "decode_status": "unverified",
        "error": "", "sha256": "", "pixel_sha256": "", "phash": "",
        "discovery_extension_supported": ext in IMAGE_EXTENSIONS,
        "is_image_candidate": bool(entry.get("mime_type", "").startswith("image/")
                                   or ext in IMAGE_EXTENSIONS or ext in {".avif", ".gif", ".bmp", ".tif", ".tiff", ".jfif"}),
        "decision": "review_required", "label_scope": "unknown",
        "reason": "", "contact_sheet": "", "v2_label_approved": False,
        "v2_split_assigned": False, "automatic_object_or_identity_detection_run": False}
    reasons = []
    if not path.is_file() or any(p.is_symlink() for p in (path, *path.parents)):
        row.update(decode_status="missing_or_unsafe", error="Missing regular file or symlink")
        reasons.append("missing_or_unsafe_file")
    else:
        row["bytes"] = path.stat().st_size
        row["byte_count_matches_drive"] = row["bytes"] == expected
        row["sha256"] = sha256_file(path)
        if not row["byte_count_matches_drive"]:
            reasons.append("drive_size_mismatch")
        if not row["is_image_candidate"]:
            row["decode_status"] = "non_image"
            reasons.append("non_image_media_not_training_input")
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(path) as image:
                        image.verify()
                    with Image.open(path) as image:
                        row.update(format=image.format or "", mode=image.mode,
                                   frame_count=getattr(image, "n_frames", 1))
                        first = None
                        for index in range(row["frame_count"]):
                            image.seek(index)
                            image.load()
                            decoded = _rgb(image)
                            if index == 0:
                                first = decoded
                            else:
                                decoded.close()
                        if first is None:
                            raise ValueError("No decoded image frames")
                        with first:
                            row.update(width=first.width, height=first.height)
                            digest = hashlib.sha256(f"RGB:{first.width}:{first.height}:".encode("ascii"))
                            digest.update(first.tobytes())
                            row["pixel_sha256"] = digest.hexdigest()
                            row["phash"] = perceptual_hash(first)
                row["decode_status"] = "ok"
                if row["frame_count"] > 1:
                    reasons.append("multiple_frames_need_representative_review")
                expected_formats = {".jpg": {"JPEG"}, ".jpeg": {"JPEG"}, ".png": {"PNG"},
                    ".webp": {"WEBP"}, ".heic": {"HEIF", "HEIC"}, ".heif": {"HEIF", "HEIC"},
                    ".avif": {"AVIF"}}
                if ext in expected_formats and row["format"] not in expected_formats[ext]:
                    reasons.append("extension_format_mismatch")
                if row["width"] < 224 or row["height"] < 224:
                    reasons.append("small_dimension_below_model_crop_size")
            except Exception as exc:
                row.update(decode_status="decoder_failed", error=f"{type(exc).__name__}: {exc}")
                reasons.append("decoder_or_corrupt_file_requires_review")
        if not row["discovery_extension_supported"]:
            reasons.append("extension_not_in_existing_discovery_allowlist")
    match = re.search(r"캐리어\s*0*(\d+)[_\s]", row["original_name"])
    if match and int(match.group(1)) != int(row["source_label"][1:]):
        reasons.append("filename_parent_id_conflict_candidate")
    row["reason"] = ";".join(reasons)
    return row


def duplicate_evidence(rows, max_distance=6):
    groups = []
    for field, kind in (("sha256", "byte_exact"), ("pixel_sha256", "pixel_exact")):
        mapping = defaultdict(list)
        for row in rows:
            if row[field]:
                mapping[row[field]].append(row)
        for digest, members in sorted(mapping.items()):
            if len(members) > 1:
                groups.append({"match_type": kind, "digest": digest, "image_count": len(members),
                    "cross_label": len({r["source_label"] for r in members}) > 1,
                    "source_labels": sorted({r["source_label"] for r in members}),
                    "relative_paths": [r["relative_path"] for r in members],
                    "label_resolution": "review_required_no_automatic_merge"})
    hashed = [(row, int(row["phash"], 16)) for row in rows if row["phash"]]
    candidates = []
    for index, (left, left_hash) in enumerate(hashed):
        for right, right_hash in hashed[index + 1:]:
            distance = (left_hash ^ right_hash).bit_count()
            if distance <= max_distance:
                candidates.append({"left_path": left["relative_path"], "right_path": right["relative_path"],
                    "left_id": left["source_label"], "right_id": right["source_label"],
                    "left_sha256": left["sha256"], "right_sha256": right["sha256"],
                    "phash_distance": distance, "cross_label": left["source_label"] != right["source_label"],
                    "byte_exact": left["sha256"] == right["sha256"],
                    "pixel_exact": left["pixel_sha256"] == right["pixel_sha256"],
                    "resolution": "candidate_only_not_identity_or_duplicate_approval"})
    return groups, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phash-distance", type=int, default=6)
    parser.add_argument("--skip-contact-sheets", action="store_true")
    args = parser.parse_args()
    root = args.data_root.resolve(strict=True)
    validate_outputs(root, args.metadata_dir, args.output_dir,
                     protected=(REPO / "recovery", REPO / "experiments"))
    manifest = read_json(args.source_manifest)
    files = manifest["files"] if isinstance(manifest, dict) else manifest
    validate_membership(files)
    history_dir = REPO / "recovery/2026-11-05/phase2-replay-v1/phase2"
    old_source_path = REPO / "recovery/2026-11-05/source_manifest.json"
    old_inventory_path = history_dir / "review_inventory.csv"
    old_source = {r["id"]: r for r in read_json(old_source_path)["files"]}
    old_inventory = {r["drive_file_id"]: r for r in read_csv(old_inventory_path)}
    old_proxy = {r["relative_path"] for r in read_csv(history_dir / "proxy_manifest.csv")}
    old_split = {r["relative_path"]: r for r in read_csv(history_dir / "split_manifest.csv")}
    old_frames = {r["relative_path"]: r for r in read_csv(history_dir / "review_inputs/frame_reviews.csv")}
    deny_path = REPO / "audits/2026-11-18/evaluation-reservation-denylist.json"
    deny = read_json(deny_path)
    blocked_labels = set(deny["block_source_labels"])
    deny_raw = {r["sha256"] for r in deny["entries"] if r.get("sha256")}
    deny_pixel = {r.get("pixel_sha256") for r in deny["entries"] if r.get("pixel_sha256")}
    deny_pixel.update(r.get("view_pixel_sha256") for r in deny["entries"] if r.get("view_pixel_sha256"))
    source_before = {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
                     for p in root.rglob("*") if p.is_file()}
    rows = []
    for index, entry in enumerate(sorted(files, key=lambda r: r["relative_path"])):
        row = inspect_file(root, entry)
        old = old_inventory.get(row["drive_file_id"])
        original = old_source.get(row["drive_file_id"])
        inherited = bool(old and row["sha256"] == old["sha256"] and row["pixel_sha256"] == old["pixel_sha256"])
        row.update(historical_drive_id=bool(old), historical_raw_sha_matches=bool(old and row["sha256"] == old["sha256"]),
            historical_pixel_sha_matches=bool(old and row["pixel_sha256"] == old["pixel_sha256"]),
            historical_relative_path=old.get("relative_path", "") if old else "",
            historical_drive_name_unchanged=bool(original and original["name"] == row["original_name"]),
            historical_review_state=old.get("review_state", "") if inherited else "",
            historical_proxy_adopted=bool(inherited and old["relative_path"] in old_proxy),
            historical_split=old_split.get(old["relative_path"], {}).get("split", "") if inherited else "",
            historical_role=old_split.get(old["relative_path"], {}).get("role", "") if inherited else "",
            existing_frame0_review_reused=False,
            data_cohort="historical_850" if old else ("new_file_in_old_id" if int(row["source_label"][1:]) <= 175 else "new_id"),
            reservation_status="reserved_evaluation" if row["source_label"] in blocked_labels else "not_directly_reserved")
        frame = old_frames.get(row["relative_path"])
        if (inherited and frame and frame["frame_decision"] == "approved" and frame["frame_index"] == "0"
                and frame["sha256"] == row["sha256"] and frame["view_pixel_sha256"] == row["pixel_sha256"]):
            row["existing_frame0_review_reused"] = True
        if old and not inherited:
            row["reason"] += ";historical_bytes_or_pixels_changed_do_not_inherit_review"
        if not old:
            row["reason"] += ";new_label_provenance_physical_identity_ai_and_object_count_review_required"
        row["reason"] = row["reason"].strip(";")
        rows.append(row)
        if (index + 1) % 100 == 0:
            print(f"Binary audit {index + 1}/{len(files)}", flush=True)
    groups, candidates = duplicate_evidence(rows, args.phash_distance)
    exact_links = defaultdict(set)
    for group in groups:
        for label in group["source_labels"]:
            exact_links[label].update(group["source_labels"])
    reserved_components = set(blocked_labels)
    for row in rows:
        if row["sha256"] in deny_raw or row["pixel_sha256"] in deny_pixel:
            reserved_components.add(row["source_label"])
    while True:
        grown = reserved_components | set().union(*(exact_links[label] for label in reserved_components))
        if grown == reserved_components:
            break
        reserved_components = grown
    near_reserved = set()
    for candidate in candidates:
        if candidate["left_id"] in reserved_components and candidate["right_id"] not in reserved_components:
            near_reserved.add(candidate["right_id"])
        if candidate["right_id"] in reserved_components and candidate["left_id"] not in reserved_components:
            near_reserved.add(candidate["left_id"])
    for row in rows:
        if row["source_label"] in reserved_components and row["source_label"] not in blocked_labels:
            row["reservation_status"] = "quarantine_exact_reserved_component"
        elif row["source_label"] in near_reserved:
            row["reservation_status"] = "quarantine_similarity_to_reserved_requires_human_review"
    args.metadata_dir.mkdir(parents=True, exist_ok=False)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    images = [r for r in rows if r["is_image_candidate"]]
    if not args.skip_contact_sheets:
        mapping = generate_contact_sheets(images, root, args.output_dir)
        for row in images:
            row["contact_sheet"] = mapping.get(row["source_label"], "")
    ids = []
    for label in sorted({r["source_label"] for r in rows}, key=lambda s: int(s[1:])):
        entries = [r for r in rows if r["source_label"] == label]
        decoded = [r for r in entries if r["decode_status"] == "ok"]
        ids.append({"source_label": label, "image_count": sum(r["is_image_candidate"] for r in entries),
            "all_file_count": len(entries), "decode_ok_images": len(decoded),
            "unique_raw_images": len({r["sha256"] for r in decoded}),
            "unique_pixel_images": len({r["pixel_sha256"] for r in decoded}),
            "historical_files": sum(r["historical_drive_id"] for r in entries),
            "new_files": sum(not r["historical_drive_id"] for r in entries),
            "binary_two_distinct_views_available": len({r["pixel_sha256"] for r in decoded}) >= 2,
            "reservation_status": entries[0]["reservation_status"],
            "v2_label_approved": False, "v2_split_assigned": False})
    issues = [{"relative_path": r["relative_path"], "source_label": r["source_label"],
               "sha256": r["sha256"], "issue": reason, "resolution": "review_required"}
              for r in rows for reason in r["reason"].split(";") if reason]
    writes = [("inventory.csv", rows, list(rows[0])), ("id_counts.csv", ids, list(ids[0])),
              ("review_required.csv", issues, ["relative_path", "source_label", "sha256", "issue", "resolution"]),
              ("perceptual_candidates.csv", candidates, ["left_path", "right_path", "left_id", "right_id", "left_sha256", "right_sha256", "phash_distance", "cross_label", "byte_exact", "pixel_exact", "resolution"])]
    for name, values, fields in writes:
        write_csv(args.metadata_dir / name, values, fields)
    write_json(args.metadata_dir / "exact_duplicate_groups.json", groups)
    present_old = {r["drive_file_id"] for r in rows if r["historical_drive_id"]}
    actual_paths = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    expected_paths = {r["relative_path"] for r in files}
    source_after = {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
                    for p in root.rglob("*") if p.is_file()}
    # Re-read every source byte digest after visual evidence generation.
    unchanged = all(sha256_file(root / r["relative_path"]) == r["sha256"]
                    for r in rows if r["sha256"])
    summary = {"schema": "carrier-expanded-binary-audit-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "audit_completed": True, "all_labels_approved": False, "v2_train_ready": False,
        "model_inference_executed": False, "training_executed": False,
        "original_source_files_unchanged": unchanged and source_before == source_after,
        "source_manifest_sha256": sha256_file(args.source_manifest),
        "historical_source_manifest_sha256": sha256_file(old_source_path),
        "historical_review_inventory_sha256": sha256_file(old_inventory_path),
        "reservation_policy_sha256": sha256_file(deny_path), "script_sha256": sha256_file(Path(__file__)),
        "data_root": str(root), "metadata_directory": str(args.metadata_dir.resolve()),
        "contact_sheet_root": str(args.output_dir.resolve()),
        "file_count": len(rows), "image_count": len(images), "source_id_count": len(ids),
        "total_bytes": sum(int(r["bytes"] or 0) for r in rows),
        "cohort_counts": dict(Counter(r["data_cohort"] for r in rows)),
        "extension_counts": dict(Counter(r["extension"] for r in images)),
        "format_counts": dict(Counter(r["format"] for r in images)),
        "decode_status_counts": dict(Counter(r["decode_status"] for r in rows)),
        "size_mismatch_count": sum(not r["byte_count_matches_drive"] for r in rows),
        "historical_850_present": len(present_old), "historical_850_missing_drive_ids": sorted(set(old_source) - present_old),
        "historical_raw_sha_matched": sum(r["historical_raw_sha_matches"] for r in rows),
        "historical_pixel_sha_matched": sum(r["historical_pixel_sha_matches"] for r in rows),
        "historical_frame0_reviews_reused": sum(r["existing_frame0_review_reused"] for r in rows),
        "extra_local_paths": sorted(actual_paths - expected_paths), "missing_local_paths": sorted(expected_paths - actual_paths),
        "exact_duplicate_group_count": len(groups), "cross_id_exact_duplicate_group_count": sum(g["cross_label"] for g in groups),
        "phash_candidate_pair_count": len(candidates), "cross_id_phash_candidate_pair_count": sum(c["cross_label"] for c in candidates),
        "phash_distance_maximum": args.phash_distance,
        "direct_reserved_ids": sorted(blocked_labels, key=lambda s: int(s[1:])),
        "reserved_exact_connected_ids": sorted(reserved_components - blocked_labels, key=lambda s: int(s[1:])),
        "similarity_to_reserved_candidate_ids": sorted(near_reserved, key=lambda s: int(s[1:])),
        "reservation_image_counts": dict(Counter(r["reservation_status"] for r in images)),
        "nonreserved_binary_ids_with_two_distinct_views": sum(i["binary_two_distinct_views_available"] and i["reservation_status"] == "not_directly_reserved" for i in ids),
        "limitations": ["pHash only proposes review candidates; no automatic identity merge or approval.",
            "Contact sheets show frame0 previews only; all frames decoded, new multiframe selection remains unapproved.",
            "No automatic object detector, AI-image detector, or physical-identity inference was run.",
            "All new labels/provenance/physical identity/object count require human review; historical Proxy evidence is not verified physical identity.",
            "Provider file checksum absent unless explicitly supplied; local SHA is not a provider checksum."],
        "runtime_versions": {name: importlib.metadata.version(name) for name in ["Pillow", "numpy", "pillow-heif", "ImageHash"]}}
    write_json(args.metadata_dir / "summary.json", summary)
    hashes = {str(p.relative_to(args.metadata_dir)): sha256_file(p)
              for p in args.metadata_dir.rglob("*") if p.is_file()}
    write_json(args.metadata_dir / "METADATA_SHA256.json", hashes)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not summary["original_source_files_unchanged"]:
        raise ValueError("Source membership or bytes changed during audit")


if __name__ == "__main__":
    main()
