"""Read-only dataset audit; no model imports, label inference, or training.

An image passing byte/decoder checks is *not* an approved physical instance.
Decisions are bound to relative path AND content SHA-256 and kept outside sources.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import warnings
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import imagehash
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False

SCHEMA_VERSION = "carrier-audit-v1"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
EXPECTED_LABELS = {f"C{i:02d}" for i in range(1, 176)} - {"C138"}
DECISIONS = {"approved", "excluded", "review_required"}
LABEL_SCOPES = {"unknown", "provisional_listing", "verified_physical"}
DECISION_FIELDS = ["relative_path", "sha256", "decision", "reason", "label_scope",
                   "listing_id", "product_model_id", "physical_instance_id", "reviewer",
                   "reviewed_at", "evidence", "provenance", "duplicates_reviewed"]
FIELDS = ["relative_path", "source_label", "session", "original_name", "drive_file_id",
          "bytes", "extension", "format", "mode", "width", "height", "frame_count",
          "decode_status", "error", "sha256", "pixel_sha256", "phash", "decision", "reason",
          "label_scope", "listing_id", "product_model_id", "physical_instance_id",
          "reviewer", "reviewed_at", "evidence", "provenance", "duplicates_reviewed",
          "duplicate_candidate_count", "contact_sheet"]


class AuditError(ValueError):
    """Invalid audit request, not successful execution with a smaller dataset."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rgb(image: Image.Image) -> Image.Image:
    oriented = ImageOps.exif_transpose(image)
    if "A" in oriented.getbands() or "transparency" in oriented.info:
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        result = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        result = oriented.convert("RGB")
    result.load()
    return result


def load_rgb(path: Path) -> Image.Image:
    """Decode first image for display/hash; audit separately loads every frame."""
    with Image.open(path) as image:
        return _rgb(image)


def perceptual_hash(image: Image.Image) -> str:
    """ImageHash's standard 64-bit DCT-II pHash, a review candidate only."""
    return str(imagehash.phash(image, hash_size=8, highfreq_factor=4))


def hamming_distance(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def _append_reason(row: dict, reason: str) -> None:
    parts = row.get("reason", "").split(";")
    if reason and reason not in parts:
        row["reason"] = ";".join(p for p in [*parts, reason] if p)


def _relative_name(value: str) -> str:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value:
        raise AuditError(f"Unsafe source manifest relative_path: {value!r}")
    if path.as_posix() != value:
        raise AuditError(f"Non-canonical relative_path: {value!r}")
    return value


def _load_source_manifest(path: Path | None) -> tuple[dict[str, dict], str]:
    if path is None:
        return {}, ""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        files = data["files"]
        if not isinstance(files, list):
            raise TypeError("files must be a list")
        entries = {}
        for item in files:
            relative = _relative_name(item["relative_path"])
            if relative in entries:
                raise AuditError(f"Duplicate source manifest path: {relative}")
            if not isinstance(item["bytes"], int) or item["bytes"] < 0:
                raise AuditError(f"Invalid source byte count: {relative}")
            entries[relative] = item
        return entries, sha256_file(Path(path))
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise AuditError(f"Cannot read source manifest {path}: {error}") from error


def _tree_snapshot(root: Path) -> list[tuple]:
    """No symlink traversal; include directory/file metadata to catch membership changes."""
    records = []
    def fail(error: OSError) -> None:
        raise AuditError(f"Cannot traverse source directory: {error}") from error
    for directory, dirs, files in os.walk(root, followlinks=False, onerror=fail):
        for name in sorted([*dirs, *files]):
            path = Path(directory) / name
            info = path.lstat()
            records.append((path.relative_to(root).as_posix(), info.st_mode, info.st_size, info.st_mtime_ns))
    return sorted(records)


def _scan(root: Path) -> tuple[list[Path], list[str], list[str], list[dict]]:
    paths, labels, errors, ignored = [], [], [], []
    for child in sorted(root.iterdir()):
        if child.is_symlink():
            errors.append(f"symlink_not_allowed:{child.name}")
            continue
        if not child.is_dir():
            if child.suffix.lower() in IMAGE_EXTENSIONS:
                errors.append(f"unexpected_image_depth:{child.name}")
                ignored.append({"relative_path": child.name, "reason": "unassigned_root_image_structure_error"})
            else:
                ignored.append({"relative_path": child.name, "reason": "outside_id_session_input"})
            continue
        if not re.fullmatch(r"C\d{2,3}", child.name):
            errors.append(f"unexpected_root_directory:{child.name}")
            continue
        labels.append(child.name)
        sessions = []
        def traversal_error(error: OSError) -> None:
            errors.append(f"source_traversal_error:{error}")
        for directory, dirs, files in os.walk(child, followlinks=False, onerror=traversal_error):
            directory = Path(directory)
            for dirname in list(dirs):
                path = directory / dirname
                if path.is_symlink():
                    errors.append(f"symlink_not_allowed:{path.relative_to(root).as_posix()}")
                    dirs.remove(dirname)
                elif directory == child:
                    if re.fullmatch(r"session\d{2,}", dirname):
                        sessions.append(dirname)
                    else:
                        errors.append(f"unexpected_session_directory:{path.relative_to(root).as_posix()}")
                else:
                    errors.append(f"unexpected_nested_directory:{path.relative_to(root).as_posix()}")
            for filename in sorted(files):
                path = directory / filename
                relative = path.relative_to(root).as_posix()
                if path.is_symlink():
                    errors.append(f"symlink_not_allowed:{relative}")
                elif filename == ".DS_Store" or filename.startswith("._"):
                    ignored.append({"relative_path": relative, "reason": "os_metadata"})
                else:
                    paths.append(path)
                    if len(path.relative_to(root).parts) != 3:
                        errors.append(f"unexpected_image_depth:{relative}")
                    if path.suffix.lower() not in IMAGE_EXTENSIONS:
                        errors.append(f"unsupported_file:{relative}")
        if not sessions:
            errors.append(f"no_session_directory:{child.name}")
        if not any(p.is_relative_to(child) for p in paths):
            errors.append(f"empty_id:{child.name}")
        for session in sessions:
            if not any(p.is_relative_to(child / session) for p in paths):
                errors.append(f"empty_session:{child.name}/{session}")
    return sorted(paths), labels, errors, ignored


def _inspect(path: Path, root: Path, metadata: dict) -> dict:
    relative = path.relative_to(root)
    row = dict.fromkeys(FIELDS, "")
    row.update(relative_path=relative.as_posix(), source_label=relative.parts[0],
               session=relative.parts[1] if len(relative.parts) >= 3 else "",
               original_name=metadata.get("name", path.name), drive_file_id=metadata.get("id", ""),
               extension=path.suffix.lower(), label_scope="unknown", decision="review_required",
               reason="physical_identity_unverified;real_image_provenance_unverified", duplicate_candidate_count=0)
    try:
        row["bytes"] = path.stat().st_size
        row["sha256"] = sha256_file(path)
        if row["extension"] not in IMAGE_EXTENSIONS:
            row.update(decode_status="unsupported", decision="excluded", error="Unsupported image extension")
            _append_reason(row, "unsupported_format")
            return row
        if row["extension"] in {".heic", ".heif"} and not HEIF_AVAILABLE:
            row.update(decode_status="decoder_blocked", error="Install pillow-heif to decode HEIC/HEIF")
            _append_reason(row, "heif_decoder_unavailable")
            return row
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                row.update(format=image.format or "", mode=image.mode, frame_count=getattr(image, "n_frames", 1))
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
                    raise ValueError("No decodable frames")
                with first:
                    row.update(width=first.width, height=first.height)
                    digest = hashlib.sha256(f"RGB:{first.width}:{first.height}:".encode("ascii"))
                    digest.update(first.tobytes())
                    row["pixel_sha256"] = digest.hexdigest()
                    row["phash"] = perceptual_hash(first)
        row["decode_status"] = "ok"
        if row["frame_count"] > 1:
            _append_reason(row, "multiframe_requires_review")
        expected_formats = {".jpg": {"JPEG"}, ".jpeg": {"JPEG"}, ".png": {"PNG"}, ".webp": {"WEBP"},
                            ".heic": {"HEIF", "HEIC"}, ".heif": {"HEIF", "HEIC"}}
        if row["format"] not in expected_formats[row["extension"]]:
            _append_reason(row, "extension_format_mismatch")
    except (OSError, ValueError, SyntaxError, EOFError, UnidentifiedImageError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        row.update(decode_status="corrupt", decision="excluded", error=f"{type(error).__name__}: {error}")
        _append_reason(row, "unreadable_or_corrupt")
    label = row["source_label"]
    if label in {"C05", "C06"}:
        _append_reason(row, "known_size_variants_or_multiple_targets")
    if label == "C15":
        _append_reason(row, "known_mixed_legacy_ids_across_sessions")
    if label == "C21":
        _append_reason(row, "known_original_filename_collision")
    if label == "C27":
        _append_reason(row, "product_image_physical_identity_unverified")
    return row


def find_duplicates(rows: list[dict], max_distance: int = 6) -> list[dict]:
    candidates = []
    for i, left in enumerate(rows):
        for right in rows[i + 1:]:
            kinds = []
            if left["sha256"] and left["sha256"] == right["sha256"]:
                kinds.append("byte_exact")
            if left["pixel_sha256"] and left["pixel_sha256"] == right["pixel_sha256"]:
                kinds.append("pixel_exact")
            distance = hamming_distance(left["phash"], right["phash"]) if left["phash"] and right["phash"] else ""
            if distance != "" and distance <= max_distance:
                kinds.append("perceptual_candidate")
            if kinds:
                candidates.append({"left_path": left["relative_path"], "right_path": right["relative_path"],
                                   "left_id": left["source_label"], "right_id": right["source_label"],
                                   "match_types": ";".join(kinds), "phash_distance": distance,
                                   "cross_label": left["source_label"] != right["source_label"],
                                   "resolution": "review_required"})
                for row in (left, right):
                    row["duplicate_candidate_count"] += 1
                    _append_reason(row, "duplicate_or_similar_candidate")
    return candidates


def _apply_decisions(rows: list[dict], path: Path | None) -> str:
    if path is None:
        return ""
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            headers = reader.fieldnames or []
            if not {"relative_path", "sha256", "decision"}.issubset(headers):
                raise AuditError("Decisions CSV requires relative_path, sha256, decision headers")
            if set(headers) - set(DECISION_FIELDS) or len(headers) != len(set(headers)):
                raise AuditError("Unknown or duplicate decisions CSV headers")
            records = list(reader)
    except (OSError, csv.Error) as error:
        raise AuditError(f"Cannot read decisions CSV: {error}") from error
    index = {row["relative_path"]: row for row in rows}
    seen = set()
    for record in records:
        if None in record or any(not isinstance(value, str) for value in record.values()):
            raise AuditError("Malformed decisions CSV row: column count does not match headers")
        relative = record.get("relative_path", "")
        if relative not in index or relative in seen:
            raise AuditError(f"Unknown or duplicate decision path: {relative}")
        seen.add(relative)
        row = index[relative]
        if record.get("sha256") != row["sha256"]:
            raise AuditError(f"Stale decision SHA-256: {relative}")
        decision = record.get("decision", "")
        scope = record.get("label_scope", "unknown") or "unknown"
        if decision not in DECISIONS or scope not in LABEL_SCOPES:
            raise AuditError(f"Invalid decision/label_scope: {relative}")
        if decision in {"approved", "excluded"}:
            if not all(record.get(k, "").strip() for k in ("reviewer", "reviewed_at", "evidence")):
                raise AuditError(f"Decision needs reviewer/reviewed_at/evidence: {relative}")
            try:
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", record["reviewed_at"]):
                    raise ValueError("Not ISO date")
                date.fromisoformat(record["reviewed_at"])
            except ValueError as error:
                raise AuditError(f"reviewed_at must be YYYY-MM-DD: {relative}") from error
        if decision == "approved":
            if row["decode_status"] != "ok" or row["frame_count"] != 1:
                raise AuditError(f"Cannot approve undecoded or multiframe image: {relative}")
            if scope != "verified_physical" or not record.get("physical_instance_id", "").strip():
                raise AuditError(f"Approval requires verified physical instance, not a product/listing label: {relative}")
            if record.get("provenance") != "verified_real":
                raise AuditError(f"Approval requires verified_real provenance: {relative}")
        for field in DECISION_FIELDS:
            if field not in {"relative_path", "sha256", "reason"}:
                row[field] = record.get(field, "")
        row["label_scope"] = scope
        if decision == "approved":
            row["reason"] = ";".join(r for r in row["reason"].split(";") if r not in {
                "physical_identity_unverified", "real_image_provenance_unverified"})
        _append_reason(row, record.get("reason", "") or "manual_review_decision")
    return sha256_file(Path(path))


def _csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_audit(data_root: Path, output_dir: Path, *, expected_ids: int | None = 174,
              expected_images: int | None = 850, source_manifest: Path | None = None,
              decisions: Path | None = None, phash_distance: int = 6, contacts: bool = True) -> dict[str, Any]:
    raw_root, raw_output = Path(data_root).expanduser(), Path(output_dir).expanduser()
    if not raw_root.is_dir() or raw_root.is_symlink():
        raise AuditError(f"Data directory does not exist or is a symlink: {raw_root}. Set CARRIER_DATA_ROOT to the actual ID parent directory.")
    root, output = raw_root.resolve(), raw_output.resolve()
    if root == output or output.is_relative_to(root) or root.is_relative_to(output):
        raise AuditError("Output must be outside source root and must not contain source root")
    if raw_output.exists() or raw_output.is_symlink():
        raise AuditError(f"Output already exists; choose a new directory: {raw_output}")
    if not 0 <= phash_distance <= 64 or any(v is not None and v < 0 for v in (expected_ids, expected_images)):
        raise AuditError("Expected counts must be nonnegative; pHash distance must be 0..64")
    metadata, source_hash = _load_source_manifest(source_manifest)
    initial_tree = _tree_snapshot(root)
    paths, labels, errors, ignored = _scan(root)
    if expected_ids and len(labels) != expected_ids:
        errors.append(f"id_count_mismatch:expected={expected_ids},actual={len(labels)}")
    if expected_ids == 174 and set(labels) != EXPECTED_LABELS:
        errors.append("id_set_mismatch:" + json.dumps({"missing": sorted(EXPECTED_LABELS - set(labels)), "unexpected": sorted(set(labels) - EXPECTED_LABELS)}))
    if expected_images and len(paths) != expected_images:
        errors.append(f"image_count_mismatch:expected={expected_images},actual={len(paths)}")
    if not paths:
        errors.append("no_input_images")
    relative_paths = {p.relative_to(root).as_posix() for p in paths}
    if source_manifest is not None:
        if set(metadata) != relative_paths:
            errors.append("source_manifest_membership_mismatch:" + json.dumps({"missing": sorted(set(metadata) - relative_paths), "unexpected": sorted(relative_paths - set(metadata))}, ensure_ascii=False))
    rows = []
    for position, path in enumerate(paths, 1):
        relative = path.relative_to(root).as_posix()
        row = _inspect(path, root, metadata.get(relative, {}))
        if relative in metadata:
            item = metadata[relative]
            if item["bytes"] != row["bytes"]:
                errors.append(f"source_size_mismatch:{relative}")
            if item.get("source_label", row["source_label"]) != row["source_label"] or item.get("session", row["session"]) != row["session"]:
                errors.append(f"source_label_or_session_mismatch:{relative}")
        rows.append(row)
        if position % 50 == 0:
            print(f"Decoded and hashed {position}/{len(paths)} files", flush=True)
    names = defaultdict(list)
    for row in rows:
        names[(row["source_label"], row["session"], row["original_name"])].append(row)
    for group in names.values():
        if len(group) > 1:
            for row in group:
                _append_reason(row, "original_filename_collision")
    candidates = find_duplicates(rows, phash_distance)
    decisions_hash = _apply_decisions(rows, decisions)
    for row in rows:
        if row["decode_status"] != "ok":
            errors.append(f"decode_{row['decode_status']}:{row['relative_path']}")
    approved = [r for r in rows if r["decision"] == "approved"]
    exact_labels = defaultdict(set)
    for row in approved:
        exact_labels[row["pixel_sha256"]].add(row["physical_instance_id"])
    if any(len(v) > 1 for v in exact_labels.values()):
        errors.append("same_pixel_content_assigned_to_different_physical_instances")
    output.mkdir(parents=True, exist_ok=False)
    contact_render_errors = []
    if contacts:
        from audit_contacts import generate_contact_sheets
        mapping = generate_contact_sheets(rows, root, output)
        for row in rows:
            row["contact_sheet"] = mapping.get(row["source_label"], "")
        try:
            with (output / "contact_index.csv").open(encoding="utf-8-sig", newline="") as handle:
                cells = list(csv.DictReader(handle))
            if len(cells) != len(rows) or {r["relative_path"] for r in cells} != relative_paths:
                errors.append("contact_index_membership_mismatch")
            ok_paths = {r["relative_path"] for r in rows if r["decode_status"] == "ok"}
            contact_render_errors = [r["relative_path"] for r in cells if r["relative_path"] in ok_paths and r.get("render_error")]
            errors.extend(f"contact_render_failed:{p}" for p in contact_render_errors)
            if not (output / "index.html").is_file() or any(not r["contact_sheet"] or not (output / r["contact_sheet"]).is_file() for r in rows):
                errors.append("contact_artifacts_missing")
        except (OSError, csv.Error, KeyError) as error:
            errors.append(f"contact_artifacts_unreadable:{error}")
    unchanged = True
    for row in rows:
        try:
            if sha256_file(root / row["relative_path"]) != row["sha256"]:
                unchanged = False
                errors.append(f"source_content_changed:{row['relative_path']}")
        except OSError:
            unchanged = False
            errors.append(f"source_unreadable_after_audit:{row['relative_path']}")
    if _tree_snapshot(root) != initial_tree:
        unchanged = False
        errors.append("source_tree_changed_during_audit")
    counts = Counter(row["decision"] for row in rows)
    decoded = Counter(row["decode_status"] for row in rows)
    extensions = Counter(row["extension"] for row in rows)
    id_rows = []
    for label in sorted(labels):
        group = [row for row in rows if row["source_label"] == label]
        c = Counter(row["decision"] for row in group)
        reasons = sorted({reason for row in group for reason in row["reason"].split(";") if reason})
        usable = [r for r in group if r["decode_status"] == "ok"]
        if not usable:
            reasons.append("zero_usable_images")
        elif len(usable) == 1:
            reasons.append("single_usable_image")
        if len({r["pixel_sha256"] for r in usable}) < 2:
            reasons.append("fewer_than_two_unique_images")
        id_rows.append({"source_label": label, "session_count": len({r["session"] for r in group}),
                        "image_count": len(group), "decoded_ok": sum(r["decode_status"] == "ok" for r in group),
                        "byte_unique": len({r["sha256"] for r in group if r["sha256"]}),
                        "pixel_unique": len({r["pixel_sha256"] for r in group if r["pixel_sha256"]}),
                        "approved": c["approved"], "excluded": c["excluded"], "review_required": c["review_required"],
                        "label_scope": ";".join(sorted({r["label_scope"] for r in group})),
                        "flags": ";".join(reasons), "contact_sheet": group[0]["contact_sheet"] if group else ""})
    physical = defaultdict(set)
    for row in approved:
        physical[row["physical_instance_id"]].add(row["pixel_sha256"])
    insufficient = sorted(k for k, hashes in physical.items() if len(hashes) < 2)
    duplicates_pending = [row["relative_path"] for row in rows if row["duplicate_candidate_count"] and row["decision"] != "excluded" and row["duplicates_reviewed"] != "yes"]
    review_ids = sorted({r["source_label"] for r in rows if r["decision"] == "review_required"} | {label for label in labels if not any(r["source_label"] == label for r in rows)})
    ready = contacts and not errors and len(physical) >= 2 and not counts["review_required"] and not insufficient and not duplicates_pending
    summary = {"schema_version": SCHEMA_VERSION, "created_at": datetime.now(timezone.utc).isoformat(),
               "data_root": str(root), "output_dir": str(output), "expected_ids": expected_ids,
               "expected_images": expected_images, "id_count": len(labels), "image_count": len(rows),
               "decoded_ok": decoded["ok"], "decode_status_counts": dict(decoded), "extensions": dict(extensions),
               "decision_counts": {key: counts[key] for key in sorted(DECISIONS)}, "review_required_ids": review_ids,
               "excluded_images": [r["relative_path"] for r in rows if r["decision"] == "excluded"],
               "duplicate_candidate_pairs": len(candidates),
               "byte_exact_pairs": sum("byte_exact" in r["match_types"] for r in candidates),
               "pixel_exact_pairs": sum("pixel_exact" in r["match_types"] for r in candidates),
               "cross_label_candidate_pairs": sum(r["cross_label"] for r in candidates),
               "phash_distance": phash_distance, "phash_algorithm": "ImageHash.phash(hash_size=8,highfreq_factor=4)-dct2-v1",
               "source_manifest_sha256": source_hash, "decisions_sha256": decisions_hash,
               "integrity_passed": not errors, "source_unchanged": unchanged,
               "errors": errors, "next_stage_ready": ready,
               "approved_physical_instances_below_two_unique_images": insufficient,
               "duplicate_candidate_images_pending_review": duplicates_pending,
               "heif_available": HEIF_AVAILABLE, "contact_sheets_generated": contacts,
               "contact_render_errors": contact_render_errors,
               "approved_physical_instance_count": len(physical),
               "training_executed": False, "final_test_executed": False,
               "exit_code": 0 if not errors else 2,
               "environment": {"python": platform.python_version(), "platform": platform.platform()}}
    for name in ("Pillow", "numpy", "pillow-heif", "ImageHash"):
        try:
            summary["environment"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            summary["environment"][name] = "not_installed"
    _csv(output / "inventory.csv", rows, FIELDS)
    for decision, name in (("approved", "approved_manifest.csv"), ("excluded", "excluded.csv"), ("review_required", "review_required.csv")):
        _csv(output / name, [r for r in rows if r["decision"] == decision], FIELDS)
    _csv(output / "review_decisions_template.csv", rows, DECISION_FIELDS)
    _csv(output / "identity_map.csv", rows, ["relative_path", "sha256", "source_label", "session", "label_scope", "listing_id", "product_model_id", "physical_instance_id", "decision", "reviewer", "reviewed_at", "evidence", "provenance"])
    _csv(output / "id_summary.csv", id_rows, ["source_label", "session_count", "image_count", "decoded_ok", "byte_unique", "pixel_unique", "approved", "excluded", "review_required", "label_scope", "flags", "contact_sheet"])
    _csv(output / "duplicate_candidates.csv", candidates, ["left_path", "right_path", "left_id", "right_id", "match_types", "phash_distance", "cross_label", "resolution"])
    _csv(output / "ignored_files.csv", ignored, ["relative_path", "reason"])
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_report(output, summary, id_rows)
    return summary


def _write_report(output: Path, summary: dict, ids: list[dict]) -> None:
    c = summary["decision_counts"]
    lines = ["# Phase 1 데이터셋 Audit", "", f"- 원본 경로: `{summary['data_root']}`",
             f"- 실제 ID: {summary['id_count']}; 파일: {summary['image_count']}; 정상 디코딩: {summary['decoded_ok']}",
             f"- approved: {c['approved']}; excluded: {c['excluded']}; review_required: {c['review_required']}",
             f"- 무결성 검사 통과: {summary['integrity_passed']}; 원본 불변: {summary['source_unchanged']}",
             f"- 다음 분할 단계 진입 가능: **{summary['next_stage_ready']}**", "",
             "정상 디코딩은 라벨/실물 승인과 다릅니다. 검수되지 않은 ID는 자동 승인하지 않습니다.",
             "source_label은 원본 폴더 라벨입니다. listing_id(판매 게시물), product_model_id(제품 모델), physical_instance_id(검증 실물)는 별도 필드입니다.",
             "같은 제품·높은 이미지 유사도만으로 같은 실물이라고 판정하지 않습니다.", "",
             "## 결과 파일", "", ("- [ID별 Contact Sheet](index.html) / [셀별 원본 경로](contact_index.csv)" if summary["contact_sheets_generated"] else "- Contact Sheet 생성은 명시적으로 생략했습니다. 다음 단계 준비 완료로 처리하지 않습니다."),
             "- [전체 파일](inventory.csv), [ID별 집계](id_summary.csv), [중복 후보](duplicate_candidates.csv)",
             "- [검수 필요](review_required.csv), [제외](excluded.csv), [승인](approved_manifest.csv)",
             "- [검수 입력 양식](review_decisions_template.csv), [라벨 매핑](identity_map.csv)", "",
             "## 중복 후보", "", f"- 후보 쌍: {summary['duplicate_candidate_pairs']}; byte exact: {summary['byte_exact_pairs']}; pixel exact: {summary['pixel_exact_pairs']}; 서로 다른 폴더: {summary['cross_label_candidate_pairs']}",
             f"- pHash 거리 ≤ {summary['phash_distance']}는 검수 후보이며 자동 제외/라벨 병합 기준이 아닙니다.",
             "- 픽셀/지각 해시는 EXIF 방향 해석 후 RGB(투명 영역 흰 배경) 첫 프레임을 사용합니다. 모든 프레임의 디코딩은 별도로 검사합니다.", "",
             "## 검토 필요 ID", "", ", ".join(summary["review_required_ids"]) or "없음", "",
             "## 제외 이미지", ""]
    lines += [f"- `{p}`" for p in summary["excluded_images"]] or ["없음"]
    lines += ["", "## 미해결/실패", ""]
    lines += [f"- {e}" for e in summary["errors"]] or ["무결성 검사 오류 없음."]
    if summary["review_required_ids"]:
        lines.append("- 실물 동일성·실사 출처·제품/게시물 그룹의 사람 검수가 남아 있습니다.")
    if summary["duplicate_candidate_images_pending_review"]:
        lines.append(f"- 중복 후보 이미지 {len(summary['duplicate_candidate_images_pending_review'])}개의 판정이 남아 있습니다. 확인 후 duplicates_reviewed=yes와 검수 근거를 기록하세요.")
    lines += ["- 검증 실물당 고유 승인 사진 2장 미만: " + (", ".join(summary["approved_physical_instances_below_two_unique_images"]) or "없음/승인 실물 없음"),
              "", "Head 학습, DINOv2 모델 평가, 최종 Test는 실행하지 않았습니다.",
              "이 보고서는 자동 검사와 명시적으로 입력된 검수 결정을 구분하며, 사진의 실물 동일성이나 AI 여부를 자동 판별하지 않습니다.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
