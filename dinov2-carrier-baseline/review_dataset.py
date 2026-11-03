#!/usr/bin/env python3
"""Compile explicit Phase 2 reviews without changing source or Phase 1 artifacts.

This command prepares pending CSVs or compiles human-supplied evidence. It does
not infer physical identity, train a model, or execute a retrieval evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, ImageDraw, ImageOps
from audit_core import AuditError, _rgb, _scan, _tree_snapshot, sha256_file
from split_dataset import EXPECTED_AUXILIARY_HOLDOUTS

SCHEMA_VERSION = "carrier-review-v2"
STATES = {"verified_physical", "provisional_listing", "review_required", "excluded"}
HUMAN = ["reviewer", "reviewed_at", "evidence"]
REVIEW_FIELDS = ["review_state", "proxy_label_id", "physical_instance_id", "listing_id",
                 "product_model_id", "source_group_id", "source_type", "source_ref",
                 "evidence_tier", "provenance", "ai_status", "capture_session_id",
                 "independent_session_verified", *HUMAN, "reason"]
SCHEMAS = {
    "id_reviews.csv": ["source_label", "membership_sha256", *REVIEW_FIELDS],
    "image_reviews.csv": ["relative_path", "sha256", *REVIEW_FIELDS],
    "pair_reviews.csv": ["left_path", "right_path", "left_sha256", "right_sha256",
                         "identity_relation", "product_relation", "source_relation", "image_relation", *HUMAN],
    "frame_reviews.csv": ["relative_path", "sha256", "frame_index", "view_pixel_sha256", "frame_decision", *HUMAN],
    "holdouts.csv": ["aux_id", "source_labels", "video_ids", "product_model_ids", "source_group_ids",
                     "source_state", "reservation_status", "capture_status", *HUMAN],
    "evaluation_reviews.csv": ["target_id", "selection", *HUMAN],
}


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def membership_hash(rows: list[dict]) -> str:
    return hash_json(sorted((r["relative_path"], r["sha256"]) for r in rows))


def _read_csv(path: Path, fields: list[str] | None = None) -> list[dict]:
    if path.is_symlink():
        raise AuditError(f"CSV symlink is not allowed: {path}")
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            headers = reader.fieldnames or []
            if not headers or len(headers) != len(set(headers)):
                raise AuditError(f"Missing or duplicate CSV headers: {path}")
            if fields is not None and set(headers) != set(fields):
                raise AuditError(f"CSV headers differ from required schema: {path.name}")
            rows = list(reader)
        for row in rows:
            if None in row or any(not isinstance(v, str) for v in row.values()):
                raise AuditError(f"CSV column count mismatch: {path.name}")
        return [{k: v.strip() for k, v in row.items()} for row in rows]
    except (OSError, csv.Error) as exc:
        raise AuditError(f"Cannot read CSV {path}: {exc}") from exc


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _safe_relative(value: str) -> str:
    p = PurePosixPath(value)
    if not value or p.is_absolute() or ".." in p.parts or "\\" in value or p.as_posix() != value:
        raise AuditError(f"Unsafe or noncanonical relative path: {value}")
    return value


def _directory(path: Path, description: str) -> Path:
    p = Path(path).expanduser()
    if not p.is_dir() or p.is_symlink():
        raise AuditError(f"{description} does not exist or is a symlink: {p}")
    return p.resolve()


def _output_path(path: Path, *protected: Path) -> Path:
    raw = Path(path).expanduser()
    out = raw.resolve()
    if raw.exists() or raw.is_symlink():
        raise AuditError(f"Output already exists: {raw}")
    for p in protected:
        if out == p or out.is_relative_to(p) or p.is_relative_to(out):
            raise AuditError("Output must not overlap source, Phase 1, or review input directories")
    return out


def _file_hashes(root: Path) -> dict[str, str]:
    result = {}
    def fail(exc: OSError) -> None:
        raise AuditError(f"Cannot traverse protected input: {exc}") from exc
    for directory, dirs, files in os.walk(root, followlinks=False, onerror=fail):
        for name in [*dirs, *files]:
            if (Path(directory) / name).is_symlink():
                raise AuditError(f"Symlink in protected input: {Path(directory) / name}")
        for name in files:
            p = Path(directory) / name
            result[p.relative_to(root).as_posix()] = sha256_file(p)
    return dict(sorted(result.items()))


def _load_inputs(audit_dir: Path, data_root: Path) -> dict:
    audit, data = _directory(audit_dir, "Phase 1 audit"), _directory(data_root, "Source data")
    if audit == data or audit.is_relative_to(data) or data.is_relative_to(audit):
        raise AuditError("Phase 1 audit and source directories must not overlap")
    try:
        summary = json.loads((audit / "summary.json").read_text())
    except (OSError, ValueError) as exc:
        raise AuditError(f"Cannot read Phase 1 summary: {exc}") from exc
    if not summary.get("integrity_passed") or not summary.get("source_unchanged"):
        raise AuditError("Phase 1 integrity/source preservation did not pass")
    rows = _read_csv(audit / "inventory.csv")
    if not rows or len(rows) != summary.get("image_count"):
        raise AuditError("Phase 1 inventory count does not match summary")
    needed = {"relative_path", "sha256", "source_label", "session", "pixel_sha256", "decode_status", "decision", "frame_count"}
    if not needed.issubset(rows[0]):
        raise AuditError("Phase 1 inventory schema is incomplete")
    paths, labels, errors, _ = _scan(data)
    if errors:
        raise AuditError("Source structure failed: " + ";".join(errors))
    if len(set(labels)) != summary.get("id_count"):
        raise AuditError("Source ID count differs from Phase 1")
    index = {}
    for row in rows:
        rel = _safe_relative(row["relative_path"])
        parts = PurePosixPath(rel).parts
        if len(parts) != 3 or row["source_label"] != parts[0] or row["session"] != parts[1]:
            raise AuditError(f"Phase 1 source_label/session disagree with relative path: {rel}")
        try:
            if int(row["frame_count"]) < 1:
                raise ValueError("nonpositive frame count")
        except ValueError as exc:
            raise AuditError(f"Invalid Phase 1 frame count: {rel}") from exc
        if rel in index:
            raise AuditError(f"Duplicate Phase 1 inventory path: {rel}")
        if row["decode_status"] != "ok":
            raise AuditError(f"Phase 1 contains an undecoded input: {rel}")
        index[rel] = row
    if {p.relative_to(data).as_posix() for p in paths} != set(index):
        raise AuditError("Source membership differs from Phase 1 inventory")
    tree = _tree_snapshot(data)
    for rel, row in index.items():
        if sha256_file(data / rel) != row["sha256"]:
            raise AuditError(f"Source SHA-256 differs from Phase 1: {rel}")
    if not (audit / "index.html").is_file():
        raise AuditError("Phase 1 contact HTML is missing")
    cells = _read_csv(audit / "contact_index.csv")
    if len(cells) != len(rows) or {c["relative_path"] for c in cells} != set(index):
        raise AuditError("Phase 1 contact cell membership mismatch")
    for row in rows:
        sheet = _safe_relative(row.get("contact_sheet", ""))
        if not (audit / sheet).is_file():
            raise AuditError(f"Phase 1 Contact Sheet is missing: {sheet}")
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_label"]].append(row)
    return {"audit": audit, "data": data, "rows": rows, "index": index, "groups": groups,
            "summary": summary, "source_tree": tree, "audit_hashes": _file_hashes(audit),
            "memberships": {k: membership_hash(v) for k, v in groups.items()}}


def _verify_unchanged(inputs: dict) -> None:
    if inputs["audit_hashes"] != _file_hashes(inputs["audit"]):
        raise AuditError("Phase 1 artifacts changed during operation")
    if inputs["source_tree"] != _tree_snapshot(inputs["data"]):
        raise AuditError("Source tree changed during operation")
    for row in inputs["rows"]:
        if sha256_file(inputs["data"] / row["relative_path"]) != row["sha256"]:
            raise AuditError(f"Source changed during operation: {row['relative_path']}")


def _human(record: dict, context: str) -> None:
    if not all(record.get(k, "").strip() for k in HUMAN):
        raise AuditError(f"Human reviewer/date/evidence required: {context}")
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", record["reviewed_at"]):
            raise ValueError("Not ISO date")
        date.fromisoformat(record["reviewed_at"])
    except ValueError as exc:
        raise AuditError(f"reviewed_at must be YYYY-MM-DD: {context}") from exc


def _view_hash(image: Image.Image) -> str:
    digest = hashlib.sha256(f"RGB:{image.width}:{image.height}:".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def _mpo_sheets(inputs: dict, output: Path) -> list[dict]:
    """Supplemental frame evidence only; never marks a frame as approved."""
    records = []
    multi = [r for r in inputs["rows"] if int(r["frame_count"]) > 1]
    if not multi:
        return records
    dest = output / "frame_previews"
    dest.mkdir()
    for number, row in enumerate(multi, 1):
        with Image.open(inputs["data"] / row["relative_path"]) as image:
            frame_count = image.n_frames
            canvas = Image.new("RGB", (320 * min(frame_count, 4), 340 * ((frame_count + 3) // 4)), "white")
            draw = ImageDraw.Draw(canvas)
            for frame in range(frame_count):
                image.seek(frame)
                image.load()
                rgb = _rgb(image)
                w, h = rgb.size
                rgb.thumbnail((300, 280), Image.Resampling.LANCZOS)
                x, y = frame % 4 * 320, frame // 4 * 340
                canvas.paste(rgb, (x + (320 - rgb.width) // 2, y + 35))
                draw.text((x + 8, y + 6), f"frame {frame} / {image.mode} / {w}x{h}", fill="black")
                rgb.close()
            relative = f"frame_previews/{number:03d}.png"
            canvas.save(output / relative)
            canvas.close()
        records.append({"relative_path": row["relative_path"], "sha256": row["sha256"], "preview": relative})
    _write_csv(output / "frame_preview_index.csv", records, ["relative_path", "sha256", "preview"])
    return records


def prepare_reviews(audit_dir: Path, data_root: Path, output_dir: Path) -> dict:
    inputs = _load_inputs(audit_dir, data_root)
    output = _output_path(output_dir, inputs["audit"], inputs["data"])
    output.mkdir(parents=True)
    pending = dict.fromkeys(REVIEW_FIELDS, "")
    pending["review_state"] = "review_required"
    ids = [{"source_label": label, "membership_sha256": sha, **pending} for label, sha in sorted(inputs["memberships"].items())]
    images = [{"relative_path": r["relative_path"], "sha256": r["sha256"], **dict.fromkeys(REVIEW_FIELDS, "")} for r in inputs["rows"]]
    pairs = []
    for p in _read_csv(inputs["audit"] / "duplicate_candidates.csv"):
        left, right = inputs["index"][p["left_path"]], inputs["index"][p["right_path"]]
        pairs.append({"left_path": left["relative_path"], "right_path": right["relative_path"],
                      "left_sha256": left["sha256"], "right_sha256": right["sha256"],
                      "identity_relation": "unreviewed", "product_relation": "unknown",
                      "source_relation": "unknown", "image_relation": "unreviewed", **dict.fromkeys(HUMAN, "")})
    frames = [{"relative_path": r["relative_path"], "sha256": r["sha256"], "frame_index": "0",
               "view_pixel_sha256": r["pixel_sha256"], "frame_decision": "pending", **dict.fromkeys(HUMAN, "")}
              for r in inputs["rows"] if int(r["frame_count"]) > 1]
    holdouts = [{**dict.fromkeys(SCHEMAS["holdouts.csv"], ""), "aux_id": f"aux{i:02d}",
                 "source_state": "existing", "capture_status": "pending"}
                for i in range(1, EXPECTED_AUXILIARY_HOLDOUTS + 1)]
    tables = {"id_reviews.csv": ids, "image_reviews.csv": images, "pair_reviews.csv": pairs,
              "frame_reviews.csv": frames, "holdouts.csv": holdouts, "evaluation_reviews.csv": []}
    for name, fields in SCHEMAS.items():
        _write_csv(output / name, tables[name], fields)
    context = {"schema_version": SCHEMA_VERSION, "phase1_artifacts": inputs["audit_hashes"],
               "source_membership_sha256": membership_hash(inputs["rows"]), "id_memberships": inputs["memberships"]}
    (output / "review_context.json").write_text(json.dumps(context, ensure_ascii=False, indent=2) + "\n")
    previews = _mpo_sheets(inputs, output)
    _review_html(inputs, output, inputs["rows"], previews)
    _verify_unchanged(inputs)
    summary = {"schema_version": SCHEMA_VERSION, "id_count": len(ids), "image_count": len(images),
               "pair_review_count": len(pairs), "frame_review_count": len(frames), "human_decisions_created": 0,
               "expected_auxiliary_holdouts": EXPECTED_AUXILIARY_HOLDOUTS,
               "proxy_ready": False, "physical_reid_ready": False, "physical_aux_ready": False,
               "source_unchanged": True, "phase1_unchanged": True,
               "next_action": "Fill ID/image/pair/frame/reservation/evaluation CSVs with actual reviewer evidence; no decisions inferred."}
    (output / "prepare_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def _load_reviews(inputs: dict, directory: Path) -> tuple[dict, dict]:
    reviews = _directory(directory, "Review input")
    try:
        context = json.loads((reviews / "review_context.json").read_text())
    except (OSError, ValueError) as exc:
        raise AuditError("Missing or unreadable review_context.json; prepare reviews first") from exc
    if context.get("schema_version") != SCHEMA_VERSION:
        raise AuditError("Unsupported review schema version")
    if context.get("phase1_artifacts") != inputs["audit_hashes"]:
        raise AuditError("Phase 1 artifacts differ from prepared review context")
    if context.get("source_membership_sha256") != membership_hash(inputs["rows"]) or context.get("id_memberships") != inputs["memberships"]:
        raise AuditError("Source/ID membership differs from prepared review context")
    tables = {}
    for name, fields in SCHEMAS.items():
        if name != "holdouts.csv":
            tables[name] = _read_csv(reviews / name, fields)
            continue
        # Older immutable Phase 2 inputs omit source_state. Reading them remains
        # supported, but three legacy entries do not satisfy the new five-ID gate.
        legacy_fields = [f for f in fields if f != "source_state"]
        with (reviews / name).open(encoding="utf-8-sig", newline="") as stream:
            headers = next(csv.reader(stream), [])
        if set(headers) == set(legacy_fields):
            tables[name] = [{**r, "source_state": "existing"} for r in _read_csv(reviews / name, legacy_fields)]
        else:
            tables[name] = _read_csv(reviews / name, fields)
    hashes = {name: sha256_file(reviews / name) for name in [*SCHEMAS, "review_context.json"]}
    return tables, hashes


def _validate_review(record: dict, where: str) -> None:
    state = record.get("review_state", "")
    if state not in STATES:
        raise AuditError(f"Unknown review_state: {where}")
    independent = record.get("independent_session_verified", "")
    if independent not in {"", "no", "yes"}:
        raise AuditError(f"independent_session_verified must be blank/no/yes: {where}")
    if independent == "yes" and (state != "verified_physical" or not record.get("capture_session_id")):
        raise AuditError(f"Independent session needs verified_physical and explicit capture_session_id: {where}")
    if state == "review_required":
        return
    _human(record, where)
    if state == "excluded":
        return
    # A reviewed folder can be a low-confidence Proxy without evidence of its
    # acquisition channel. Keep that fact explicit rather than inventing a
    # marketplace/catalog origin from appearance or a real-photo attestation.
    unknown_folder_source = (record.get("source_type") == "unknown"
                             and state == "provisional_listing"
                             and record.get("evidence_tier") == "folder_reviewed"
                             and record.get("provenance") == "reviewed_photo")
    if record.get("source_type") not in {"marketplace", "catalog", "own_capture", "video_crop"} and not unknown_folder_source:
        raise AuditError(f"Accepted review needs a known source_type, or explicit unknown for a folder_reviewed Proxy: {where}")
    if record.get("ai_status") != "reviewed_no_ai":
        raise AuditError(f"Accepted review needs explicit human reviewed_no_ai ai_status: {where}")
    tier = record.get("evidence_tier")
    if tier not in {"folder_reviewed", "source_verified"}:
        raise AuditError(f"evidence_tier must be folder_reviewed or source_verified: {where}")
    if tier == "source_verified" and not record.get("source_ref"):
        raise AuditError(f"source_ref required for source_verified: {where}")
    provenance = record.get("provenance")
    if tier == "folder_reviewed" and provenance == "verified_real":
        raise AuditError(f"folder_reviewed cannot assert verified_real provenance: {where}")
    if state == "provisional_listing":
        if not record.get("proxy_label_id") or provenance not in {"reviewed_photo", "verified_real"}:
            raise AuditError(f"Proxy review needs proxy_label_id and reviewed_photo/verified_real provenance: {where}")
        if record.get("physical_instance_id"):
            raise AuditError(f"Proxy review must not claim a verified physical_instance_id: {where}")
    elif state == "verified_physical":
        if tier != "source_verified" or provenance != "verified_real" or not record.get("physical_instance_id"):
            raise AuditError(f"Physical review requires source_verified, verified_real and physical_instance_id: {where}")


def _compile_rows(inputs: dict, tables: dict) -> list[dict]:
    ids, images = {}, {}
    for record in tables["id_reviews.csv"]:
        label = record["source_label"]
        if label in ids or label not in inputs["groups"]:
            raise AuditError(f"Unknown or duplicate ID review: {label}")
        if record["membership_sha256"] != inputs["memberships"][label]:
            raise AuditError(f"ID membership SHA mismatch: {label}")
        _validate_review(record, label)
        ids[label] = record
    if set(ids) != set(inputs["groups"]):
        raise AuditError("ID review rows must account for every Phase 1 source ID")
    for record in tables["image_reviews.csv"]:
        path = record["relative_path"]
        if path in images or path not in inputs["index"] or record["sha256"] != inputs["index"][path]["sha256"]:
            raise AuditError(f"Unknown/duplicate/stale image review: {path}")
        if record["review_state"]:
            _validate_review(record, path)
        elif any(record[k] for k in REVIEW_FIELDS):
            raise AuditError(f"Image override needs an explicit review_state: {path}")
        images[path] = record
    frames = {}
    for record in tables["frame_reviews.csv"]:
        path = record["relative_path"]
        original = inputs["index"].get(path)
        if not original or path in frames or record["sha256"] != original["sha256"]:
            raise AuditError(f"Unknown/duplicate/stale frame review: {path}")
        if int(original["frame_count"]) <= 1:
            raise AuditError(f"Frame review is only for multiframe inputs: {path}")
        if record["frame_decision"] not in {"pending", "approved", "hold"}:
            raise AuditError(f"Invalid frame_decision: {path}")
        if record["frame_decision"] == "approved":
            _human(record, path)
            if original.get("format") != "MPO" or record["frame_index"] != "0":
                raise AuditError(f"Only explicitly reviewed MPO primary frame 0 is supported: {path}")
            with Image.open(inputs["data"] / path) as image:
                if image.n_frames != 2 or image.mode != "RGB":
                    raise AuditError(f"Unexpected MPO primary structure: {path}")
                primary_size = image.size
                rgb = _rgb(image)
                actual_hash = _view_hash(rgb)
                rgb.close()
                image.seek(1)
                image.load()
                if image.mode != "L" or image.size != (primary_size[0] // 2, primary_size[1] // 2):
                    raise AuditError(f"Unexpected MPO auxiliary structure: {path}")
            if actual_hash != record["view_pixel_sha256"] or actual_hash != original["pixel_sha256"]:
                raise AuditError(f"Representative frame pixel SHA mismatch: {path}")
        frames[path] = record
    rows = []
    for original in inputs["rows"]:
        row = {**original}
        row["audit_reason"] = original.get("reason", "")
        path = row["relative_path"]
        selected = images.get(path, {})
        selected = selected if selected.get("review_state") else ids[row["source_label"]]
        row.update({k: selected.get(k, "") for k in REVIEW_FIELDS})
        if row["review_state"] == "review_required":
            row["reason"] = ";".join(filter(None, ["human_review_pending", row["audit_reason"], row["reason"]]))
        elif row["review_state"] == "provisional_listing":
            row["reason"] = ";".join(filter(None, [row["reason"], "proxy_physical_identity_unverified",
                "low_confidence_folder_reviewed" if row["evidence_tier"] == "folder_reviewed" else ""]))
        row["frame_index"] = "0"
        row["view_pixel_sha256"] = original["pixel_sha256"]
        row["view_policy"] = "single-frame-rgb-v1"
        if original["decision"] == "excluded":
            override = images.get(path, {})
            if override.get("review_state") not in {None, "", "excluded", "review_required"}:
                raise AuditError(f"Existing exclusion cannot be reopened by image override: {path}")
            row.update(review_state="excluded", reason=original.get("reason", ""),
                       reviewer=original.get("reviewer", ""), reviewed_at=original.get("reviewed_at", ""), evidence=original.get("evidence", ""))
        elif row["review_state"] in {"provisional_listing", "verified_physical"} and int(original["frame_count"]) > 1:
            frame = frames.get(path, {})
            if frame.get("frame_decision") != "approved":
                row.update(review_state="review_required", reason=row["reason"] + ";representative_frame_review_pending")
            else:
                row["view_policy"] = "reviewed-mpo-primary-rgb-v1"
        row["label_scope"] = row["review_state"] if row["review_state"] in {"provisional_listing", "verified_physical"} else "unknown"
        row["decision"] = "approved" if row["review_state"] == "verified_physical" else "excluded" if row["review_state"] == "excluded" else "review_required"
        row["target_id"] = "proxy:" + row["proxy_label_id"] if row["review_state"] == "provisional_listing" else "physical:" + row["physical_instance_id"] if row["review_state"] == "verified_physical" else ""
        rows.append(row)
    return rows


def _compile_relations(inputs: dict, tables: dict) -> list[dict]:
    result, seen = [], set()
    phase1_candidates = _read_csv(inputs["audit"] / "duplicate_candidates.csv")
    candidate_keys = {tuple(sorted((r["left_path"], r["right_path"]))) for r in phase1_candidates}
    allowed = {"identity_relation": {"unreviewed", "confirmed_same", "confirmed_distinct", "possible_same"},
               "product_relation": {"same", "different", "unknown"}, "source_relation": {"same", "different", "unknown"},
               "image_relation": {"repeated", "different_view", "not_duplicate", "unreviewed"}}
    for record in tables["pair_reviews.csv"]:
        left, right = record["left_path"], record["right_path"]
        key = tuple(sorted((left, right)))
        if left == right or key in seen:
            raise AuditError(f"Duplicate/self pair review: {key}")
        seen.add(key)
        for prefix in ("left", "right"):
            row = inputs["index"].get(record[prefix + "_path"])
            if not row or row["sha256"] != record[prefix + "_sha256"]:
                raise AuditError(f"Unknown/stale pair review: {key}")
        for name, values in allowed.items():
            if record[name] not in values:
                raise AuditError(f"Invalid {name}: {key}")
        reviewed = record["identity_relation"] != "unreviewed" or record["image_relation"] != "unreviewed" or record["product_relation"] != "unknown" or record["source_relation"] != "unknown"
        if reviewed:
            _human(record, str(key))
        elif any(record[k] for k in HUMAN):
            raise AuditError(f"Human metadata without a pair relation decision: {key}")
        result.append({**record, "reviewed": reviewed,
                       "candidate_review_pending": key in candidate_keys and record["image_relation"] == "unreviewed"})
    # An omitted Phase 1 candidate is pending, never implicitly resolved.
    for candidate in phase1_candidates:
        key = tuple(sorted((candidate["left_path"], candidate["right_path"])))
        if key not in seen:
            left, right = key
            result.append({"left_path": left, "right_path": right, "left_sha256": inputs["index"][left]["sha256"],
                           "right_sha256": inputs["index"][right]["sha256"], "identity_relation": "unreviewed",
                           "product_relation": "unknown", "source_relation": "unknown", "image_relation": "unreviewed", "reviewed": False,
                           "candidate_review_pending": True})
    return result


def _other_reviews(inputs: dict, tables: dict) -> tuple[list[dict], list[dict]]:
    holdouts, evaluations, aux_ids, targets = [], [], set(), set()
    for row in tables["holdouts.csv"]:
        if not row["aux_id"] or row["aux_id"] in aux_ids:
            raise AuditError("Missing/duplicate auxiliary placeholder ID")
        aux_ids.add(row["aux_id"])
        if row.get("source_state", "existing") not in {"existing", "awaiting_photos"}:
            raise AuditError("Invalid auxiliary source_state")
        if row["reservation_status"] not in {"", "reserved"} or row["capture_status"] not in {"", "pending", "complete"}:
            raise AuditError("Invalid reservation/capture status")
        if row["reservation_status"] == "reserved":
            _human(row, row["aux_id"])
            labels = [s.strip() for s in row["source_labels"].split(";") if s.strip()]
            if row.get("source_state", "existing") == "awaiting_photos":
                if labels or row["capture_status"] == "complete":
                    raise AuditError("Awaiting-photo IDs need empty source_labels and pending capture")
            elif not labels or any(s not in inputs["groups"] for s in labels):
                raise AuditError(f"Reservation needs existing source_labels: {row['aux_id']}")
        holdouts.append(row)
    for row in tables["evaluation_reviews.csv"]:
        if not row["target_id"] or row["target_id"] in targets:
            raise AuditError("Missing/duplicate evaluation target ID")
        targets.add(row["target_id"])
        if row["selection"] not in {"", "retain", "hold"}:
            raise AuditError("Invalid evaluation selection")
        if row["selection"]:
            _human(row, row["target_id"])
        evaluations.append(row)
    return holdouts, evaluations


def _review_html(inputs: dict, output: Path, rows: list[dict], previews: list[dict] | None = None) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_label"]].append(row)
    sections = []
    for label, group in sorted(groups.items()):
        sheet = inputs["audit"] / group[0]["contact_sheet"]
        href = os.path.relpath(sheet, output)
        cells = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in (
            r["relative_path"], r.get("review_state", "Phase 1: " + r.get("decision", "")), r.get("target_id", ""),
            r.get("evidence_tier", ""), r.get("reason", ""))) + "</tr>" for r in group)
        sections.append(f"<section><h2>{html.escape(label)}</h2><img loading='lazy' src='{html.escape(href, quote=True)}' alt='{html.escape(label)}'><table><tr><th>Path</th><th>Phase 2 state</th><th>Target</th><th>Trust</th><th>Reason</th></tr>{cells}</table></section>")
    frame_links = "".join(f"<li>{html.escape(r['relative_path'])}: <a href='{html.escape(r['preview'], quote=True)}'>frames</a></li>" for r in (previews or []))
    page = "<!doctype html><html lang='ko'><meta charset='utf-8'><title>Phase 2 dataset review</title><style>body{font:16px system-ui;margin:24px}img{max-width:100%}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:6px;overflow-wrap:anywhere}section{margin-top:36px}</style><h1>Phase 2 검수</h1><p>기존 PNG는 Phase 1 당시 판정을 보여줍니다. 현재 판정은 아래 Phase 2 표를 따릅니다. 표시만으로 실물/출처를 승인하지 않습니다.</p>" + "".join(sections) + "<h2>대표 프레임 보조 자료</h2><ul>" + frame_links + "</ul></html>"
    (output / "index.html").write_text(page, encoding="utf-8")


def compile_reviews(audit_dir: Path, data_root: Path, reviews_dir: Path, output_dir: Path) -> dict:
    inputs = _load_inputs(audit_dir, data_root)
    reviews = _directory(reviews_dir, "Review input")
    output = _output_path(output_dir, inputs["audit"], inputs["data"], reviews)
    tables, hashes = _load_reviews(inputs, reviews)
    rows = _compile_rows(inputs, tables)
    relations = _compile_relations(inputs, tables)
    holdouts, evaluations = _other_reviews(inputs, tables)
    output.mkdir(parents=True)
    snapshot = output / "review_inputs"
    snapshot.mkdir()
    for name, expected_hash in hashes.items():
        shutil.copyfile(reviews / name, snapshot / name)
        if sha256_file(snapshot / name) != expected_hash:
            raise AuditError(f"Review input changed before snapshot: {name}")
    fields = list(dict.fromkeys([*inputs["rows"][0], *REVIEW_FIELDS, "audit_reason", "target_id", "frame_index", "view_pixel_sha256", "view_policy"]))
    _write_csv(output / "review_inventory.csv", rows, fields)
    _write_csv(output / "proxy_manifest.csv", [r for r in rows if r["review_state"] == "provisional_listing"], fields)
    _write_csv(output / "physical_manifest.csv", [r for r in rows if r["review_state"] == "verified_physical"], fields)
    _write_csv(output / "excluded.csv", [r for r in rows if r["review_state"] == "excluded"], fields)
    _write_csv(output / "review_required.csv", [r for r in rows if r["review_state"] == "review_required"], fields)
    from split_dataset import build_protocol
    protocol = build_protocol(rows, relations, holdouts, evaluations, output,
                              context={"integrity_ok": True, "audit_sha256": inputs["audit_hashes"]["inventory.csv"], "input_hashes": hashes})
    previews = []
    if (reviews / "frame_preview_index.csv").is_file():
        for record in _read_csv(reviews / "frame_preview_index.csv"):
            relative = _safe_relative(record["preview"])
            preview = reviews / relative
            if preview.is_symlink() or not preview.is_file():
                raise AuditError(f"Prepared frame preview missing/unsafe: {relative}")
            previews.append({**record, "preview": os.path.relpath(preview, output)})
    _review_html(inputs, output, rows, previews)
    _verify_unchanged(inputs)
    if hashes != {name: sha256_file(reviews / name) for name in hashes}:
        raise AuditError("Review input changed during compilation")
    counts = Counter(r["review_state"] for r in rows)
    summary = {**protocol, "schema_version": SCHEMA_VERSION, "id_count": len(inputs["groups"]), "image_count": len(rows),
               "review_counts": {state: counts[state] for state in sorted(STATES)},
               "accepted_images": counts["provisional_listing"] + counts["verified_physical"],
               "source_unchanged": True, "phase1_unchanged": True,
               "phase1_next_stage_ready": inputs["summary"].get("next_stage_ready", False),
               "phase1_artifact_sha256": hash_json(inputs["audit_hashes"]), "input_hashes": hashes,
               "reviewed_pair_count": sum(r["reviewed"] and not r.get("candidate_review_pending", False) for r in relations),
               "pending_pair_count": sum(not r["reviewed"] or r.get("candidate_review_pending", False) for r in relations),
               "multi_frame_file_count": sum(int(r["frame_count"]) > 1 for r in rows),
               "pending_frame_count": sum(int(r["frame_count"]) > 1 and r["relative_path"] not in {
                   f["relative_path"] for f in tables["frame_reviews.csv"] if f["frame_decision"] == "approved"} for r in rows),
               "label_confidence_counts": dict(Counter(r["evidence_tier"] or "unreviewed" for r in rows)),
               "training_executed": False, "inference_executed": False, "final_test_executed": False,
               "loss_gradient_tests_executed": False, "code_sha256": sha256_file(Path(__file__))}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Phase 2 검수·프로토콜 보고서", "", f"- ID {summary['id_count']}, 전체 이미지 {summary['image_count']}",
             "- 판정: " + json.dumps(summary["review_counts"], ensure_ascii=False),
             "- 미입력 검수자/근거를 생성하지 않았습니다. 잠정 라벨은 실물 승인과 분리됩니다.",
             f"- 원본/Phase 1 보존: {summary['source_unchanged']} / {summary['phase1_unchanged']}",
             f"- Proxy ready: {summary.get('proxy_ready', False)}; physical Re-ID ready: {summary.get('physical_reid_ready', False)}; auxiliary ready: {summary.get('physical_aux_ready', False)}", "",
             "- [검수 시트/현재 상태](index.html), [전체 행](review_inventory.csv), [Proxy](proxy_manifest.csv), [실물](physical_manifest.csv)",
             "- [관계/분할 상세](protocol_summary.json), [학습 계약](training_contract.json)", "", "## 차단 사유 및 집계", "", "```json", json.dumps(protocol, ensure_ascii=False, indent=2), "```", "",
             "실제 inference, Head 학습, 최종 Test, loss/gradient 적용 검증은 실행하지 않았습니다.",
             "physical_aux_ready는 새로운 촬영 검증과 별개이며 Proxy 예약 완료 후 촬영 대기가 Proxy 실행을 막지 않습니다.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "compile"):
        p = sub.add_parser(name)
        p.add_argument("--audit-dir", type=Path, required=True)
        p.add_argument("--data-root", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        if name == "compile":
            p.add_argument("--reviews-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            summary = prepare_reviews(args.audit_dir, args.data_root, args.output_dir)
        else:
            summary = compile_reviews(args.audit_dir, args.data_root, args.reviews_dir, args.output_dir)
    except (AuditError, OSError, ValueError, KeyError) as exc:
        print(f"Phase 2 failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
