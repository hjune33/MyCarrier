"""Manifest and leakage checks. Does not import torch or download model weights."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROLES = {"gallery", "ai", "query", "control", "generation_reference"}


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def difference_hash(image):
    pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), "big")


def audit_manifest(manifest_path: Path):
    """Reject unknown identity/lineage, shared sources, duplicates and missing inputs.

    Metadata assertions require human evidence; hashes alone cannot establish physical
    identity or independence. Near duplicates are review candidates, never auto labels.
    """
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors, warnings, frozen, near_pairs = [], [], [], []
    protocol = manifest.get("query_protocol", "independent_capture")
    if protocol not in {"independent_capture", "source_disjoint_exploratory"}:
        errors.append("Unknown query_protocol")
    if protocol == "source_disjoint_exploratory":
        warnings.append("Exploratory image-disjoint queries; capture sessions may be shared. No independent-session generalization claim.")
    images = manifest.get("images", [])
    if manifest.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    if manifest.get("protocol_reviewed") is not True:
        errors.append("protocol_reviewed must be true after ID/ROI/source review")
    if not isinstance(images, list) or not images:
        return manifest, {"status": "blocked", "errors": errors + ["No images in manifest"],
                          "warnings": [], "counts": {}, "input_files": [], "near_duplicate_candidates": []}
    ids = [r.get("image_id") for r in images]
    if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
        errors.append("image_id must be a nonempty unique string")
    by_id = {r.get("image_id"): r for r in images}
    roles = {role: [r for r in images if r.get("role") == role] for role in ROLES}
    root = manifest_path.parent / manifest.get("image_root", ".")
    real_ids = {r.get("carrier_id") for r in roles["gallery"]}
    ai_counts = Counter(r.get("carrier_id") for r in roles["ai"])
    if len(real_ids) < 2:
        errors.append("At least two gallery carrier IDs are required")
    if not roles["query"] or not roles["ai"]:
        errors.append("Both real queries and AI augmentation images are required")
    if set(ai_counts) != real_ids:
        errors.append("AI and baseline gallery must cover the same carrier IDs")
    if len(real_ids) <= 3:
        warnings.append("Top-3 is trivial with <=3 gallery IDs")
    for row in images:
        iid, role = row.get("image_id"), row.get("role")
        if role not in ROLES or not isinstance(row.get("carrier_id"), str) or not row["carrier_id"].strip() or row["carrier_id"] != row["carrier_id"].strip():
            errors.append(f"{iid}: invalid role/carrier_id")
        expected_kind = "ai" if role == "ai" else "real"
        if row.get("kind") != expected_kind:
            errors.append(f"{iid}: role requires kind={expected_kind}")
        if row.get("identity_verified") is not True:
            errors.append(f"{iid}: physical carrier identity/mapping unverified")
        if role != "ai" and any(not isinstance(row.get(key), str) or not row[key].strip() or row[key] != row[key].strip() or row[key].lower() in {"none", "unknown", "unverified", "pending"} for key in ("capture_id", "source_id")):
            errors.append(f"{iid}: real input requires capture_id and original source_id")
        if role == "query":
            if row.get("carrier_id") not in real_ids:
                errors.append(f"{iid}: query truth is not in baseline gallery")
            if row.get("independence_verified") is not True:
                errors.append(f"{iid}: query independence unverified")
        if role == "ai":
            refs = row.get("generation_reference_ids", [])
            if not refs or row.get("lineage_complete") is not True:
                errors.append(f"{iid}: complete generation reference lineage required")
            for ref_id in refs:
                ref = by_id.get(ref_id)
                if ref is None or ref.get("kind") != "real":
                    errors.append(f"{iid}: unresolved/non-real reference {ref_id}")
                elif ref.get("role") == "query" or ref.get("carrier_id") != row.get("carrier_id"):
                    errors.append(f"{iid}: query leakage or wrong identity in reference {ref_id}")
                elif ref.get("role") != "gallery":
                    errors.append(f"{iid}: generation reference {ref_id} must be in baseline A to control real source information")
        if not isinstance(row.get("path"), str) or not row["path"]:
            errors.append(f"{iid}: missing path")
            continue
        path = (root / row["path"]).resolve()
        try:
            raw_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            image = read_rgb(path)
            pixel_sha = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            dhash = difference_hash(image)
            if row.get("sha256") and row["sha256"] != raw_sha:
                errors.append(f"{iid}: SHA-256 mismatch")
            frozen.append({"image_id": iid, "path": str(path), "sha256": raw_sha,
                           "rgb_sha256": pixel_sha, "size": list(image.size), "dhash": dhash})
        except (OSError, ValueError) as exc:
            errors.append(f"{iid}: missing/unreadable image: {path} ({type(exc).__name__})")
    # Include *all* real provenance records, including references outside gallery.
    nonqueries = [r for r in images if r.get("role") != "query"]
    for query in roles["query"]:
        for other in nonqueries:
            for key in ("source_id", "capture_id"):
                if query.get(key) is not None and query[key] == other.get(key):
                    message = f"{query['image_id']}: shared {key} with {other['image_id']}"
                    if key == "capture_id" and protocol == "source_disjoint_exploratory":
                        warnings.append(message)
                    else:
                        errors.append(message)
    approved = {}
    for review in manifest.get("reviewed_distinct_pairs", []):
        if len(review.get("image_ids", [])) == 2 and review.get("evidence", "").strip():
            approved[frozenset(review["image_ids"])] = review["evidence"]
    for i, left in enumerate(frozen):
        for right in frozen[i + 1:]:
            pair = [left["image_id"], right["image_id"]]
            if left["path"] == right["path"] or left["sha256"] == right["sha256"] or left["rgb_sha256"] == right["rgb_sha256"]:
                errors.append(f"Duplicate input bytes/pixels/path: {pair}")
            elif (distance := (left["dhash"] ^ right["dhash"]).bit_count()) <= 4:
                reviewed = frozenset(pair) in approved
                near_pairs.append({"image_ids": pair, "dhash_distance": distance, "reviewed_distinct": reviewed})
                if not reviewed:
                    errors.append(f"Near-duplicate review required: {pair}")
    control_counts = Counter(r.get("carrier_id") for r in roles["control"])
    control_available = bool(control_counts) and control_counts == ai_counts
    if not control_available:
        warnings.append("C unavailable: real control additions must match AI counts per carrier ID exactly")
    counts = dict(Counter(r.get("role", "invalid") for r in images))
    return manifest, {"status": "ready" if not errors else "blocked", "errors": errors,
                      "query_protocol": protocol,
                      "warnings": warnings, "counts": counts, "n_carriers": len(real_ids),
                      "control_available": control_available, "input_files": frozen,
                      "near_duplicate_candidates": near_pairs,
                      "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}


def gallery_sets(manifest, control_available=False):
    galleries = {name: defaultdict(list) for name in (["A", "B", "C"] if control_available else ["A", "B"])}
    for row in manifest["images"]:
        for experiment in galleries:
            if row["role"] == "gallery" or (experiment == "B" and row["role"] == "ai") or (experiment == "C" and row["role"] == "control"):
                galleries[experiment][row["carrier_id"]].append(row["image_id"])
    return galleries
