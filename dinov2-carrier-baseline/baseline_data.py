"""Read the frozen Phase 2 dataset without changing labels, splits, or images.

Reading a source SHA for integrity does not extract a model feature or evaluate
Test. Model callers choose their permitted rows explicitly with ``rows_for``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Mapping

from PIL import Image

from audit_core import _rgb, _scan, sha256_file
from review_dataset import SCHEMAS, membership_hash, _validate_review
from split_dataset import MANIFEST_FIELDS, validate_training_contract


FROZEN_PROTOCOL_SHA256 = "51cd60d0ba57138054597724b8d54351c5e77934f96e43a4c16dfa6bfba052fd"
FROZEN_CONTRACT_SHA256 = "98fe138351303fd752d9b31ccbf142a5e6933e252c54d333036b45ffeeb77a7f"
FROZEN_INVENTORY_SHA256 = "fe9aa83af3aecfe08a5c90dfcc9f94a6993899aedcbb73158b0da4614fe56a21"
FOLDS = ("train", "validation", "test")


def _directory(path: Path, description: str) -> Path:
    raw = Path(path).expanduser().absolute()
    # Canonicalize system aliases such as macOS /tmp -> /private/tmp. A selected
    # root itself must not be a symlink; files inside its canonical root are
    # checked separately, so a symlink cannot escape the dataset.
    if raw.is_symlink():
        raise ValueError(f"Symlink is not permitted: {raw}")
    if not raw.is_dir():
        raise ValueError(f"{description} directory does not exist: {raw}")
    return raw.resolve()


def _no_symlinks(path: Path) -> None:
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError(f"Symlink is not permitted: {path}")


def _relative(value: str) -> str:
    p = PurePosixPath(value)
    if not value or p.is_absolute() or ".." in p.parts or "\\" in value or p.as_posix() != value:
        raise ValueError(f"Unsafe relative path: {value}")
    return value


def _file(root: Path, relative: str) -> Path:
    path = root / _relative(relative)
    _no_symlinks(path)
    if not path.is_file():
        raise ValueError(f"Required file does not exist: {path}")
    return path


def _json(path: Path) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if not headers or len(headers) != len(set(headers)):
            raise ValueError(f"Missing/duplicate CSV columns: {path}")
        rows = list(reader)
    if any(None in row or any(not isinstance(v, str) for v in row.values()) for row in rows):
        raise ValueError(f"Malformed CSV row: {path}")
    return rows


def _indexed(rows: list[dict], field: str, description: str) -> dict[str, dict]:
    result = {}
    for row in rows:
        key = row.get(field, "")
        if not key or key in result:
            raise ValueError(f"Missing/duplicate {description}: {key}")
        result[key] = row
    return result


def _digest(value: str, description: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"Invalid SHA-256 for {description}")
    return value


def _row_key(row: Mapping[str, str]) -> tuple:
    return (FOLDS.index(row["split"]) if row["split"] in FOLDS else len(FOLDS),
            row["target_id"], row["relative_path"], row["role"])


@dataclass(frozen=True)
class Phase2Dataset:
    phase2_dir: Path
    data_root: Path
    rows: tuple[dict[str, str], ...]
    all_split_rows: tuple[dict[str, str], ...]
    inventory_rows: tuple[dict[str, str], ...]
    hashes: dict[str, str]
    protocol: dict
    summary: dict

    @property
    def protocol_sha256(self) -> str:
        return self.hashes["protocol.json"]

    def rows_for(self, *splits: str) -> list[dict[str, str]]:
        """Return copies in fixed fold/target/path order, never an implicit sample."""
        selected = set(splits or FOLDS)
        if not selected.issubset(FOLDS):
            raise ValueError("Only train, validation, and test rows can be requested")
        return [dict(row) for row in self.rows if row["split"] in selected]


def load_phase2_dataset(
    phase2_dir: Path,
    data_root: Path,
    expected_protocol_sha256: str = FROZEN_PROTOCOL_SHA256,
    expected_counts: tuple[int, int, int] = (73, 24, 24),
    *,
    expected_contract_sha256: str = FROZEN_CONTRACT_SHA256,
    expected_inventory_sha256: str | None = None,
) -> Phase2Dataset:
    """Authenticate Phase 2 metadata and every original file; do not decode Test.

    The official protocol, contract and inventory hashes are pinned. Alternate
    synthetic/test protocols require explicit trusted hashes from their caller.
    Readiness booleans alone never authorize changed manifests.
    """
    phase2 = _directory(phase2_dir, "Phase 2")
    data = _directory(data_root, "Source")
    if phase2 == data or phase2.is_relative_to(data) or data.is_relative_to(phase2):
        raise ValueError("Phase 2 and source directories must not overlap")
    if len(expected_counts) != 3 or any(not isinstance(x, int) or x < 1 for x in expected_counts):
        raise ValueError("Expected counts must contain three positive ID counts")
    if expected_inventory_sha256 is None:
        if expected_protocol_sha256 != FROZEN_PROTOCOL_SHA256:
            raise ValueError("An alternate protocol needs an explicit inventory hash")
        expected_inventory_sha256 = FROZEN_INVENTORY_SHA256
    expected = {"protocol.json": _digest(expected_protocol_sha256, "protocol"),
                "training_contract.json": _digest(expected_contract_sha256, "contract"),
                "review_inventory.csv": _digest(expected_inventory_sha256, "inventory")}
    hashes = {}
    for name, digest in expected.items():
        hashes[name] = sha256_file(_file(phase2, name))
        if hashes[name] != digest:
            raise ValueError(f"Expected {name} hash mismatch")
    protocol = _json(phase2 / "protocol.json")
    contract = _json(phase2 / "training_contract.json")
    for name in contract.get("files", {}):
        hashes[name] = sha256_file(_file(phase2, name))
    validate_training_contract(phase2, expected_protocol_sha256=expected_protocol_sha256,
                               expected_manifest_sha256=contract["files"].get("train_manifest.csv"))
    summary = _json(_file(phase2, "summary.json"))
    hashes["summary.json"] = sha256_file(phase2 / "summary.json")
    if summary.get("proxy_ready") is not True or summary.get("block_reasons", {}).get("proxy"):
        raise ValueError("Phase 2 proxy_ready must be true with no Proxy blockers")
    if summary.get("protocol_sha256") != hashes["protocol.json"] or summary.get("training_contract_sha256") != hashes["training_contract.json"]:
        raise ValueError("Phase 2 summary hash links do not match")
    if protocol.get("seeds") != {"split": 42, "known_unknown": 43, "gallery": 44}:
        raise ValueError("Unexpected split/evaluation seeds")
    if protocol.get("candidate_selection_before_model_scores") is not True:
        raise ValueError("Evaluation candidates were not fixed before model scores")
    analysis = protocol.get("analyses", {}).get("proxy_listing_v1", {})
    if analysis.get("block_reasons"):
        raise ValueError("Frozen Proxy protocol contains blockers")
    if analysis.get("target_counts") != list(expected_counts):
        raise ValueError("Frozen protocol ID counts differ from expected counts")
    if summary.get("protocols", {}).get("proxy_listing_v1") != analysis:
        raise ValueError("Summary analysis differs from the frozen protocol")
    if summary.get("reservation_complete") is not True or summary.get("reservation_registry") != protocol.get("reservation_registry"):
        raise ValueError("Summary reservation registry differs from the frozen protocol")

    wanted_inputs = {*SCHEMAS, "review_context.json"}
    input_hashes = protocol.get("input_hashes", {})
    if set(input_hashes) != wanted_inputs:
        raise ValueError("Unexpected Phase 2 review-input membership")
    for name, digest in input_hashes.items():
        key = "review_inputs/" + name
        hashes[key] = sha256_file(_file(phase2, key))
        if hashes[key] != digest:
            raise ValueError(f"Review input hash mismatch: {name}")
    if summary.get("input_hashes") != input_hashes:
        raise ValueError("Summary/review input hash links differ")
    context = _json(phase2 / "review_inputs/review_context.json")
    inventory = _csv(phase2 / "review_inventory.csv")
    index = _indexed(inventory, "relative_path", "inventory path")
    if len(inventory) != summary.get("image_count"):
        raise ValueError("Inventory/source image count differs from summary")
    groups = defaultdict(list)
    for row in inventory:
        relative = _relative(row["relative_path"])
        parts = PurePosixPath(relative).parts
        if len(parts) != 3 or parts[0] != row.get("source_label") or parts[1] != row.get("session"):
            raise ValueError(f"Inventory source/session mismatch: {relative}")
        if row.get("decode_status") != "ok" or int(row.get("frame_count", "0")) < 1:
            raise ValueError(f"Unaudited/invalid source image: {relative}")
        for field in ("sha256", "pixel_sha256", "view_pixel_sha256"):
            _digest(row.get(field), relative + ":" + field)
        groups[row["source_label"]].append(row)
    if len(groups) != summary.get("id_count"):
        raise ValueError("Inventory source ID count differs from summary")
    counts = Counter(row.get("review_state", "") for row in inventory)
    reported = {state: counts[state] for state in ("excluded", "provisional_listing", "review_required", "verified_physical")}
    if summary.get("review_counts") != reported or summary.get("accepted_images") != counts["provisional_listing"] + counts["verified_physical"]:
        raise ValueError("Summary label counts differ from reviewed inventory")
    if membership_hash(inventory) != context.get("source_membership_sha256"):
        raise ValueError("Source membership hash differs from frozen review context")
    if {label: membership_hash(group) for label, group in groups.items()} != context.get("id_memberships"):
        raise ValueError("Source ID memberships differ from frozen review context")
    paths, labels, errors, _ = _scan(data)
    if errors or set(labels) != set(groups) or {p.relative_to(data).as_posix() for p in paths} != set(index):
        raise ValueError("Source structure/membership changed: " + ";".join(errors))
    for relative, row in index.items():
        if sha256_file(_file(data, relative)) != row["sha256"]:
            raise ValueError(f"Source SHA-256 mismatch: {relative}")
    hashes["source_membership_sha256"] = context["source_membership_sha256"]

    frame_rows = _indexed(_csv(phase2 / "review_inputs/frame_reviews.csv"), "relative_path", "frame review")
    id_reviews = _indexed(_csv(phase2 / "review_inputs/id_reviews.csv"), "source_label", "ID review")
    image_reviews = _indexed(_csv(phase2 / "review_inputs/image_reviews.csv"), "relative_path", "image review")
    if set(id_reviews) != set(groups) or set(image_reviews) != set(index):
        raise ValueError("Review row membership differs from inventory")
    for label, row in id_reviews.items():
        if row.get("membership_sha256") != context["id_memberships"][label]:
            raise ValueError("ID review membership hash mismatch: " + label)
    for relative, row in image_reviews.items():
        if row.get("sha256") != index[relative]["sha256"]:
            raise ValueError("Image review SHA mismatch: " + relative)

    split_rows = _csv(phase2 / "split_manifest.csv")
    _indexed(split_rows, "relative_path", "split path")
    graph = _json(phase2 / "graph_groups.json")
    aliases = {}
    for canonical, members in graph.get("identity_aliases", {}).items():
        if not members or canonical != min(members):
            raise ValueError("Identity aliases do not use the canonical sorted target")
        for member in members:
            if member in aliases:
                raise ValueError("Identity alias belongs to more than one target")
            aliases[member] = canonical
    proxy_rows = _csv(_file(phase2, "proxy_manifest.csv"))
    if sorted(proxy_rows, key=lambda r: r["relative_path"]) != sorted((r for r in inventory if r.get("review_state") == "provisional_listing"), key=lambda r: r["relative_path"]):
        raise ValueError("Proxy manifest differs from reviewed inventory")
    hashes["proxy_manifest.csv"] = sha256_file(phase2 / "proxy_manifest.csv")
    combined = []
    for row in split_rows:
        relative = _relative(row["relative_path"])
        original = index.get(relative)
        if original is None or row.get("protocol") != "proxy_listing_v1":
            raise ValueError("Unknown/non-Proxy split row: " + relative)
        if original.get("review_state") != "provisional_listing":
            raise ValueError("An excluded/unreviewed image entered the split")
        for field in set(MANIFEST_FIELDS) & set(original) - {"protocol", "split", "role", "leakage_group_id", "duplicate_view_group_id", "target_id", "original_target_id"}:
            if row[field] != original[field]:
                raise ValueError(f"Split/review inventory mismatch for {field}: {relative}")
        selected = image_reviews[relative] if image_reviews[relative].get("review_state") else id_reviews[original["source_label"]]
        _validate_review(selected, relative)
        for field in ("review_state", "proxy_label_id", "physical_instance_id", "source_type", "evidence_tier", "provenance", "ai_status"):
            if selected.get(field, "") != original.get(field, ""):
                raise ValueError(f"Review trust/label mismatch for {field}: {relative}")
        if original.get("physical_instance_id") or original.get("ai_status") != "reviewed_no_ai":
            raise ValueError("Proxy must remain nonphysical with explicit real-photo review")
        if row.get("original_target_id") != original.get("target_id"):
            raise ValueError("Original target differs from reviewed label")
        if aliases.get(row["original_target_id"]) != row.get("target_id"):
            raise ValueError("Canonical target differs from reviewed identity aliases")
        merged = {**original, **row}
        if int(original["frame_count"]) > 1:
            review = frame_rows.get(relative, {})
            if (original.get("format") != "MPO" or original.get("view_policy") != "reviewed-mpo-primary-rgb-v1"
                    or review.get("frame_decision") != "approved" or review.get("frame_index") != "0"
                    or review.get("sha256") != original["sha256"] or review.get("view_pixel_sha256") != row["view_pixel_sha256"]):
                raise ValueError("MPO representative frame is not explicitly approved: " + relative)
            merged["frame_review_approved"] = "yes"
        else:
            if original.get("view_policy") != "single-frame-rgb-v1":
                raise ValueError("Unexpected single-frame policy: " + relative)
            merged["frame_review_approved"] = "not_required"
        if row.get("frame_index") != "0":
            raise ValueError("Only the frozen frame 0 may be used")
        combined.append(merged)
    if {r["relative_path"] for r in combined} != {r["relative_path"] for r in proxy_rows}:
        raise ValueError("Split does not account for every accepted Proxy image")
    used = [r for r in combined if r["split"] in FOLDS]
    _validate_splits(used, combined, protocol, expected_counts)
    train = [{k: row[k] for k in MANIFEST_FIELDS} for row in used if row["split"] == "train"]
    if sorted(train, key=lambda r: r["relative_path"]) != sorted(_csv(phase2 / "train_manifest.csv"), key=lambda r: r["relative_path"]):
        raise ValueError("Train manifest differs from the fixed split")
    if any(sha256_file(_file(phase2, name)) != digest for name, digest in contract["files"].items()):
        raise ValueError("Phase 2 files changed during validation")
    return Phase2Dataset(phase2, data, tuple(sorted(used, key=_row_key)),
                         tuple(sorted(combined, key=_row_key)), tuple(sorted(inventory, key=lambda r: r["relative_path"])),
                         hashes, protocol, summary)


def _validate_splits(used: list[dict], all_rows: list[dict], protocol: dict, expected_counts: tuple) -> None:
    target_folds, leak_folds, views = defaultdict(set), defaultdict(set), defaultdict(list)
    reserved_paths = {p for entry in protocol.get("reservation_registry", []) if entry.get("reserved") for p in entry.get("reserved_relative_paths", [])}
    registry = protocol.get("reservation_registry", [])
    if len(registry) != 5 or len({r.get("aux_id") for r in registry}) != 5 or not all(r.get("reserved") for r in registry):
        raise ValueError("All five auxiliary holdouts must remain reserved")
    for row in all_rows:
        if row["split"] not in FOLDS and (row["split"], row["role"]) != ("unused", "repeated_view_representative_not_selected"):
            raise ValueError("Unexpected role outside the three frozen folds")
    for row in used:
        fold, target = row["split"], row["target_id"]
        if not target or not target.startswith("proxy:") or not row["leakage_group_id"] or not row["duplicate_view_group_id"]:
            raise ValueError("Missing Proxy target/leakage/repeated-view group")
        if row["relative_path"] in reserved_paths or row["source_label"] in {"C09", "C10"}:
            raise ValueError("Reserved auxiliary images entered a Proxy fold")
        if row["role"] not in ({"train"} if fold == "train" else {"gallery", "query", "unknown_query"}):
            raise ValueError("Invalid role for frozen fold")
        target_folds[target].add(fold); leak_folds[row["leakage_group_id"]].add(fold); views[row["duplicate_view_group_id"]].append(row)
    if any(len(v) != 1 for v in target_folds.values()) or any(len(v) != 1 for v in leak_folds.values()):
        raise ValueError("Target/leakage group crosses train/validation/test")
    if any(len(v) != 1 for v in views.values()):
        raise ValueError("Repeated view has more than one selected representative")
    analyses = protocol["analyses"]["proxy_listing_v1"]["splits"]
    for fold, expected in zip(FOLDS, expected_counts):
        current = [r for r in used if r["split"] == fold]
        labels = {r["target_id"] for r in current}
        if len(labels) != expected:
            raise ValueError("Frozen split ID count mismatch: " + fold)
        counts = dict(Counter(r["role"] for r in current))
        if counts != analyses[fold]["roles"]:
            raise ValueError("Frozen split role counts differ: " + fold)
        if fold == "train":
            if any(n < 2 for n in Counter(r["target_id"] for r in current).values()):
                raise ValueError("Train ID lacks a distinct positive view")
            continue
        gallery = Counter(r["target_id"] for r in current if r["role"] == "gallery")
        queries = {r["target_id"] for r in current if r["role"] == "query"}
        unknown = {r["target_id"] for r in current if r["role"] == "unknown_query"}
        if not gallery or any(n != 1 for n in gallery.values()) or queries != set(gallery) or set(gallery) & unknown:
            raise ValueError("Gallery/Query/unknown identity definitions are ambiguous")
        if len(gallery) < 5 or len(unknown) < 5:
            raise ValueError("Evaluation minimum known/unknown identity counts not met")
        if len(gallery) != analyses[fold]["known_label_count"] or len(unknown) != analyses[fold]["unknown_label_count"]:
            raise ValueError("Evaluation candidate counts differ from frozen protocol")


def read_representative_image(data_root: Path, row: Mapping[str, str]) -> Image.Image:
    """Decode a validated row exactly as Phase 2 hashed it; never skip a failure."""
    root = _directory(data_root, "Source")
    path = _file(root, row["relative_path"])
    if sha256_file(path) != row.get("sha256"):
        raise ValueError("Source SHA-256 mismatch: " + row["relative_path"])
    if str(row.get("frame_index")) != "0":
        raise ValueError("Only representative frame 0 is permitted")
    result = None
    try:
        with Image.open(path) as image:
            image.seek(0)
            frames = getattr(image, "n_frames", 1)
            if frames != int(row["frame_count"]):
                raise ValueError("Source frame count differs from audit")
            if frames > 1:
                if (frames != 2 or image.format != "MPO" or image.mode != "RGB"
                        or row.get("view_policy") != "reviewed-mpo-primary-rgb-v1"
                        or row.get("frame_review_approved") != "yes"):
                    raise ValueError("Unapproved or unsupported multi-frame input")
                primary_size = image.size
                result = _rgb(image)
                image.seek(1); image.load()
                if image.mode != "L" or image.size != (primary_size[0] // 2, primary_size[1] // 2):
                    raise ValueError("Unexpected MPO auxiliary frame")
            else:
                if row.get("view_policy") != "single-frame-rgb-v1":
                    raise ValueError("Unexpected single-frame policy")
                result = _rgb(image)
        digest = hashlib.sha256(f"RGB:{result.width}:{result.height}:".encode("ascii"))
        digest.update(result.tobytes())
        if digest.hexdigest() != row.get("view_pixel_sha256"):
            raise ValueError("Representative pixel SHA-256 mismatch")
        if sha256_file(path) != row["sha256"]:
            raise ValueError("Source changed during decode")
        return result
    except Exception as exc:
        if result is not None:
            result.close()
        raise ValueError(f"Cannot read approved representative {row['relative_path']}: {exc}") from exc


def ensure_output_directory(path: Path, dataset: Phase2Dataset, *protected: Path, allow_existing: bool = False) -> Path:
    """Validate an output/cache destination; this read-only module does not create it."""
    raw = Path(path).expanduser().absolute()
    if raw.is_symlink():
        raise ValueError(f"Symlink is not permitted: {raw}")
    out = raw.resolve()
    for root in (dataset.data_root, dataset.phase2_dir, *map(lambda p: Path(p).resolve(), protected)):
        if out == root or out.is_relative_to(root) or root.is_relative_to(out):
            raise ValueError("Output/cache must not overlap protected input directories")
    if out.exists() and (not allow_existing or not out.is_dir()):
        raise ValueError("Output already exists or is not a directory")
    return out
