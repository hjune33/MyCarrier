"""Locked, read-only v2 proxy media. No tensors, models, or inference.

The representative RGB hash is the pre-resize, EXIF-oriented, white-alpha
composite used by the existing audit. Model preprocessing is a separately pinned
protocol field; this module never resizes or augments research images.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass  # Actual HEIC decoding fails clearly if the decoder is unavailable.

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".avif"})
PARTITIONS = ("train", "validation", "test")
ROLES = frozenset({"train", "gallery", "query_known", "query_unknown"})
LEGACY_TEST_LABELS = frozenset({
    "C02", "C16", "C23", "C26", "C30", "C37", "C40", "C45", "C72", "C79", "C84", "C89",
    "C95", "C97", "C112", "C132", "C141", "C147", "C149", "C150", "C153", "C162", "C165", "C172",
})
FIELDS = ("source_label", "relative_path", "raw_sha256", "pixel_sha256", "partition", "role",
          "leakage_group", "view_group", "label_scope", "frame_policy", "frame_count", "bytes")
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_LABEL = re.compile(r"C\d{2,3}\Z")


class V2DataError(ValueError):
    """Invalid or changed inputs; never silently accept a smaller dataset."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value, field: str) -> str:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise V2DataError(f"Invalid SHA-256: {field}")
    return value


def _json(text: str):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise V2DataError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    def nonfinite(value):
        raise V2DataError(f"Non-finite JSON number: {value}")
    return json.loads(text, object_pairs_hook=unique, parse_constant=nonfinite)


def _relative(value: str, *, image: bool = False) -> PurePosixPath:
    if not isinstance(value, str):
        raise V2DataError("Relative path must be a string")
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or ".." in path.parts or "\\" in value
            or path.as_posix() != value or "\x00" in value):
        raise V2DataError(f"Unsafe relative path: {value!r}")
    if image and (len(path.parts) != 3 or not _LABEL.fullmatch(path.parts[0])
                  or not re.fullmatch(r"session\d{2,}", path.parts[1])):
        raise V2DataError(f"Invalid ID/session image path: {value!r}")
    return path


def _file(root: Path, relative: str, *, image: bool = False) -> Path:
    rel = _relative(relative, image=image)
    root = Path(root)
    if root.is_symlink():
        raise V2DataError("Source root must not be a symlink")
    target = root / str(rel)
    cursor = target
    while cursor != root:
        if cursor.is_symlink():
            raise V2DataError(f"Symlink is not an immutable input: {relative}")
        cursor = cursor.parent
    if not target.is_file() or not target.resolve().is_relative_to(root.resolve()):
        raise V2DataError(f"Missing or unsafe regular file: {relative}")
    return target


def _integer(value, field: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise V2DataError(f"Invalid integer: {field}")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise V2DataError(f"Invalid integer: {field}") from exc
    if str(result) != str(value) or result < minimum:
        raise V2DataError(f"Invalid integer: {field}")
    return result


def _strings(protocol: Mapping, key: str, *, hashes: bool = False) -> set[str]:
    values = protocol.get(key)
    if not isinstance(values, list) or any(not isinstance(x, str) or not x for x in values):
        raise V2DataError(f"Protocol requires list: {key}")
    if len(values) != len(set(values)):
        raise V2DataError(f"Duplicate protocol entries: {key}")
    if hashes:
        for value in values:
            _digest(value, key)
    return set(values)


def _pairs(protocol: Mapping, key: str) -> set[tuple[str, str]]:
    pairs = protocol.get(key)
    if not isinstance(pairs, list):
        raise V2DataError(f"Protocol requires relationship list: {key}")
    result = set()
    for pair in pairs:
        if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                or any(not isinstance(x, str) or not _LABEL.fullmatch(x) for x in pair)):
            raise V2DataError(f"Malformed relationship: {key}")
        normalized = tuple(sorted(pair))
        if normalized in result:
            raise V2DataError(f"Duplicate relationship: {key}")
        result.add(normalized)
    return result


def partition_counts(rows: Sequence[Mapping]) -> dict[str, dict[str, int]]:
    """Counts derive only from locked membership, without reading model outputs."""
    result = {}
    for partition in PARTITIONS:
        members = [row for row in rows if row["partition"] == partition]
        counts = Counter(row["role"] for row in members)
        result[partition] = {
            "ids": len({row["source_label"] for row in members}), "images": len(members),
            "known_ids": len({row["source_label"] for row in members if row["role"] in {"gallery", "query_known"}}),
            "unknown_ids": len({row["source_label"] for row in members if row["role"] == "query_unknown"}),
            **{role: counts[role] for role in sorted(ROLES)},
        }
    return result


def validate_records(rows: Sequence[Mapping], protocol: Mapping) -> dict:
    """Validate labels, enrollment, declared source components, and denies.

    Conservative source components constrain split placement; they never merge
    proxy IDs or establish physical identity. Explicit uncertain pairs remain
    masked both from positives and the negative denominator/mining.
    """
    if protocol.get("schema_version") != "carrier-v2-protocol-v1":
        raise V2DataError("Unsupported v2 protocol schema")
    if protocol.get("negative_policy") != "mask_uncertain":
        raise V2DataError("Uncertain relationships must remain masked")
    if not isinstance(protocol.get("preprocessing"), dict) or not protocol["preprocessing"]:
        raise V2DataError("Missing separately pinned preprocessing configuration")
    reserved = _strings(protocol, "reserved_source_labels")
    if not (LEGACY_TEST_LABELS | {"C09", "C10"}) <= reserved:
        raise V2DataError("Protocol omitted old Test or identified physical-evaluation reservations")
    denied_raw = _strings(protocol, "reserved_raw_sha256", hashes=True)
    denied_pixels = _strings(protocol, "reserved_pixel_sha256", hashes=True)
    approved_frames = _strings(protocol, "approved_frame0_raw_sha256", hashes=True)
    denied_groups = _strings(protocol, "reserved_leakage_groups")
    old_development = _strings(protocol, "historical_development_source_labels")
    uncertain = _pairs(protocol, "uncertain_id_pairs")
    distinct = _pairs(protocol, "confirmed_distinct_id_pairs")
    if uncertain & distinct:
        raise V2DataError("Conflicting uncertain and confirmed-distinct relations")
    groups = protocol.get("leakage_groups")
    if not isinstance(groups, dict) or any(not isinstance(k, str) or not _LABEL.fullmatch(k)
                                         or not isinstance(v, str) or not v for k, v in groups.items()):
        raise V2DataError("Missing label-to-source component mapping")
    for source_group in protocol.get("source_relation_groups", []):
        if (not isinstance(source_group, list) or len(source_group) < 2
                or any(label not in groups for label in source_group)
                or len({groups[label] for label in source_group}) != 1):
            raise V2DataError("Declared source relationship split across components")
    # Reservation propagates through the complete source component mapping,
    # including labels not themselves included in the curated manifest.
    denied_groups |= {groups[label] for label in reserved if label in groups}
    development_groups = {groups[label] for label in old_development if label in groups}
    uncertain_groups = {groups[label] for pair in uncertain for label in pair if label in groups}
    by_label, by_group = defaultdict(list), defaultdict(list)
    unique = {name: set() for name in ("relative_path", "raw_sha256", "pixel_sha256")}
    view_owner = {}
    for row in rows:
        if any(field not in row or row[field] == "" for field in FIELDS):
            raise V2DataError("Missing v2 manifest field")
        label = row["source_label"]
        rel = _relative(row["relative_path"], image=True)
        if label != rel.parts[0]:
            raise V2DataError("Folder label disagrees with source label")
        if rel.suffix.lower() not in IMAGE_EXTENSIONS:
            raise V2DataError("Unsupported v2 image extension")
        for field in ("raw_sha256", "pixel_sha256"):
            _digest(row[field], field)
        if row["label_scope"] != "proxy":
            raise V2DataError("v2 labels must retain explicit proxy scope")
        partition, role = row["partition"], row["role"]
        if partition not in PARTITIONS or role not in ROLES:
            raise V2DataError("Invalid partition or role")
        if (partition == "train") != (role == "train"):
            raise V2DataError("Train/evaluation role mismatch")
        if label in old_development and partition != "train":
            raise V2DataError("Historical development ID entered fresh evaluation")
        group = row["leakage_group"]
        if groups.get(label) != group:
            raise V2DataError("Manifest source group disagrees with pinned protocol")
        if group in development_groups and partition != "train":
            raise V2DataError("Historical development source component entered fresh evaluation")
        if group in uncertain_groups and partition != "train":
            raise V2DataError("Unresolved identity component must remain Train-only and masked")
        if (label in reserved or group in denied_groups or row["raw_sha256"] in denied_raw
                or row["pixel_sha256"] in denied_pixels):
            raise V2DataError("Reserved evaluation data or connected source entered v2")
        if row["frame_policy"] not in {"single_frame", "frame0_approved"}:
            raise V2DataError("Unapproved representative-frame policy")
        frames = _integer(row["frame_count"], "frame_count", minimum=1)
        _integer(row["bytes"], "bytes", minimum=1)
        if frames > 1 and row["frame_policy"] != "frame0_approved":
            raise V2DataError("Multiple frames require prior frame0 approval")
        if row["frame_policy"] == "frame0_approved" and rel.suffix.lower() not in {".jpg", ".jpeg"}:
            raise V2DataError("Only previously approved MPO may use frame0 policy")
        if row["frame_policy"] == "frame0_approved" and row["raw_sha256"] not in approved_frames:
            raise V2DataError("Frame0 policy lacks a pinned historical approval")
        for field, seen in unique.items():
            if row[field] in seen:
                raise V2DataError(f"Duplicate manifest {field}")
            seen.add(row[field])
        view = row["view_group"]
        if not isinstance(view, str) or not view:
            raise V2DataError("Empty view group")
        if view in view_owner and view_owner[view] != (label, partition):
            raise V2DataError("View group crossed identity or partition")
        view_owner[view] = (label, partition)
        if partition != "train" and str(row.get("eligible_gallery_query", "")).lower() != "true":
            raise V2DataError("Evaluation requires reviewed whole-object view eligibility")
        if partition != "train" and str(row.get("gallery_query_reviewed", "")).lower() != "true":
            raise V2DataError("Evaluation requires an explicit per-image gallery/query visual review")
        by_label[label].append(row)
        by_group[group].append(row)
    if not rows or {row["partition"] for row in rows} != set(PARTITIONS):
        raise V2DataError("All three v2 partitions must be nonempty")
    for label, members in by_label.items():
        if len({row["partition"] for row in members}) != 1:
            raise V2DataError("Identity crossed partitions")
        views = {row["view_group"] for row in members}
        if len(views) < 2:
            raise V2DataError("ID lacks two reviewed distinct views")
        if members[0]["partition"] == "train":
            continue
        roles = {row["role"] for row in members}
        if roles == {"query_unknown"}:
            continue
        gallery = [row for row in members if row["role"] == "gallery"]
        query = [row for row in members if row["role"] == "query_known"]
        if roles != {"gallery", "query_known"} or len(gallery) != 1 or not query:
            raise V2DataError("Known ID needs exactly one gallery and known queries")
        if gallery[0]["view_group"] in {row["view_group"] for row in query}:
            raise V2DataError("Gallery/query reuse the same reviewed view")
    for members in by_group.values():
        if len({row["partition"] for row in members}) != 1:
            raise V2DataError("Source/physical/duplicate component crossed partitions")
        if members[0]["partition"] != "train":
            enrolled = {row["role"] != "query_unknown" for row in members}
            if len(enrolled) != 1:
                raise V2DataError("Unknown and enrolled IDs share a source component")
    counts = partition_counts(rows)
    expected = protocol.get("partition_counts")
    minimum_eval_ids = _integer(protocol.get("minimum_known_unknown_ids_per_eval_split", 1),
                                "minimum_known_unknown_ids_per_eval_split", minimum=1)
    if not isinstance(expected, dict) or set(expected) != set(PARTITIONS):
        raise V2DataError("Protocol must pin partition counts")
    for partition in PARTITIONS:
        entries = expected[partition]
        if not isinstance(entries, dict) or not {"ids", "images"} <= entries.keys():
            raise V2DataError("Protocol must pin ID and image counts")
        for key, value in entries.items():
            if key not in counts[partition] or _integer(value, key) != counts[partition][key]:
                raise V2DataError(f"Pinned partition count mismatch: {partition}/{key}")
        if partition != "train" and (counts[partition]["known_ids"] < minimum_eval_ids
                                      or counts[partition]["unknown_ids"] < minimum_eval_ids):
            raise V2DataError("Evaluation lacks the pinned minimum known/unknown proxy IDs")
    return {"partition_counts": counts, "images": len(rows), "ids": len(by_label),
            "uncertain_pair_count": len(uncertain), "new_test_inference_executed": False}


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


def pixel_sha256(image: Image.Image) -> str:
    if image.mode != "RGB":
        raise V2DataError("Representative pixel hash requires RGB")
    digest = hashlib.sha256(f"RGB:{image.width}:{image.height}:".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def read_v2_image(source_root: Path, row: Mapping, *,
                  approved_frame0_raw_sha256: Sequence[str] = ()) -> Image.Image:
    """Read and verify one representative image; never resize or write it."""
    path = _file(Path(source_root), row["relative_path"], image=True)
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise V2DataError("Unsupported v2 image extension")
    expected_raw = _digest(row["raw_sha256"], "raw_sha256")
    expected_pixel = _digest(row["pixel_sha256"], "pixel_sha256")
    if row["frame_policy"] == "frame0_approved" and expected_raw not in approved_frame0_raw_sha256:
        raise V2DataError("Frame0 read lacks a pinned historical approval")
    if path.stat().st_size != _integer(row["bytes"], "bytes", minimum=1) or sha256_file(path) != expected_raw:
        raise V2DataError(f"Source byte/hash mismatch: {row['relative_path']}")
    result = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                count = getattr(image, "n_frames", 1)
                if count != _integer(row["frame_count"], "frame_count", minimum=1):
                    raise V2DataError("Frame count changed")
                policy = row["frame_policy"]
                if policy == "single_frame":
                    if count != 1:
                        raise V2DataError("Multiframe image lacks frame0 approval")
                elif policy == "frame0_approved":
                    if image.format != "MPO":
                        raise V2DataError("Frame0 approval is scoped to historical MPO")
                else:
                    raise V2DataError("Unapproved representative-frame policy")
                allowed = {".jpg": {"JPEG", "MPO"}, ".jpeg": {"JPEG", "MPO"},
                           ".png": {"PNG"}, ".webp": {"WEBP"}, ".heic": {"HEIF", "HEIC"},
                           ".heif": {"HEIF", "HEIC"}, ".avif": {"AVIF"}}
                if image.format not in allowed[path.suffix.lower()]:
                    raise V2DataError("Image extension/format mismatch")
                if image.format == "MPO" and policy != "frame0_approved":
                    raise V2DataError("MPO requires existing frame0 approval")
                # Validate every original frame for corruption, return only the
                # pinned frame0. Never flatten or re-encode the source container.
                for index in range(count):
                    image.seek(index)
                    image.load()
                image.seek(0)
                result = _rgb(image)
        if pixel_sha256(result) != expected_pixel:
            raise V2DataError("Representative pixel hash mismatch")
        if sha256_file(path) != expected_raw:
            raise V2DataError("Source changed during image read")
        return result
    except Exception as exc:
        if result is not None:
            result.close()
        if isinstance(exc, V2DataError):
            raise
        raise V2DataError(f"Cannot decode verified v2 image {row['relative_path']}: {exc}") from exc


@dataclass(frozen=True)
class V2Dataset:
    """Metadata access returns copies; the lock remains the source of truth."""
    source_root: Path
    lock_sha256: str
    _rows: tuple[dict, ...]
    _protocol_json: str

    @property
    def rows(self) -> list[dict]:
        return [dict(row) for row in self._rows]

    @property
    def protocol(self) -> dict:
        return json.loads(self._protocol_json)

    def rows_for(self, *partitions: str) -> list[dict]:
        if not partitions or any(partition not in PARTITIONS for partition in partitions):
            raise V2DataError("Request explicit valid partitions")
        return [dict(row) for row in self._rows if row["partition"] in partitions]

    def relation(self, left: str, right: str) -> str:
        """ID policy; sample-level positives also require distinct views.

        Different proxy IDs are proxy negatives, not physical-distinct claims.
        An uncertain pair wins over the ordinary same/different-label rule.
        Use ``pair_relation`` for actual sample masks, including self/repeat views.
        """
        labels = {row["source_label"] for row in self._rows}
        if left not in labels or right not in labels:
            raise V2DataError("Relationship requested outside locked membership")
        pair = tuple(sorted((left, right)))
        if pair in _pairs(self.protocol, "uncertain_id_pairs"):
            return "masked"
        return "positive" if left == right else "negative"

    def pair_relation(self, left: Mapping, right: Mapping) -> str:
        """Return a loss-mask decision using only locked sample metadata."""
        if dict(left) not in self._rows or dict(right) not in self._rows:
            raise V2DataError("Sample relationship requested outside locked membership")
        if left["relative_path"] == right["relative_path"] or left["view_group"] == right["view_group"]:
            return "masked"
        return self.relation(left["source_label"], right["source_label"])

    def read(self, row: Mapping) -> Image.Image:
        if dict(row) not in self._rows:
            raise V2DataError("Image row is not part of this locked dataset")
        return read_v2_image(self.source_root, row,
                             approved_frame0_raw_sha256=self.protocol["approved_frame0_raw_sha256"])


def load_v2_dataset(bundle_dir: Path, source_root: Path, *, expected_lock_sha256: str,
                    repository_root: Path | None = None, verify_images: bool = True) -> V2Dataset:
    """Load a caller-pinned dataset lock, all evidence hashes, and all membership.

    ``verify_images=False`` skips only expensive byte/pixel readback. It does not
    bypass any label, membership, reservation, relationship, or lock check.
    """
    bundle_dir, source_root = Path(bundle_dir), Path(source_root)
    lock_path = _file(bundle_dir, "dataset-lock.json")
    expected_lock_sha256 = _digest(expected_lock_sha256, "dataset lock")
    if sha256_file(lock_path) != expected_lock_sha256:
        raise V2DataError("Dataset lock SHA-256 mismatch")
    try:
        lock = _json(lock_path.read_text(encoding="utf-8"))
        if (lock["schema_version"] != "carrier-v2-lock-v1"
                or lock["locked_before_model_selection"] is not True
                or lock["new_test_inference_executed"] is not False):
            raise V2DataError("Dataset is not a pre-model-selection v2 lock")
        files = lock["files"]
        if not isinstance(files, dict) or not files:
            raise V2DataError("Empty lock membership")
        manifest_name, protocol_name = lock["manifest_path"], lock["protocol_path"]
        if manifest_name not in files or protocol_name not in files or manifest_name == protocol_name:
            raise V2DataError("Manifest and protocol must be distinct pinned bundle files")
        for relative, digest in files.items():
            if relative == "dataset-lock.json" or sha256_file(_file(bundle_dir, relative)) != _digest(digest, relative):
                raise V2DataError(f"Bundle member hash mismatch: {relative}")
        external = lock.get("external_files", {})
        if not isinstance(external, dict) or (external and repository_root is None):
            raise V2DataError("Explicit repository_root required for external evidence")
        for relative, digest in external.items():
            if sha256_file(_file(Path(repository_root), relative)) != _digest(digest, relative):
                raise V2DataError(f"External evidence hash mismatch: {relative}")
        protocol = _json(_file(bundle_dir, protocol_name).read_text(encoding="utf-8"))
        with _file(bundle_dir, manifest_name).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise V2DataError("Missing or duplicate CSV headers")
            if not set(FIELDS) <= set(reader.fieldnames):
                raise V2DataError("Manifest lacks mandatory columns")
            rows = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise V2DataError("Malformed CSV record width")
        validate_records(rows, protocol)
        if verify_images:
            for row in rows:
                with read_v2_image(source_root, row,
                                   approved_frame0_raw_sha256=protocol["approved_frame0_raw_sha256"]):
                    pass
        # Input files changing midway must not result in a valid return value.
        if sha256_file(lock_path) != expected_lock_sha256:
            raise V2DataError("Dataset lock changed during verification")
        for relative, digest in files.items():
            if sha256_file(_file(bundle_dir, relative)) != digest:
                raise V2DataError("Bundle member changed during verification")
        for relative, digest in external.items():
            if sha256_file(_file(Path(repository_root), relative)) != digest:
                raise V2DataError("External evidence changed during verification")
    except (KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
        raise V2DataError(f"Invalid locked v2 dataset: {exc}") from exc
    return V2Dataset(source_root, expected_lock_sha256, tuple(dict(row) for row in rows),
                     json.dumps(protocol, ensure_ascii=False, sort_keys=True))
