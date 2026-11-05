#!/usr/bin/env python3
"""Verify restored source bytes and checkpoint recovery evidence without inventing labels."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import zipfile

PINNED_PHASE2 = {
    "protocol.json": "51cd60d0ba57138054597724b8d54351c5e77934f96e43a4c16dfa6bfba052fd",
    "training_contract.json": "98fe138351303fd752d9b31ccbf142a5e6933e252c54d333036b45ffeeb77a7f",
    "review_inventory.csv": "fe9aa83af3aecfe08a5c90dfcc9f94a6993899aedcbb73158b0da4614fe56a21",
}
PINNED_SOURCE_MANIFEST_SHA256 = "32ff7097fb7f22c17d4c3558d9b5a5751f766b05ecf0c13d8ce5ab9b6d13e89e"
PINNED_PHASE1_INVENTORY_SHA256 = "e2ffe6364aa7d4c43fe60de79591ca440388d2b745c271d19041d69c2bcecda7"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".mpo", ".bmp", ".tif", ".tiff"}
LARGE_SUFFIXES = IMAGE_SUFFIXES | {".mp4", ".mov", ".avi", ".mkv", ".safetensors", ".pt", ".pth", ".bin", ".npz", ".npy", ".zip", ".tar", ".gz"}


class RecoveryError(ValueError):
    pass


def hashes(path: Path) -> dict:
    sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    count = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            sha.update(chunk)
            md5.update(chunk)
            count += len(chunk)
    return {"size": count, "sha256": sha.hexdigest(), "md5Checksum": md5.hexdigest()}


def safe_relative(value: str) -> Path:
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in value)):
        raise RecoveryError("Invalid relative path")
    pure = PurePosixPath(value)
    if pure.is_absolute() or any(p in {"", ".", ".."} for p in value.split("/")):
        raise RecoveryError("Relative paths must not escape their data root")
    return Path(*pure.parts)


def clean_target(root: Path, relative: Path) -> Path:
    if any(p.is_symlink() for p in (root, *root.parents)):
        raise RecoveryError("Data root cannot be a symlink")
    target = root / relative
    cursor = root
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise RecoveryError(f"Symlink target is not permitted: {relative}")
    if not target.resolve().is_relative_to(root.resolve()):
        raise RecoveryError("Target escapes data root")
    return target


def load_plan(path: Path) -> list[dict]:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise RecoveryError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    document = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(document, (list, dict)):
        raise RecoveryError("Plan must be a JSON object or list")
    entries = document if isinstance(document, list) else document.get("entries", [])
    if not isinstance(entries, list) or not entries:
        raise RecoveryError("Plan must contain a nonempty entries list")
    seen_paths, seen_ids = set(), set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise RecoveryError("Each staging plan entry must be an object")
        relative = safe_relative(entry["relative_path"])
        key = relative.as_posix().casefold()
        if key in seen_paths:
            raise RecoveryError(f"Duplicate target: {relative}")
        seen_paths.add(key)
        drive_id = entry.get("drive_id")
        if not isinstance(drive_id, str) or not drive_id or drive_id in seen_ids:
            raise RecoveryError("Missing or duplicate Drive ID")
        seen_ids.add(drive_id)
        size = entry.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise RecoveryError("Size must be a nonnegative integer from Drive metadata")
        if not entry.get("md5Checksum") and not entry.get("sha256"):
            raise RecoveryError("An expected staging SHA-256 or provider MD5 is required")
        if entry.get("md5Checksum") and not re.fullmatch(r"[0-9a-fA-F]{32}", entry["md5Checksum"]):
            raise RecoveryError("Invalid MD5 checksum")
        if entry.get("sha256") and not re.fullmatch(r"[0-9a-fA-F]{64}", entry["sha256"]):
            raise RecoveryError("Invalid expected SHA-256")
        if relative.suffix.lower() not in IMAGE_SUFFIXES or len(relative.parts) < 2:
            raise RecoveryError("Source plan must contain images beneath their original ID folders")
    for name in seen_paths:
        if any(parent.as_posix() in seen_paths for parent in PurePosixPath(name).parents):
            raise RecoveryError("Target file/directory prefix collision")
    return entries


def verify_expected(path: Path, entry: dict) -> dict:
    if not path.is_file() or any(p.is_symlink() for p in (path, *path.parents)):
        raise RecoveryError(f"Source image is absent or a symlink: {path}")
    actual = hashes(path)
    for key in ("size", "md5Checksum", "sha256"):
        if key in entry and str(actual[key]).lower() != str(entry[key]).lower():
            raise RecoveryError(f"{key} mismatch: {entry['relative_path']}")
    return actual


def prepare_plan(downloads_path: Path, source_manifest: Path | None = None,
                 expected_manifest_sha256: str = PINNED_SOURCE_MANIFEST_SHA256) -> dict:
    """Bind staged bytes to Drive IDs and an authenticated original naming map."""
    document = json.loads(downloads_path.read_text())
    rows = document.get("files", document.get("entries", [])) if isinstance(document, dict) else document
    if not isinstance(rows, list) or not rows:
        raise RecoveryError("Raw downloads must contain a nonempty files/entries list")
    originals = None
    actual_manifest_sha = None
    if source_manifest is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", expected_manifest_sha256):
            raise RecoveryError("A trusted source-manifest SHA-256 is required")
        actual_manifest_sha = hashes(source_manifest)["sha256"]
        if actual_manifest_sha != expected_manifest_sha256:
            raise RecoveryError("Original source-manifest SHA-256 mismatch")
        original_rows = json.loads(source_manifest.read_text())["files"]
        originals = {}
        for row in original_rows:
            if row["id"] in originals:
                raise RecoveryError("Original manifest has duplicate Drive IDs")
            safe_relative(row["relative_path"])
            originals[row["id"]] = row
    entries, seen_ids, seen_paths = [], set(), set()
    for row in rows:
        drive_id = row.get("drive_id")
        if not isinstance(drive_id, str) or not drive_id or drive_id in seen_ids:
            raise RecoveryError("Missing or duplicate downloaded Drive ID")
        seen_ids.add(drive_id)
        metadata = row.get("metadata", row)
        metadata = metadata.get("file", metadata)
        if metadata.get("id", metadata.get("drive_id")) != drive_id:
            raise RecoveryError("Downloaded Drive ID differs from metadata")
        original_name = row["original_name"]
        if metadata.get("name", metadata.get("title", metadata.get("original_name"))) != original_name:
            raise RecoveryError("Downloaded original name differs from metadata")
        size = row["size"]
        if type(size) is not int or size < 0 or int(metadata["size"]) != size or row["downloaded_bytes"] != size:
            raise RecoveryError("Downloaded byte count differs from Drive metadata")
        source_relative = row.get("source_relative_path") or row.get("relative_path")
        if originals is not None:
            original = originals.get(drive_id)
            if original is None or original["name"] != original_name or original["bytes"] != size:
                raise RecoveryError("Download differs from the authenticated original Drive record")
            relative = safe_relative(original["relative_path"])
            if source_relative and safe_relative(source_relative).parent != relative.parent:
                raise RecoveryError("Download ID/session membership differs from the original manifest")
        else:
            if not row.get("relative_path"):
                raise RecoveryError("Missing exact alias mapping for a collided source name")
            relative = safe_relative(row["relative_path"])
        if len(relative.parts) != 3 or relative.suffix.lower() not in IMAGE_SUFFIXES:
            raise RecoveryError("Source must retain original ID/session/image structure")
        key = relative.as_posix().casefold()
        if key in seen_paths:
            raise RecoveryError("Duplicate source path requires an authenticated explicit naming map")
        seen_paths.add(key)
        source = Path(row["workspace_path"])
        if not source.is_file() or any(p.is_symlink() for p in (source, *source.parents)):
            raise RecoveryError("Staged source must be a local regular file")
        digests = hashes(source)
        if digests["size"] != size:
            raise RecoveryError("Staged file has changed size")
        if row.get("sha256") and digests["sha256"] != row["sha256"]:
            raise RecoveryError("Persisted local SHA-256 no longer matches staged bytes")
        entries.append({"relative_path": relative.as_posix(), "workspace_path": str(source.resolve()),
                        "drive_id": drive_id, "original_name": original_name, "size": size,
                        "sha256": digests["sha256"], "checksum_provenance": "local_download"})
    if originals is not None and set(originals) != seen_ids:
        raise RecoveryError("Downloaded Drive membership differs from the entire original manifest")
    return {"schema": "mycarrier-staging-plan-v1", "entries": entries,
            "raw_downloads_sha256": hashes(downloads_path)["sha256"],
            "source_manifest_sha256": actual_manifest_sha,
            "original_naming_and_id_size_mapping_authenticated": originals is not None,
            "historical_phase1_byte_identity_verified": False,
            "checksum_provenance": "local_download", "provider_checksums_verified": False}


def write_new_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def verify_historical_inventory(path: Path, expected_sha256: str, files: list[dict]) -> dict:
    """Authenticate old CSV bytes, then compare all current original byte hashes."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise RecoveryError("A trusted historical inventory SHA-256 is required")
    if not path.is_file() or any(p.is_symlink() for p in (path, *path.parents)):
        raise RecoveryError("Historical inventory must be a local regular file")
    actual_sha256 = hashes(path)["sha256"]
    if actual_sha256 != expected_sha256:
        raise RecoveryError("Historical inventory CSV SHA-256 mismatch")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not {"relative_path", "bytes", "sha256"}.issubset(fields):
            raise RecoveryError("Historical inventory has invalid or duplicate CSV columns")
        historical = {}
        for row in reader:
            relative = safe_relative(row["relative_path"]).as_posix()
            if None in row or relative in historical:
                raise RecoveryError("Historical inventory has duplicate or malformed source membership")
            if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
                raise RecoveryError("Historical inventory has an invalid source SHA-256")
            try:
                size = int(row["bytes"])
            except (TypeError, ValueError) as error:
                raise RecoveryError("Historical inventory has an invalid source size") from error
            if size < 0:
                raise RecoveryError("Historical inventory has a negative source size")
            historical[relative] = {"size":size,"sha256":row["sha256"]}
    current = {row["relative_path"]: row for row in files}
    if len(current) != len(files) or set(current) != set(historical):
        raise RecoveryError("Current originals differ from exact historical inventory membership")
    for relative, expected in historical.items():
        if any(current[relative][key] != expected[key] for key in ("size", "sha256")):
            raise RecoveryError("Historical source byte/size mismatch: " + relative)
    return {"historical_phase1_byte_identity_verified": True,
            "historical_inventory_path": str(path.resolve()),
            "historical_inventory_sha256": actual_sha256,
            "historical_source_files_verified": len(files),
            "historical_verification_scope": "exact_path_membership_size_and_raw_sha256_all_files"}


def inventory(data_root: Path, entries: list[dict] | None = None, expected_count: int = 850,
              expected_ids: int | None = None, historical_inventory: Path | None = None,
              historical_inventory_sha256: str = PINNED_PHASE1_INVENTORY_SHA256) -> dict:
    if any(p.is_symlink() for p in (data_root, *data_root.parents)) or not data_root.is_dir():
        raise RecoveryError("Original data root must exist and must not be a symlink")
    planned = {e["relative_path"]: e for e in entries or []}
    files = []
    for path in sorted(data_root.rglob("*")):
        if path.is_symlink():
            raise RecoveryError("Symlinks are not permitted in the original data tree")
        if not path.is_file():
            continue
        relative = path.relative_to(data_root).as_posix()
        safe_relative(relative)
        if path.suffix.lower() not in IMAGE_SUFFIXES or len(Path(relative).parts) < 2:
            raise RecoveryError(f"Unexpected file in original image tree: {relative}")
        if entries is not None and relative not in planned:
            raise RecoveryError(f"Unplanned existing image: {relative}")
        metadata = verify_expected(path, planned[relative]) if relative in planned else hashes(path)
        files.append({"relative_path": relative, "id_folder": Path(relative).parts[0],
                      "drive_id": planned.get(relative, {}).get("drive_id"),
                      "checksum_provenance": planned.get(relative, {}).get("checksum_provenance", "unspecified"),
                      **metadata})
    ids = Counter(row["id_folder"] for row in files)
    if len(files) != expected_count:
        raise RecoveryError(f"Expected {expected_count} original files; observed {len(files)}")
    if entries is not None and set(planned) != {row["relative_path"] for row in files}:
        raise RecoveryError("Original tree does not match the entire staging plan")
    if expected_ids is not None and len(ids) != expected_ids:
        raise RecoveryError(f"Expected {expected_ids} original ID folders; observed {len(ids)}")
    result = {"schema": "mycarrier-source-restoration-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "data_root": str(data_root.resolve()), "file_count": len(files), "id_count": len(ids),
            "format_counts": dict(Counter(Path(row["relative_path"]).suffix.lower() for row in files)),
            "id_counts": dict(ids), "staging_plan_integrity_verified": entries is not None,
            "provider_checksums_verified": bool(entries) and all(
                entry.get("checksum_provenance") == "drive_metadata" and entry.get("md5Checksum")
                for entry in entries),
            "historical_phase1_byte_identity_verified": False, "image_decoding_performed": False,
            "files": files}
    if historical_inventory is not None:
        result.update(verify_historical_inventory(historical_inventory, historical_inventory_sha256, files))
    return result


def restore(plan_path: Path, data_root: Path, expected_count: int = 850,
            expected_ids: int | None = None, read_only: bool = True,
            historical_inventory: Path | None = None,
            historical_inventory_sha256: str = PINNED_PHASE1_INVENTORY_SHA256) -> dict:
    entries = load_plan(plan_path)
    if len(entries) != expected_count:
        raise RecoveryError(f"Plan contains {len(entries)} images; expected {expected_count}")
    # Validate all destinations before any copy. No relabeling, cropping or decoding occurs.
    targets = [(entry, clean_target(data_root, safe_relative(entry["relative_path"]))) for entry in entries]
    copied, resumed = 0, 0
    for entry, target in targets:
        if target.exists():
            verify_expected(target, entry)
            resumed += 1
            continue
        source = Path(entry["workspace_path"])
        verify_expected(source, entry)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".restore-", dir=target.parent)
        temporary = Path(temporary)
        try:
            with os.fdopen(fd, "wb") as output, source.open("rb") as input_file:
                while chunk := input_file.read(1024 * 1024):
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            verify_expected(temporary, entry)
            if read_only:
                temporary.chmod(0o444)
            # link is exclusive: even a concurrent writer cannot be overwritten.
            os.link(temporary, target)
            copied += 1
        finally:
            temporary.unlink(missing_ok=True)
    result = inventory(data_root, entries, expected_count, expected_ids,
                       historical_inventory, historical_inventory_sha256)
    result.update(copied=copied, resumed_verified=resumed, staging_plan_sha256=hashes(plan_path)["sha256"])
    result["new_files_read_only"] = read_only
    return result


def verify_phase2(phase2_dir: Path, data_root: Path, baseline_dir: Path) -> dict:
    result = {"schema": "mycarrier-phase2-recovery-gate-v1", "phase3_ready": False,
              "historical_hashes_verified": False, "test_evaluated": False,
              "head_training_executed": False, "blockers": [], "sha256": {}}
    for filename, expected in PINNED_PHASE2.items():
        path = phase2_dir / filename
        if not path.is_file() or path.is_symlink():
            result["blockers"].append(f"Missing original Phase 2 file: {filename}")
            continue
        actual = hashes(path)["sha256"]
        result["sha256"][filename] = actual
        if actual != expected:
            result["blockers"].append(f"Historical SHA-256 mismatch: {filename}")
    if result["blockers"]:
        return result
    result["historical_hashes_verified"] = True
    loader_path = baseline_dir / "baseline_data.py"
    if not loader_path.is_file():
        result["blockers"].append("Original baseline_data.py contract validator is missing; do not replace it with count checks")
        return result
    try:
        sys.path.insert(0, str(baseline_dir.resolve()))
        spec = importlib.util.spec_from_file_location("recovered_baseline_data", loader_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        dataset = module.load_phase2_dataset(phase2_dir, data_root)
        rows = dataset.rows_for("train", "validation")
        counts = Counter(row["split"] for row in rows)
        if counts != {"train": 378, "validation": 119}:
            raise RecoveryError("Original loader returned unexpected model-input split counts")
        if dataset.protocol_sha256 != PINNED_PHASE2["protocol.json"]:
            raise RecoveryError("Original loader protocol identity mismatch")
        result.update(phase3_ready=True, contract_and_source_validation="original_loader_passed",
                      input_counts=dict(counts), selected_images=len(rows), selected_test_images=0,
                      validator_sha256=hashes(loader_path)["sha256"])
    except Exception as error:
        result["blockers"].append(f"Original contract validator failed ({type(error).__name__}): {str(error)[:300]}")
    finally:
        sys.path.pop(0)
    return result


def sensitive(path: Path) -> bool:
    return any(p in {".git", ".aws", ".ssh", ".codex", ".agents", "secrets", "node_modules", ".venv", "__pycache__"}
               or p.startswith((".env", "credentials", "secrets")) or p in {".netrc", "token.json", "auth.json", "service-account.json"}
               for p in path.parts) or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}


def backup(repo_root: Path, includes: list[Path], output: Path, include_raw_model: bool = False) -> dict:
    if output.exists() or output.with_suffix(output.suffix + ".sha256").exists():
        raise RecoveryError("Refusing to overwrite a checkpoint")
    roots = [(repo_root, "repository"), *((root, f"external/{i:02d}_{root.name}") for i, root in enumerate(includes, 1))]
    members = []
    for root, prefix in roots:
        if not root.exists() or root.is_symlink() or sensitive(root):
            raise RecoveryError(f"Missing or symlink backup source: {root}")
        if output.resolve().is_relative_to(root.resolve()):
            raise RecoveryError("Checkpoint must be outside all archived source roots")
        candidates = []
        if root.is_dir():
            for directory, dirs, names in os.walk(root, followlinks=False):
                dirs[:] = [name for name in dirs if not sensitive(Path(name)) and not (Path(directory) / name).is_symlink()]
                candidates.extend(Path(directory) / name for name in sorted(names))
        else:
            candidates = [root]
        # Contract-bound relation/index arrays are metadata, unlike CLS caches.
        # Preserve the known relation array even in a partial recovery where the
        # rest of its contract is absent; that does not establish Phase 2 readiness.
        contract_arrays = {}
        for candidate in candidates:
            relative = candidate.relative_to(root) if root.is_dir() else Path(candidate.name)
            if candidate.name != "training_contract.json" or sensitive(relative):
                continue
            contract = json.loads(candidate.read_text())
            for name, expected in contract.get("files", {}).items():
                if Path(name).suffix.lower() not in {".npy", ".npz"}:
                    continue
                array = candidate.parent / safe_relative(name)
                if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                    raise RecoveryError("Invalid metadata-array contract digest")
                contract_arrays[array.resolve()] = expected
        for path in candidates:
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(root) if root.is_dir() else Path(path.name)
            if sensitive(relative):
                continue
            is_result = "outputs" in relative.parts or "reports" in relative.parts
            is_metadata_array = path.name == "train_relations.npz" or path.resolve() in contract_arrays
            if is_metadata_array and path.stat().st_size > 16 * 1024 * 1024:
                raise RecoveryError("Contract metadata array exceeds the bounded metadata backup size")
            if not include_raw_model and path.suffix.lower() in LARGE_SUFFIXES and not is_metadata_array and not (is_result and path.suffix.lower() in IMAGE_SUFFIXES):
                continue
            digest = hashes(path)
            if path.resolve() in contract_arrays and digest["sha256"] != contract_arrays[path.resolve()]:
                raise RecoveryError("Metadata array differs from its training contract")
            members.append((path, f"{prefix}/{relative.as_posix()}", digest))
    record = {"schema": "mycarrier-checkpoint-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "external_backup_verified": False, "raw_or_model_inclusion_requested": include_raw_model,
              "roots": [{"source": str(root.resolve()), "archive_prefix": prefix} for root, prefix in roots],
              "members": [{"path": name, **digest} for _, name, digest in members]}
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".checkpoint-", dir=output.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path, name, _ in members:
                archive.write(path, name)
            archive.writestr("BACKUP_MANIFEST.json", json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise RecoveryError("Checkpoint CRC verification failed")
            for _, name, digest in members:
                with archive.open(name) as source:
                    sha = hashlib.sha256()
                    while chunk := source.read(1024 * 1024):
                        sha.update(chunk)
                if sha.hexdigest() != digest["sha256"]:
                    raise RecoveryError("Source changed while building checkpoint")
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    digest = hashes(output)
    with output.with_suffix(output.suffix + ".sha256").open("x") as stream:
        stream.write(f"{digest['sha256']}  {output.name}\n")
    return {"archive": str(output.resolve()), "member_count": len(members) + 1, **digest,
            "crc_and_member_sha256_verified": True, "external_backup_verified": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("prepare-plan")
    command.add_argument("--downloads", type=Path, required=True)
    command.add_argument("--source-manifest", type=Path)
    command.add_argument("--expected-manifest-sha256", default=PINNED_SOURCE_MANIFEST_SHA256)
    command.add_argument("--report", type=Path, required=True, help="Exclusive output staging plan")
    for name in ("restore", "inventory"):
        command = sub.add_parser(name)
        command.add_argument("--data-root", type=Path, default=Path("/workspace/datasets/carrier-source"))
        command.add_argument("--plan", type=Path, required=name == "restore")
        command.add_argument("--expected-count", type=int, default=850)
        command.add_argument("--expected-ids", type=int)
        command.add_argument("--historical-inventory", type=Path,
                             help="Authenticate every current source against the exact historical Phase 1 CSV")
        command.add_argument("--historical-inventory-sha256", default=PINNED_PHASE1_INVENTORY_SHA256)
        command.add_argument("--report", type=Path, required=True)
        if name == "restore":
            command.add_argument("--writable", action="store_true", help="Keep newly copied files writable instead of mode 0444")
    command = sub.add_parser("verify-phase2")
    command.add_argument("--phase2-dir", type=Path, required=True)
    command.add_argument("--data-root", type=Path, default=Path("/workspace/datasets/carrier-source"))
    command.add_argument("--baseline-dir", type=Path, default=Path(__file__).resolve().parents[1] / "dinov2-carrier-baseline")
    command.add_argument("--report", type=Path, required=True)
    command = sub.add_parser("backup")
    command.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    command.add_argument("--include", type=Path, action="append", default=[])
    command.add_argument("--include-raw-model", action="store_true")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.report.exists():
            raise RecoveryError("Refusing to overwrite a recovery report")
        if args.command in {"restore", "inventory"} and args.report.resolve().is_relative_to(args.data_root.resolve()):
            raise RecoveryError("Recovery reports belong outside the immutable original image tree")
        if args.command == "prepare-plan":
            result = prepare_plan(args.downloads, args.source_manifest, args.expected_manifest_sha256)
        elif args.command == "restore":
            result = restore(args.plan, args.data_root, args.expected_count, args.expected_ids, not args.writable,
                             args.historical_inventory, args.historical_inventory_sha256)
        elif args.command == "inventory":
            result = inventory(args.data_root, load_plan(args.plan) if args.plan else None, args.expected_count, args.expected_ids,
                               args.historical_inventory, args.historical_inventory_sha256)
        elif args.command == "verify-phase2":
            result = verify_phase2(args.phase2_dir, args.data_root, args.baseline_dir)
        else:
            result = backup(args.repo_root, args.include, args.output, args.include_raw_model)
        write_new_json(args.report, result)
        print(json.dumps({"report": str(args.report), "status": "blocked" if result.get("blockers") else "verified",
                          **{k: result[k] for k in ("file_count", "id_count", "phase3_ready", "archive") if k in result}}))
        return 2 if result.get("blockers") else 0
    except (RecoveryError, OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        print(f"Recovery stopped: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
