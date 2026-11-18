"""Copy exact locked v2 bytes from local folders/ZIPs into a separate mirror.

Example: python scripts/restore_phase7_local.py --source-dir /path/to/photos
    --zip /path/to/originals.zip --receipt /path/to/new-receipt.json
Matching uses SHA-256, never decoded pixels, folder names, or visual similarity.
iCloud dataless files are skipped; this utility does not request hydration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dinov2-carrier-baseline"))
from v2_data import load_v2_dataset, sha256_file

PIN = "519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".avif"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, action="append", default=[])
    parser.add_argument("--zip", dest="archives", type=Path, action="append", default=[])
    parser.add_argument("--destination", type=Path, default=ROOT / "datasets/phase7-v2-source")
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError("Receipt already exists; choose a new output path")
    args.destination.mkdir(parents=True, exist_ok=True)
    dataset = load_v2_dataset(ROOT / "audits/2026-11-18/v2-finalization", args.destination,
                              expected_lock_sha256=PIN, repository_root=ROOT,
                              verify_images=False)
    rows = dataset.rows
    wanted = {r["raw_sha256"]: r for r in rows}
    sizes = {int(r["bytes"]) for r in rows}
    found, input_hashes = {}, {}
    dataless_skipped = 0
    for directory in args.source_dir:
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        if directory.resolve() == args.destination.resolve():
            raise ValueError("Input and destination must differ")
        for dirname, dirs, files in os.walk(directory):
            dirs[:] = [d for d in dirs if d not in {".git", ".venv", "__MACOSX"}]
            for name in files:
                path = Path(dirname) / name
                if path.is_symlink() or path.suffix.lower() not in EXTENSIONS:
                    continue
                stat = path.stat()
                if getattr(stat, "st_flags", 0) & 0x40000000:
                    dataless_skipped += 1
                    continue
                if stat.st_size not in sizes:
                    continue
                digest = sha256_file(path)
                if digest in wanted:
                    found.setdefault(digest, {"kind": "file", "path": str(path)})
                    input_hashes[str(path)] = digest
    for archive in args.archives:
        input_hashes[str(archive)] = sha256_file(archive)
        with zipfile.ZipFile(archive) as stream:
            for entry in stream.infolist():
                if entry.is_dir() or entry.file_size not in sizes:
                    continue
                digest = hashlib.sha256(stream.read(entry)).hexdigest()
                if digest in wanted:
                    found.setdefault(digest, {"kind": "zip", "path": str(archive),
                                               "member": entry.filename})
    receipts, missing = [], []
    for row in rows:
        path = args.destination / row["relative_path"]
        if path.exists():
            if sha256_file(path) != row["raw_sha256"]:
                raise ValueError("Existing destination mismatch")
            receipts.append(dict(relative_path=row["relative_path"], status="existing_verified"))
            continue
        source = found.get(row["raw_sha256"])
        if source is None:
            missing.append(row["relative_path"])
            continue
        if source["kind"] == "file":
            data = Path(source["path"]).read_bytes()
        else:
            with zipfile.ZipFile(source["path"]) as archive:
                data = archive.read(source["member"])
        if len(data) != int(row["bytes"]) or hashlib.sha256(data).hexdigest() != row["raw_sha256"]:
            raise ValueError("Input changed during copy")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
        if sha256_file(path) != row["raw_sha256"]:
            raise ValueError("Destination readback mismatch")
        receipts.append(dict(relative_path=row["relative_path"], partition=row["partition"],
                             raw_sha256=row["raw_sha256"], bytes=len(data),
                             source=source, status="copied_verified"))
    if any(sha256_file(Path(path)) != digest for path, digest in input_hashes.items()):
        raise ValueError("Input changed during restoration")
    result = {"dataset_lock_sha256": PIN, "raw_readback_verified_count": len(receipts),
              "missing_count": len(missing), "missing_relative_paths": missing,
              "dataless_skipped": dataless_skipped, "input_hashes": input_hashes,
              "input_bytes_unchanged": True, "files": receipts,
              "representative_pixel_verification": "run_the_pinned_v2_loader_after_restore",
              "test_model_inference_executed": False}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    with args.receipt.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"raw_readback_verified_count": len(receipts), "missing_count": len(missing)}))


if __name__ == "__main__":
    main()
