#!/usr/bin/env python3
"""Package a locked candidate; verify bytes fetched back from external storage.

Uploading/downloading is deliberately performed by the authenticated storage
connector. A local ZIP alone never establishes an external backup.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    with Path(path).open("x", encoding="utf-8") as out:
        out.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare(args):
    repo = args.repo.resolve()
    selected = args.selected.resolve()
    lock_path = repo / "experiments/phase4-head-2026-11-05/test-candidate-lock.json"
    lock = json.loads(lock_path.read_text())
    files = {"selected/" + name: selected / name for name in
             ("head.safetensors", "config.json", "threshold.json")}
    files.update({"test-candidate-lock.json": lock_path,
                  "baseline/threshold.json": args.baseline / "threshold.json"})
    for name, key in (("head.safetensors", "head_weights_sha256"),
                      ("config.json", "head_config_sha256"),
                      ("threshold.json", "threshold_sha256")):
        if sha(files["selected/" + name].read_bytes()) != lock[key]:
            raise ValueError("Locked candidate mismatch: " + name)
    blobs = {name: path.read_bytes() for name, path in files.items()}
    hashes = {name: sha(data) for name, data in blobs.items()}
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive, "x", zipfile.ZIP_DEFLATED) as archive:
        for name, data in blobs.items():
            archive.writestr(name, data)
        archive.writestr("SHA256.json", json.dumps(hashes, sort_keys=True, indent=2) + "\n")
    with zipfile.ZipFile(args.archive) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC failure")
        assert all(sha(archive.read(name)) == digest for name, digest in hashes.items())
    result = {"schema": "carrier-candidate-backup-package-v1", "archive": str(args.archive.resolve()),
              "archive_sha256": sha(args.archive.read_bytes()), "bytes": args.archive.stat().st_size,
              "file_count": len(hashes), "verified_files": hashes,
              "external_backup_verified": False}
    dump(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "verified_files"}))


def verify(args):
    package = json.loads(args.package.read_text())
    digest = sha(args.readback.read_bytes())
    if digest != package["archive_sha256"]:
        raise ValueError("External readback ZIP SHA mismatch")
    with zipfile.ZipFile(args.readback) as archive:
        if archive.testzip() is not None:
            raise ValueError("External readback CRC failure")
        hashes = json.loads(archive.read("SHA256.json"))
        if hashes != package["verified_files"]:
            raise ValueError("External file manifest mismatch")
        if set(archive.namelist()) != set(hashes) | {"SHA256.json"}:
            raise ValueError("Unexpected archive entries")
        for name, expected in hashes.items():
            if sha(archive.read(name)) != expected:
                raise ValueError("External entry SHA mismatch: " + name)
    result = {"schema": "carrier-external-backup-verification-v1",
              "external_backup_verified": True, "external_file_id": args.external_file_id,
              "location": args.location, "archive_sha256": digest, "readback_sha256": digest,
              "readback_local_path": str(args.readback.resolve()),
              "verified_files": hashes, "verified_file_count": len(hashes),
              "all_entries_sha256_verified": True, "archive_crc_verified": True}
    dump(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "verified_files"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    for name in ("repo", "selected", "baseline", "archive", "output"):
        prepare_parser.add_argument("--" + name, type=Path, required=True)
    prepare_parser.set_defaults(function=prepare)
    verify_parser = commands.add_parser("verify")
    for name in ("package", "readback", "output"):
        verify_parser.add_argument("--" + name, type=Path, required=True)
    verify_parser.add_argument("--external-file-id", required=True)
    verify_parser.add_argument("--location", required=True)
    verify_parser.set_defaults(function=verify)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
