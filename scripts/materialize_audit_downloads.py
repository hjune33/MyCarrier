#!/usr/bin/env python3
"""Verify authenticated Drive downloads into a new, read-only audit mirror.

This creates no model inputs, labels, training split, or model inference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "receipt", "data-root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root.absolute()
    if root.resolve() != root or root.is_symlink():
        raise ValueError("Audit mirror must not use symlink paths")
    if args.output.exists():
        raise ValueError("Verification receipt already exists")
    manifest = json.loads(args.manifest.read_text())
    indexed = {row["id"]: row for row in manifest["files"]}
    receipts = json.loads(args.receipt.read_text())
    verified = []
    for transfer in receipts:
        row = indexed[transfer["id"]]
        relative = PurePosixPath(row["relative_path"])
        if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative):
            raise ValueError("Invalid manifest path")
        target = root / str(relative)
        source = Path(transfer["workspace_path"])
        if not source.is_file() or source.is_symlink():
            raise ValueError("Downloaded source is missing or a symlink")
        actual = digest(source)
        if source.stat().st_size != row["bytes"]:
            raise ValueError("Drive metadata size mismatch: " + row["id"])
        expected = row.get("expected_historical_sha256")
        if expected and expected != actual:
            raise ValueError("Historical image SHA-256 mismatch: " + row["id"])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.resolve() != target or any(p.is_symlink() for p in target.parents):
            raise ValueError("Mirror path contains symlink")
        if target.exists():
            if not target.is_file() or digest(target) != actual:
                raise ValueError("Existing mirror file differs; refusing overwrite")
        else:
            fd, temp = tempfile.mkstemp(prefix=".audit-download-", dir=target.parent)
            try:
                with os.fdopen(fd, "wb") as out, source.open("rb") as src:
                    shutil.copyfileobj(src, out)
                    out.flush()
                    os.fsync(out.fileno())
                if digest(Path(temp)) != actual:
                    raise ValueError("Copy SHA mismatch")
                os.chmod(temp, 0o444)
                os.link(temp, target)
            finally:
                Path(temp).unlink(missing_ok=True)
        verified.append({"drive_file_id": row["id"], "relative_path": str(relative),
                         "bytes": row["bytes"], "sha256": actual,
                         "historical_sha_verified": bool(expected)})
    result = {"schema": "carrier-audit-download-readback-v1", "file_count": len(verified),
              "data_root": str(root), "files": verified}
    with args.output.open("x", encoding="utf-8") as out:
        out.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"verified": len(verified), "historical": sum(x["historical_sha_verified"] for x in verified)}))


if __name__ == "__main__":
    main()
