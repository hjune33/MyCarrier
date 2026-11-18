"""Materialize connector-issued raw files against the immutable v2 manifest.

The short-lived transfer manifest contains authenticated URLs and must stay in
a private temporary directory. Receipts deliberately omit every transfer URL.
No Drive write, image transformation, or model inference is performed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dinov2-carrier-baseline"))
from v2_data import load_v2_dataset, sha256_file

PIN = "519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer-manifest", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    source = ROOT / "datasets/phase7-v2-source"
    dataset = load_v2_dataset(ROOT / "audits/2026-11-18/v2-finalization", source,
                              expected_lock_sha256=PIN, repository_root=ROOT,
                              verify_images=False)
    rows = {r["relative_path"]: r for r in dataset.rows}
    drive = json.loads((ROOT / "audits/2026-11-18/drive-files.json").read_text())
    drive_rows = {r["relative_path"]: r for r in drive["files"]}
    items = json.loads(args.transfer_manifest.read_text())
    if len({i["relative_path"] for i in items}) != len(items):
        raise ValueError("Duplicate transfer target")

    def restore(item):
        row = rows[item["relative_path"]]
        metadata = drive_rows[row["relative_path"]]
        if item["drive_id"] != metadata["id"]:
            raise ValueError("Drive ID disagrees with pinned metadata")
        destination = source / row["relative_path"]
        receipt = {k: row[k] for k in ("relative_path", "partition", "raw_sha256", "bytes")}
        receipt.update(drive_id=item["drive_id"], provider_md5="not_returned",
                       provider_mime_type=metadata["mime_type"],
                       parent_id=metadata["parent_id"])
        if destination.exists():
            if sha256_file(destination) != row["raw_sha256"]:
                raise ValueError("Existing destination hash mismatch")
            return dict(receipt, status="existing_verified")
        for attempt in range(3):
            try:
                with urlopen(item["download_url"], timeout=90) as response:
                    data = response.read(int(row["bytes"]) + 1)
                if len(data) != int(row["bytes"]) or hashlib.sha256(data).hexdigest() != row["raw_sha256"]:
                    raise ValueError("Downloaded size or SHA mismatch")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as stream:
                    stream.write(data)
                if sha256_file(destination) != row["raw_sha256"]:
                    raise ValueError("Downloaded file readback mismatch")
                return dict(receipt, status="downloaded_verified")
            except Exception as exc:
                # Exception strings can include authenticated URLs. Keep only
                # the exception class in permanent receipts and stdout.
                if attempt == 2:
                    return dict(receipt, status="failed", error_type=type(exc).__name__)
                time.sleep(attempt + 1)

    started = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(restore, items))
        result = {"dataset_lock_sha256": PIN, "transfer_count": len(items),
                  "elapsed_seconds": time.monotonic() - started,
                  "failed_count": sum(x["status"] == "failed" for x in results),
                  "raw_byte_preservation": True, "test_model_inference_executed": False,
                  "files": results}
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("x") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        print(json.dumps({k: v for k, v in result.items() if k != "files"}))
        return bool(result["failed_count"])
    finally:
        args.transfer_manifest.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
