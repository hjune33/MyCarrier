#!/usr/bin/env python3
"""Audit a real ID/sessionXX image dataset without changing source files."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from audit_core import AuditError, run_audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("CARRIER_DATA_ROOT"))
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory outside source dataset")
    parser.add_argument("--source-manifest", type=Path, help="Downloaded Drive file-ID/path/size mapping JSON")
    parser.add_argument("--decisions", type=Path, help="Manual decisions bound to relative_path and SHA-256")
    parser.add_argument("--expected-ids", type=int, default=174, help="0 disables count/reference-ID check (fixtures only)")
    parser.add_argument("--expected-images", type=int, default=850, help="0 disables image count check (fixtures only)")
    parser.add_argument("--phash-distance", type=int, default=6)
    parser.add_argument("--no-contact-sheets", action="store_true", help="Skip visual artifacts; record this explicitly")
    args = parser.parse_args(argv)
    if args.data_root is None:
        parser.error("Set --data-root or CARRIER_DATA_ROOT to the existing parent of C01/...; no path is assumed")
    try:
        summary = run_audit(args.data_root, args.output_dir, expected_ids=args.expected_ids,
                            expected_images=args.expected_images, source_manifest=args.source_manifest,
                            decisions=args.decisions, phash_distance=args.phash_distance,
                            contacts=not args.no_contact_sheets)
    except (AuditError, OSError) as error:
        print(f"Audit failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps({key: summary[key] for key in ("id_count", "image_count", "decoded_ok", "decision_counts",
          "integrity_passed", "source_unchanged", "next_stage_ready", "output_dir")}, ensure_ascii=False, indent=2))
    return summary["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
