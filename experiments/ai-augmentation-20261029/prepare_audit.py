#!/usr/bin/env python3
"""Rebuild a BLOCKED restore manifest from immutable historical Git records.

No images, embeddings, scores, identities or independent captures are invented.
Fetch the two branches documented in REPORT.md before running on a fresh clone.
"""
import argparse
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AI_REF = "2b300952fa74d6a78505c7298cd818ccd59cab64"
STUDY_REF = "3ec1893791f9fbcebf57c6b057d1987ea7db3932"
AI_DIR = "experiments/ai-regeneration-20261022/"


def git_read(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=REPO)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Use a new output directory")
    args.output_dir.mkdir(parents=True)
    paths = {"sources": (AI_REF, AI_DIR + "source-manifest.csv"),
             "selection": (AI_REF, AI_DIR + "selection.json"),
             "receipts": (AI_REF, AI_DIR + "generation-receipts.json"),
             "archival_queries": (STUDY_REF, "finetuning-study/evidence/archival-query.json")}
    raw = {key: git_read(*value) for key, value in paths.items()}
    sources = list(csv.DictReader(io.StringIO(raw["sources"].decode())))
    selection = {r["selection_id"]: r for r in json.loads(raw["selection"])["records"]}
    receipts = json.loads(raw["receipts"])
    queries = json.loads(raw["archival_queries"])
    rows = []
    for source in sources:
        sid = source["source_id"]
        rows.append(dict(image_id=sid, carrier_id=source["group_id"], role="gallery", kind="real",
                         path=f"real/{sid}.png", sha256=source["reference_crop_sha256"],
                         identity_verified=source["physical_identity_confirmed"] == "True",
                         capture_id="unverified", source_id=source["drive_id"],
                         drive_url=source["drive_url"], restore_from=selection[sid]["crop_path"]))
    by_id = {r["image_id"]: r for r in rows}
    for receipt in receipts:
        source = by_id[receipt["source_id"]]
        rows.append(dict(image_id=receipt["id"], carrier_id=source["carrier_id"], role="ai", kind="ai",
                         path=f"ai/{receipt['id']}.png", sha256=receipt["sha256"],
                         identity_verified=source["identity_verified"],
                         generation_reference_ids=[receipt["source_id"]], lineage_complete=True,
                         restore_from=receipt["output_path"]))
    inventory = []
    for query in queries:
        iid = Path(query["filename"]).stem
        rows.append(dict(image_id=iid, carrier_id="MC_016", role="query", kind="real",
                         path=f"query/{query['filename']}", sha256=query["sha256"],
                         identity_verified=False, capture_id="test6-1.mp4", source_id=iid,
                         independence_verified=True, restore_from=query["source_path"],
                         evidence="Archival user-confirmed test6/test6-1 separate recording; global distinctness still pending"))
        inventory.append(dict(image_id=iid, carrier_id="MC_016", ai_source_id="S12",
                              expected_sha256=query["sha256"], expected_bytes=query["bytes"],
                              status="missing_current_workspace", search_executed=False))
    manifest = dict(schema_version=1, protocol_reviewed=False,
                    image_root="../../../datasets/ai-augmentation-20261029", images=rows,
                    notes=["Restore plan only; not approved evaluation data.",
                           "Confirm global physical IDs, real capture sources, and all reference lineage before execution.",
                           "Review/re-freeze identical object crop protocol across real/AI; historical crop SHA does not apply after edits."])
    (args.output_dir / "manifest.draft.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    with (args.output_dir / "query_inventory.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(inventory[0]))
        writer.writeheader()
        writer.writerows(inventory)
    evidence = {key: dict(commit=paths[key][0], path=paths[key][1], sha256=hashlib.sha256(value).hexdigest())
                for key, value in raw.items()}
    evidence["counts"] = dict(gallery_records=len(sources), ai_records=len(receipts),
                               archival_query_records=len(queries), archival_query_bytes=sum(q["bytes"] for q in queries),
                               confirmed_source_ids=sum(r["physical_identity_confirmed"] == "True" for r in sources),
                               initial_workspace_dataset_files_observed=0)
    (args.output_dir / "historical_sources.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
