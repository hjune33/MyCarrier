"""Freeze the source-disjoint exploratory cohort without computing model scores.

Every real source is EXIF-oriented before its already inspected tight ROI is
applied. Real and generated ROIs receive the same gray128 square padding, with
the longest object side occupying 80%. The inherited model processor subsequently
performs bicubic256/center224 and ImageNet normalization.
"""
from __future__ import annotations

import hashlib
import csv
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "datasets/ai-augmentation-20261029"
SESSION = "selfshot_20261014_1037_1039"
AI_ROIS = {
    "MC_005_GRAY_LARGE_ai": [70, 100, 850, 1715],
    "MC_005_GRAY_SMALL_ai": [80, 95, 810, 1540],
    "MC_005_NAVY_LARGE_ai": [75, 25, 950, 1395],
    "MC_005_NAVY_SMALL_ai": [95, 65, 910, 1515],
}
ROLES = {"gallery_real": "gallery", "control_real": "control", "query_real": "query"}
VISUALLY_REDUNDANT_QUERY = "1rvnL7vAUTw_UBFDpZU5uW8ezGqzuVyOW:large"
RETAINED_QUERY = "1y7Dx67behkrzlzKbzyJCAGYXuXh5fmBd:large"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def pixel_sha(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def checked_roi(image, box):
    if len(box) != 4 or not all(isinstance(x, int) for x in box):
        raise ValueError(f"Invalid integer ROI: {box}")
    x0, y0, x1, y1 = box
    if not 0 <= x0 < x1 <= image.width or not 0 <= y0 < y1 <= image.height:
        raise ValueError(f"ROI {box} outside oriented image {image.size}")
    return image.crop(box)


def pad(image, image_id):
    side = math.ceil(max(image.size) / 0.8)
    square = Image.new("RGB", (side, side), (128, 128, 128))
    offset = [(side - image.width) // 2, (side - image.height) // 2]
    square.paste(image, tuple(offset))
    output = DATA / "model-inputs" / (image_id.replace(":", "--") + ".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    square.save(output)
    return output, {"roi_size_wh": list(image.size), "square_size_wh": [side, side],
                    "paste_xy": offset, "padding_rgb": [128, 128, 128],
                    "longest_side_fraction": 0.8, "resized_during_preparation": False,
                    "input_sha256": sha(output), "input_pixel_sha256": pixel_sha(square)}


def main():
    source_path = DATA / "source-manifest.json"
    source_manifest = read(source_path)
    sources = source_manifest["records"]
    if Counter(r["proposed_role"] for r in sources) != {"gallery_real": 4, "control_real": 4, "query_real": 8}:
        raise ValueError("Expected the preselected 4 gallery, 4 control and 8 real query object rows")
    history_path = HERE / "evidence/historical-generation-sources.csv"
    with history_path.open(encoding="utf-8", newline="") as handle:
        historical_sources = list(csv.DictReader(handle))
    if len(historical_sources) != 15:
        raise ValueError("Expected all fifteen previous AI generation reference records")
    historical_by_source = {r["drive_id"]: r for r in historical_sources}
    excluded = []
    for row in sources:
        if row["proposed_role"] == "query_real" and row["drive_id"] in historical_by_source:
            excluded.append({"image_id": row["image_id"], "carrier_id": row["physical_id"],
                             "source_id": row["drive_id"], "original_sha256": row["sha256"],
                             "reason": "The original photograph was previously an AI generation reference; reserve it globally even though those older AI images are not used in this B arm",
                             "historical_reference": historical_by_source[row["drive_id"]],
                             "historical_commit": "2b300952fa74d6a78505c7298cd818ccd59cab64"})
        elif row["image_id"] == VISUALLY_REDUNDANT_QUERY:
            excluded.append({"image_id": row["image_id"], "carrier_id": row["physical_id"],
                             "source_id": row["drive_id"], "original_sha256": row["sha256"],
                             "reason": "Conservative near-duplicate removal before model scores: navy large top02 and retained top03 show nearly the same pose, captured approximately four seconds apart. Model-input dHash did not flag this visual redundancy",
                             "near_duplicate_of": RETAINED_QUERY,
                             "reviewer": "Codex root agent visual contact-sheet inspection; not human approval",
                             "selection_used_model_scores": False})
    excluded_ids = {r["image_id"] for r in excluded}
    sources = [r for r in sources if r["image_id"] not in excluded_ids]
    if Counter(r["proposed_role"] for r in sources) != {"gallery_real": 4, "control_real": 4, "query_real": 5}:
        raise ValueError("Expected five real queries after historical-reference and visual near-duplicate exclusions")
    real_groups = {r["physical_id"] for r in sources}
    if len(real_groups) != 4 or any(r["identity_confidence"] != "confirmed" for r in sources):
        raise ValueError("Only the four previously user-confirmed physical IDs are allowed")
    query_sources = {r["drive_id"] for r in sources if r["proposed_role"] == "query_real"}
    registration_sources = {r["drive_id"] for r in sources if r["proposed_role"] != "query_real"}
    if query_sources & registration_sources:
        raise ValueError("A full original source photograph crosses registration/control and query roles")
    images, provenance = [], []
    gallery = {}
    for row in sources:
        original = Path(row["local_original_path"])
        crop_path = Path(row["local_crop_path"])
        if sha(original) != row["sha256"] or sha(crop_path) != row["new_crop_sha256"]:
            raise ValueError(f"Source/crop SHA changed: {row['image_id']}")
        oriented = rgb(original)
        crop = checked_roi(oriented, row["crop_box_applied_xyxy"])
        stored_crop = rgb(crop_path)
        if crop.size != stored_crop.size or crop.tobytes() != stored_crop.tobytes():
            raise ValueError(f"Tight ROI differs from inspected real crop: {row['image_id']}")
        output, prep = pad(crop, row["image_id"])
        role = ROLES[row["proposed_role"]]
        item = {"image_id": row["image_id"], "carrier_id": row["physical_id"],
                "role": role, "kind": "real", "path": relative(output), "sha256": sha(output),
                "identity_verified": True, "identity_evidence": row["identity_evidence"],
                "source_id": row["drive_id"], "capture_id": SESSION,
                "view_label": row["view_label"]}
        if role == "query":
            item.update(independence_verified=True,
                        independence_scope="Original image/source disjoint only; shared capture session is explicit")
        if role == "gallery":
            gallery[row["physical_id"]] = row
        images.append(item)
        provenance.append({"image_id": row["image_id"], "role": role, "carrier_id": row["physical_id"],
                           "source_id": row["drive_id"], "source_filename": row["source_filename"],
                           "original_path": relative(original), "original_sha256": sha(original),
                           "oriented_original_size_wh": list(oriented.size),
                           "tight_crop_path": relative(crop_path), "tight_crop_sha256": sha(crop_path),
                           "tight_crop_pixel_sha256": pixel_sha(crop),
                           "roi_xyxy": row["crop_box_applied_xyxy"],
                           "historical_rgb_quality": row["rgb_quality"], "preparation": prep})
    plan_path = HERE / "generation-plan-v2.json"
    jobs = {j["id"]: j for j in read(plan_path)["jobs"]}
    receipts_path = HERE / "generation-receipts.json"
    receipts = read(receipts_path)
    if {r["image_id"] for r in receipts} != set(AI_ROIS) or len(receipts) != 4:
        raise ValueError("Exactly the four preselected generation results must be retained")
    generated = []
    for receipt in receipts:
        iid = receipt["image_id"]
        group = iid.removesuffix("_ai")
        reference = gallery[group]
        if Path(receipt["reference_path"]).resolve() != Path(reference["local_crop_path"]).resolve():
            raise ValueError(f"AI reference differs from exact baseline gallery crop: {iid}")
        if Path(jobs[iid]["reference_path"]).resolve() != Path(receipt["reference_path"]).resolve():
            raise ValueError(f"Prompt/reference receipt mismatch: {iid}")
        full_source = Path(receipt["output_path"])
        destination = DATA / "generated" / (iid + ".png")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and sha(destination) != sha(full_source):
            raise ValueError(f"Refuse to overwrite different preserved generation: {iid}")
        if not destination.exists():
            shutil.copyfile(full_source, destination)
        if sha(destination) != sha(full_source):
            raise ValueError(f"Generated PNG copy SHA mismatch: {iid}")
        full = rgb(destination)
        crop = checked_roi(full, AI_ROIS[iid])
        output, prep = pad(crop, iid)
        images.append({"image_id": iid, "carrier_id": group, "role": "ai", "kind": "ai",
                       "path": relative(output), "sha256": sha(output), "identity_verified": True,
                       "identity_evidence": "Generated from the sole baseline gallery ROI for this confirmed ID; visual association reviewed before scores; precise physical-detail fidelity not guaranteed",
                       "generation_reference_ids": [reference["image_id"]], "lineage_complete": True})
        generated.append({**receipt, "preserved_path": relative(destination),
                          "sha256": sha(destination), "full_size_wh": list(full.size),
                          "roi_xyxy": AI_ROIS[iid], "roi_pixel_sha256": pixel_sha(crop),
                          "reference_image_id": reference["image_id"],
                          "reference_sha256": sha(Path(receipt["reference_path"])),
                          "prompt_sha256": hashlib.sha256(jobs[iid]["prompt"].encode()).hexdigest(),
                          "preparation": prep})
    manifest = {"schema_version": 1, "query_protocol": "source_disjoint_exploratory",
                "protocol_reviewed": True, "image_root": "../..", "images": images,
                "reviewed_distinct_pairs": [],
                "scope": "Four confirmed physical IDs; distinct source-photo query images in the same short capture session. Exploratory development cohort, not independent-session generalization.",
                "preprocessing": "EXIF RGB -> fixed tight object ROI -> ceil(maxside/0.8) gray128 square; inherited bicubic256/center224/ImageNet processor follows",
                "source_manifest_sha256": sha(source_path), "generation_plan_sha256": sha(plan_path)}
    write(HERE / "manifest.json", manifest)
    write(HERE / "query-exclusions.json", {"historical_source_manifest_path": relative(history_path),
          "historical_source_manifest_sha256": sha(history_path),
          "historical_generation_reference_count": len(historical_sources),
          "all_active_query_sources_checked_against_historical_references": True,
          "active_query_historical_source_intersection": sorted(query_sources & set(historical_by_source)),
          "manual_visual_duplicate_review": "Codex root reviewed contact sheets before inference. Conservative removal supplements dHash; it is not historical human ROI approval",
          "active_query_counts_by_carrier": dict(Counter(r["physical_id"] for r in sources if r["proposed_role"] == "query_real")),
          "records": excluded})
    write(HERE / "generation-verification.json", {"n_generated": len(generated),
          "all_generation_results_included": True, "score_based_selection": False,
          "source_outputs_preserved": True, "plan_sha256": sha(plan_path),
          "receipts_sha256": sha(receipts_path), "records": generated})
    write(HERE / "input-provenance.json", {"real_records": provenance,
          "source_manifest_sha256": sha(source_path), "source_disjoint_review": {
              "query_original_source_ids": sorted(query_sources),
              "nonquery_original_source_ids": sorted(registration_sources), "intersection": []},
          "capture_session": SESSION, "capture_session_independent": False,
          "preparation_script_sha256": sha(Path(__file__))})
    sys.path.insert(0, str(ROOT / "dinov2-carrier-baseline"))
    from augmentation_data import audit_manifest
    _, audit = audit_manifest(HERE / "manifest.json")
    write(HERE / "preparation-audit.json", audit)
    print(json.dumps({"manifest": str(HERE / "manifest.json"), "status": audit["status"],
                      "counts": audit["counts"], "errors": audit["errors"],
                      "near_duplicate_candidates": audit["near_duplicate_candidates"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
