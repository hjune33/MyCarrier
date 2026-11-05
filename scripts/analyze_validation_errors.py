#!/usr/bin/env python3
"""Read-only Phase 3 Validation error and deterministic crop audit.

Reads only Validation representatives; never opens a Test image or changes an
existing output. The crop views reproduce the existing resize/crop geometry,
not an alternative preprocessing or a new model evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dinov2-carrier-baseline"))
from baseline_data import read_representative_image


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {"n": len(values), "min": float(values.min()),
            "median": float(np.median(values)), "mean": float(values.mean()),
            "max": float(values.max())} if len(values) else {"n": 0}


def geometry(image):
    w, h = image.size
    scale = 256 / min(w, h)
    rw, rh = round(w * scale), round(h * scale)
    left, top = (rw - 224) // 2, (rh - 224) // 2
    return {"width": w, "height": h, "aspect_ratio": w / h,
            "resized_width": rw, "resized_height": rh,
            "crop_left_resized": left, "crop_top_resized": top,
            "retained_width_fraction": 224 / rw,
            "retained_height_fraction": 224 / rh,
            "retained_area_fraction": 224 ** 2 / (rw * rh),
            "crop_left_original": left * w / rw,
            "crop_top_original": top * h / rh,
            "crop_right_original": (left + 224) * w / rw,
            "crop_bottom_original": (top + 224) * h / rh}


def exact_crop(image, g):
    resized = image.resize((g["resized_width"], g["resized_height"]), Image.Resampling.BICUBIC)
    x, y = g["crop_left_resized"], g["crop_top_resized"]
    crop = resized.crop((x, y, x + 224, y + 224))
    resized.close()
    return crop


def font(size):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size=size)


def paste_fit(canvas, image, x, y, box=198):
    thumb = ImageOps.contain(image, (box, box))
    canvas.paste(thumb, (x + (box - thumb.width) // 2, y + (box - thumb.height) // 2))
    thumb.close()


def contact_sheet(path, selected, gallery_by_id, images, geoms, title):
    row_height, col_width = 250, 214
    canvas = Image.new("RGB", (4 * col_width, 68 + len(selected) * row_height), "#eeeeee")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), title, fill="black", font=font(16))
    for j, text in enumerate(["Query original + crop box", "Actual 224 center crop", "True gallery center crop", "Top-1 gallery center crop"]):
        draw.text((j * col_width + 5, 40), text, fill="black", font=font(12))
    for i, row in enumerate(selected):
        top = 68 + row_height * i
        q = row["query_path"]
        image, g = images[q], geoms[q]
        original = image.copy()
        rectangle = tuple(g[key] for key in ["crop_left_original", "crop_top_original", "crop_right_original", "crop_bottom_original"])
        ImageDraw.Draw(original).rectangle(rectangle, outline="#ff2020", width=max(4, round(min(image.size) / 80)))
        paste_fit(canvas, original, 8, top)
        original.close()
        crop = exact_crop(image, g)
        paste_fit(canvas, crop, col_width + 8, top)
        crop.close()
        truth = gallery_by_id.get(row["true_bag_id"])
        pred = gallery_by_id[row["top1_predicted_bag_id"]]
        for j, target in [(2, truth), (3, pred)]:
            if target:
                crop = exact_crop(images[target], geoms[target])
                paste_fit(canvas, crop, j * col_width + 8, top)
                crop.close()
            else:
                draw.text((j * col_width + 20, top + 80), "UNKNOWN (no gallery)", fill="#666666", font=font(12))
        label = f"{row['true_bag_id']} -> {row['top1_predicted_bag_id']}  {row['decision']}"
        detail = (f"score={float(row['top1_similarity']):.3f}  margin={row['top1_top2_margin']:.3f}  "
                  f"rank={row['true_identity_rank'] or '-'}  area kept={g['retained_area_fraction']:.1%}")
        draw.text((8, top + 204), label, fill="black", font=font(13))
        draw.text((8, top + 224), detail, fill="black", font=font(12))
    canvas.save(path)
    canvas.close()


def gallery_sheet(path, selected, images, geoms):
    """Original and exact crop for every fixed Validation gallery image."""
    width, cell, row_height = 856, 214, 250
    canvas = Image.new("RGB", (width, 52 + math.ceil(len(selected) / 2) * row_height), "#eeeeee")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "Fixed Validation galleries | original + red crop bounds; actual center crop", fill="black", font=font(15))
    for i, row in enumerate(selected):
        y, x = 52 + (i // 2) * row_height, (i % 2) * 2 * cell
        p = row["relative_path"]
        image, g = images[p], geoms[p]
        original = image.copy()
        rectangle = tuple(g[key] for key in ["crop_left_original", "crop_top_original", "crop_right_original", "crop_bottom_original"])
        ImageDraw.Draw(original).rectangle(rectangle, outline="#ff2020", width=max(4, round(min(image.size) / 80)))
        paste_fit(canvas, original, x + 8, y)
        original.close()
        crop = exact_crop(image, g)
        paste_fit(canvas, crop, x + cell + 8, y)
        crop.close()
        draw.text((x + 8, y + 205), f"{row['target_id']}  {g['width']}x{g['height']}  area kept={g['retained_area_fraction']:.1%}", fill="black", font=font(12))
    canvas.save(path)
    canvas.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--phase2-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Use a new audit directory, never overwrite previous results")

    index = read_csv(args.cache_dir / "index.csv")
    assert not any(r["split"] == "test" for r in index), "Test feature cache forbidden"
    selected = [r for r in index if r["split"] == "validation"]
    assert len(selected) == 119
    assert Counter(r["role"] for r in selected) == {"gallery": 19, "query": 76, "unknown_query": 24}
    by_path = {r["relative_path"]: r for r in selected}
    inventory = {r["relative_path"]: r for r in read_csv(args.phase2_dir / "review_inventory.csv")}
    images, geoms, geometry_rows = {}, {}, []
    for row in selected:
        merged = {**inventory[row["relative_path"]], **row}
        image = read_representative_image(args.data_root, merged)
        images[row["relative_path"]] = image
        g = geometry(image)
        geoms[row["relative_path"]] = g
        geometry_rows.append({"relative_path": row["relative_path"], "target_id": row["target_id"], "role": row["role"], **g})

    ranking = read_csv(args.baseline_dir / "ranking_results.csv")
    similarities = read_csv(args.baseline_dir / "similarity_results.csv")
    assert len(ranking) == 100 and len(similarities) == 1900
    assert {r["query_path"] for r in ranking} == {r["relative_path"] for r in selected if r["role"] != "gallery"}
    galleries = [r for r in selected if r["role"] == "gallery"]
    gallery_by_id = {r["target_id"]: r["relative_path"] for r in galleries}
    scores = defaultdict(dict)
    for row in similarities:
        assert row["query_path"] in by_path
        scores[row["query_path"]][row["reference_bag_id"]] = float(row["similarity"])

    with np.load(args.cache_dir / "embeddings.npz", allow_pickle=False) as cache:
        normalized = cache["normalized"].astype(np.float64)
    normalized /= np.linalg.norm(normalized, axis=1, keepdims=True)
    max_score_difference = 0.0
    for row in ranking:
        q = row["query_path"]
        ordered = sorted(scores[q].items(), key=lambda x: (-x[1], x[0]))
        assert ordered[0][0] == row["top1_predicted_bag_id"]
        assert abs(ordered[0][1] - float(row["top1_similarity"])) < 1e-12
        qindex = int(by_path[q]["row_index"])
        for gallery in galleries:
            value = float(normalized[qindex] @ normalized[int(gallery["row_index"])])
            max_score_difference = max(max_score_difference, abs(value - scores[q][gallery["target_id"]]))
        row["top1_top2_margin"] = ordered[0][1] - ordered[1][1]
        row["true_similarity"] = scores[q].get(row["true_bag_id"], "")
        row["top1_minus_true_similarity"] = (ordered[0][1] - row["true_similarity"] if row["is_known"] == "True" else "")
        row["retained_area_fraction"] = geoms[q]["retained_area_fraction"]
        row["aspect_ratio"] = geoms[q]["aspect_ratio"]
        pred_path = gallery_by_id[row["top1_predicted_bag_id"]]
        row["predicted_gallery_path"] = pred_path
        row["true_gallery_path"] = gallery_by_id.get(row["true_bag_id"], "")
        row["predicted_gallery_retained_area_fraction"] = geoms[pred_path]["retained_area_fraction"]
    assert max_score_difference < 1e-6, max_score_difference

    groups = {
        "known_correct": [r for r in ranking if r["is_known"] == "True" and r["correct"] == "True"],
        "known_wrong": [r for r in ranking if r["is_known"] == "True" and r["correct"] == "False"],
        "unknown_false_accept": [r for r in ranking if r["decision"] == "unknown_accepted"],
        "unknown_reject": [r for r in ranking if r["decision"] == "unknown_rejected"],
    }
    # Bind unknown acceptance to the actual flag used by the frozen evaluator.
    groups["unknown_false_accept"] = [r for r in ranking if r["is_known"] == "False" and r["accepted"] == "True"]
    assert {k: len(v) for k, v in groups.items()} == {"known_correct": 29, "known_wrong": 47, "unknown_false_accept": 12, "unknown_reject": 12}
    group_stats = {name: {key: stats([float(r[key]) for r in rows]) for key in
                         ["top1_similarity", "top1_top2_margin", "retained_area_fraction"]} for name, rows in groups.items()}
    confusions = Counter((r["true_bag_id"], r["top1_predicted_bag_id"]) for r in groups["known_wrong"])
    predictions = Counter(r["top1_predicted_bag_id"] for r in groups["known_wrong"])
    severe = [{"cutoff_retained_area": cutoff,
               "correct_known_count": sum(r["retained_area_fraction"] < cutoff for r in groups["known_correct"]),
               "wrong_known_count": sum(r["retained_area_fraction"] < cutoff for r in groups["known_wrong"])} for cutoff in [.4, .5, .6]]
    summary = {"scope": "Validation images only; no Test images opened, features extracted or evaluation",
               "validation_images": len(selected), "query_images": len(ranking),
               "preprocessing_changed": False, "alternative_preprocessing_evaluated": False,
               "raw_and_pixel_sha_verified_images": len(images),
               "cache_score_max_abs_difference": max_score_difference,
               "original_geometry": {role: stats([g["retained_area_fraction"] for g in geometry_rows if g["role"] == role]) for role in ["gallery", "query", "unknown_query"]},
               "group_stats": group_stats, "crop_severity_known": severe,
               "known_wrong_true_rank": stats([int(r["true_identity_rank"]) for r in groups["known_wrong"]]),
               "known_wrong_top2_true_count": sum(int(r["true_identity_rank"]) == 2 for r in groups["known_wrong"]),
               "known_wrong_predicted_gallery_counts": dict(predictions.most_common()),
               "confusion_pairs": [{"true_id": a, "predicted_id": b, "queries": n} for (a,b), n in confusions.most_common()],
               "decision_counts": dict(Counter(r["decision"] for r in ranking)),
               "input_sha256": {str(p): sha(p) for p in [args.cache_dir / "index.csv", args.cache_dir / "embeddings.npz", args.baseline_dir / "ranking_results.csv", args.baseline_dir / "similarity_results.csv", args.phase2_dir / "review_inventory.csv"]},
               "script_sha256": sha(Path(__file__))}

    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "validation_crop_geometry.csv", geometry_rows)
    write_csv(args.output_dir / "validation_errors_enriched.csv", ranking)
    sheets = []
    for group in ["known_wrong", "unknown_false_accept"]:
        ordered = sorted(groups[group], key=lambda r: -float(r["top1_similarity"]))
        for start in range(0, len(ordered), 6):
            name = f"{group}-{start // 6 + 1:02d}.jpg"
            contact_sheet(args.output_dir / name, ordered[start:start+6], gallery_by_id, images, geoms,
                          f"Validation {group} | sorted by top1 cosine | rows {start+1}-{min(start+6,len(ordered))}")
            sheets.append({"file": name, "query_paths": [r["query_path"] for r in ordered[start:start+6]]})
    controls = sorted(groups["known_correct"], key=lambda r: float(r["top1_similarity"]))
    controls = [controls[i] for i in np.linspace(0,len(controls)-1,6).astype(int)]
    contact_sheet(args.output_dir / "known_correct-controls.jpg", controls, gallery_by_id, images, geoms,
                  "Validation known correct controls | 6 queries spanning score range")
    sheets.append({"file": "known_correct-controls.jpg", "query_paths": [r["query_path"] for r in controls]})
    for start in range(0, len(galleries), 10):
        name = f"fixed-gallery-crops-{start // 10 + 1:02d}.jpg"
        gallery_sheet(args.output_dir / name, galleries[start:start+10], images, geoms)
        sheets.append({"file": name, "gallery_paths": [r["relative_path"] for r in galleries[start:start+10]]})
    summary["contact_sheets"] = sheets
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    for image in images.values():
        image.close()
    print(json.dumps({"output_dir": str(args.output_dir), "groups": {k:len(v) for k,v in groups.items()},
                      "cache_score_max_abs_difference": max_score_difference, "contact_sheets": len(sheets)}, indent=2))


if __name__ == "__main__":
    main()
