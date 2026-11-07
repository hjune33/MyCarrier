#!/usr/bin/env python3
"""Describe completed locked Test outputs; never run or fit either model.

Image sheets reproduce the frozen resize/crop geometry for inspection only.
They are derived evidence, not new model inputs or label approvals.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dinov2-carrier-baseline"))
from baseline_data import read_representative_image
from analyze_validation_errors import exact_crop, font, geometry, paste_fit


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    if not rows:
        raise ValueError("Expected nonempty output")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def truth(value):
    if value not in ("True", "False"):
        raise ValueError("Unexpected boolean: " + str(value))
    return value == "True"


def stat(values):
    values = np.asarray(values, dtype=np.float64)
    return {"n": len(values), "min": float(values.min()),
            "median": float(np.median(values)), "mean": float(values.mean()),
            "max": float(values.max())} if len(values) else {"n": 0}


def validate_saved(directory, members, galleries):
    ranks = read_csv(directory / "ranking_results.csv")
    pairs = read_csv(directory / "similarity_results.csv")
    if len(ranks) != 109 or len({r["query_path"] for r in ranks}) != 109 or len(pairs) != 109 * 19:
        raise ValueError("Saved Test result population differs from fixed protocol")
    by_query = defaultdict(dict)
    for r in pairs:
        if r["reference_bag_id"] in by_query[r["query_path"]]:
            raise ValueError("Duplicate saved score")
        by_query[r["query_path"]][r["reference_bag_id"]] = float(r["similarity"])
    metric = read_json(directory / "metrics.json")
    threshold = metric["threshold"]
    for r in ranks:
        member = members[r["query_path"]]
        if member["role"] == "gallery" or member["target_id"] != r["true_bag_id"]:
            raise ValueError("Saved query membership differs")
        if member["role"] != r["role"] or truth(r["is_known"]) != (member["role"] == "query"):
            raise ValueError("Saved query role differs")
        scores = by_query[r["query_path"]]
        if set(scores) != set(galleries):
            raise ValueError("Saved Gallery membership differs")
        ordered = sorted(scores, key=lambda name: (-scores[name], name))
        if ordered[0] != r["top1_predicted_bag_id"] or abs(scores[ordered[0]] - float(r["top1_similarity"])) > 1e-12:
            raise ValueError("Saved ranking disagrees with saved similarities")
        is_known, correct, accepted = (truth(r[key]) for key in ("is_known", "correct", "accepted"))
        if correct != (is_known and ordered[0] == r["true_bag_id"]):
            raise ValueError("Saved correctness differs")
        if float(r["threshold"]) != threshold or accepted != (scores[ordered[0]] >= threshold):
            raise ValueError("Saved frozen threshold decision differs")
        rank = ordered.index(r["true_bag_id"]) + 1 if is_known else None
        if is_known and (int(r["true_identity_rank"]) != rank or abs(float(r["average_precision"]) - 1 / rank) > 1e-12):
            raise ValueError("Saved AP/rank differs")
        r["margin"] = scores[ordered[0]] - scores[ordered[1]]
        r["true_similarity"] = scores.get(r["true_bag_id"], "")
    known = [r for r in ranks if truth(r["is_known"])]
    unknown = [r for r in ranks if not truth(r["is_known"])]
    tp = sum(truth(r["correct"]) and truth(r["accepted"]) for r in known)
    fp = sum(not truth(r["correct"]) and truth(r["accepted"]) for r in ranks)
    fn = len(known) - tp
    actual = {"top1_accuracy_known": sum(truth(r["correct"]) for r in known) / len(known),
              "mAP_known": sum(float(r["average_precision"]) for r in known) / len(known),
              "precision": tp / (tp + fp) if tp + fp else 0., "recall": tp / len(known),
              "f1": 2 * tp / (2 * tp + fp + fn),
              "fpir": sum(truth(r["accepted"]) for r in unknown) / len(unknown), "fnir": fn / len(known)}
    expected = {**metric, **metric["open_set_identification"]}
    max_error = max(abs(value - expected[key]) for key, value in actual.items())
    if len(known) != 83 or len(unknown) != 26 or max_error > 1e-12:
        raise ValueError("Saved Test aggregate mismatch")
    return ranks, {"metrics_recomputed_from_saved_csv": actual, "max_absolute_metric_difference": max_error,
                   "decision_counts": dict(Counter(r["decision"] for r in ranks))}


def paired_rows(baseline, head):
    before = {r["query_path"]: r for r in baseline}
    after = {r["query_path"]: r for r in head}
    if set(before) != set(after):
        raise ValueError("Model Query paths differ")
    result = []
    for path in sorted(before):
        b, h = before[path], after[path]
        if any(b[key] != h[key] for key in ("true_bag_id", "role", "is_known")):
            raise ValueError("Model query identity differs")
        known = truth(b["is_known"])
        bc, hc, ba, ha = (truth(r[key]) for r, key in ((b, "correct"), (h, "correct"), (b, "accepted"), (h, "accepted")))
        change = ("improved" if hc and not bc else "regressed" if bc and not hc else
                  "unchanged_correct" if bc else "unchanged_wrong") if known else (
                  "resolved_false_accept" if ba and not ha else "new_false_accept" if ha and not ba else
                  "unchanged_false_accept" if ba else "unchanged_rejected")
        row = {"query_path": path, "true_bag_id": b["true_bag_id"], "role": b["role"],
               "is_known": known, "change": change, "true_gallery_path": b["true_gallery_path"],
               "baseline_successful_identification": known and bc and ba,
               "head_successful_identification": known and hc and ha}
        for model, r in (("baseline", b), ("head", h)):
            for key in ("top1_predicted_bag_id", "top1_gallery_path", "top1_similarity", "threshold",
                        "true_identity_rank", "average_precision", "margin", "true_similarity", "decision"):
                row[model + "_" + key] = r[key]
            row[model + "_correct"] = truth(r["correct"])
            row[model + "_accepted"] = truth(r["accepted"])
        result.append(row)
    return result


def sheet(path, rows, images, geoms, title):
    col, height = 228, 286
    canvas = Image.new("RGB", (5 * col, 70 + len(rows) * height), "#eeeeee")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title, fill="black", font=font(16))
    for j, label in enumerate(("Full Query + crop bounds", "Exact 224 center crop", "True Gallery crop", "Baseline Top-1 crop", "Head Top-1 crop")):
        draw.text((j * col + 5, 43), label, fill="black", font=font(12))
    for i, row in enumerate(rows):
        y = 70 + i * height
        pathq = row["query_path"]
        image, g = images[pathq], geoms[pathq]
        original = image.copy()
        rectangle = tuple(g[k] for k in ("crop_left_original", "crop_top_original", "crop_right_original", "crop_bottom_original"))
        ImageDraw.Draw(original).rectangle(rectangle, outline="#ff2020", width=max(4, round(min(image.size) / 80)))
        paste_fit(canvas, original, 10, y, box=208)
        original.close()
        paths = (pathq, row["true_gallery_path"], row["baseline_top1_gallery_path"], row["head_top1_gallery_path"])
        for j, image_path in enumerate(paths, 1):
            if image_path:
                crop = exact_crop(images[image_path], geoms[image_path])
                paste_fit(canvas, crop, j * col + 10, y, box=208)
                crop.close()
            else:
                draw.text((j * col + 12, y + 90), "UNKNOWN: no Gallery", fill="#555555", font=font(12))
        draw.text((10, y + 211), f"{row['true_bag_id']} | {Path(pathq).name[:76]} | {row['change']}", fill="black", font=font(12))
        for k, model in enumerate(("baseline", "head")):
            line = (f"{'B' if model == 'baseline' else 'H'}: {row[model+'_top1_predicted_bag_id']} "
                    f"{float(row[model+'_top1_similarity']):.4f} vs frozen t={float(row[model+'_threshold']):.4f} | "
                    f"{row[model+'_decision']} | true rank={row[model+'_true_identity_rank'] or '-'}")
            draw.text((10, y + 231 + k * 19), line, fill="black", font=font(12))
    canvas.save(path, quality=92)
    canvas.close()


def gallery_sheet(path, rows, images, geoms):
    col, height = 228, 252
    canvas = Image.new("RGB", (4 * col, 55 + math.ceil(len(rows) / 2) * height), "#eeeeee")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), "Fixed Test Gallery: full representative + exact 224 center crop", fill="black", font=font(15))
    for i, row in enumerate(rows):
        x, y = (i % 2) * 2 * col, 55 + (i // 2) * height
        pathq = row["relative_path"]
        image, g = images[pathq], geoms[pathq]
        paste_fit(canvas, image, x + 10, y, box=208)
        crop = exact_crop(image, g)
        paste_fit(canvas, crop, x + col + 10, y, box=208)
        crop.close()
        draw.text((x + 10, y + 213), f"{row['target_id']} | {g['width']}x{g['height']} | area kept {g['retained_area_fraction']:.1%}", fill="black", font=font(12))
    canvas.save(path, quality=92)
    canvas.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "phase2-dir", "test-dir", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir.absolute()
    if output.exists():
        raise FileExistsError("Use a new analysis directory; previous outputs are immutable")
    for source in (args.data_root, args.phase2_dir, args.test_dir):
        source = source.resolve()
        if output.resolve() == source or output.resolve().is_relative_to(source) or source.is_relative_to(output.resolve()):
            raise ValueError("Analysis output must not overlap inputs")
    completion = read_json(args.test_dir / "COMPLETED.json")
    if completion.get("status") != "completed" or completion.get("test_evaluated") is not True:
        raise ValueError("Read completed fixed Test outputs only")
    artifact_hashes = read_json(args.test_dir / "artifact_hashes.json")
    for name, expected in artifact_hashes.items():
        if sha(args.test_dir / name) != expected:
            raise ValueError("Saved Test artifact changed: " + name)
    inventory = {r["relative_path"]: r for r in read_csv(args.phase2_dir / "review_inventory.csv")}
    members = {r["relative_path"]: {**inventory[r["relative_path"]], **r}
               for r in read_csv(args.phase2_dir / "split_manifest.csv") if r["split"] == "test"}
    if len(members) != 128 or Counter(r["role"] for r in members.values()) != {"gallery": 19, "query": 83, "unknown_query": 26}:
        raise ValueError("Fixed Test population changed")
    galleries = {r["target_id"]: r["relative_path"] for r in members.values() if r["role"] == "gallery"}
    baseline, baseline_audit = validate_saved(args.test_dir / "baseline", members, galleries)
    head, head_audit = validate_saved(args.test_dir / "head", members, galleries)
    paired = paired_rows(baseline, head)
    images, geoms = {}, {}
    for p, row in members.items():
        images[p] = read_representative_image(args.data_root, row)
        geoms[p] = geometry(images[p])
    for r in paired:
        r["retained_area_fraction"] = geoms[r["query_path"]]["retained_area_fraction"]
    # Include every final known failure and unknown false accept from EITHER model.
    errors = [r for r in paired if (r["is_known"] and not (r["baseline_successful_identification"] and r["head_successful_identification"]))
              or (not r["is_known"] and (r["baseline_accepted"] or r["head_accepted"]))]
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "paired_query_changes.csv", paired)
    write_csv(output / "test_crop_geometry.csv", [{"relative_path": p, "target_id": row["target_id"], "role": row["role"], **geoms[p]} for p, row in members.items()])
    sheet_rows = []
    for start in range(0, len(errors), 5):
        name = f"all-errors-{start // 5 + 1:02d}.jpg"
        selected = errors[start:start + 5]
        sheet(output / name, selected, images, geoms, f"Locked Test error union | rows {start+1}-{start+len(selected)} / {len(errors)} | no fitting")
        sheet_rows.append({"file": name, "query_paths": [r["query_path"] for r in selected]})
    gallery_rows = sorted((r for r in members.values() if r["role"] == "gallery"), key=lambda r: r["target_id"])
    for start in range(0, len(gallery_rows), 10):
        name = f"fixed-gallery-{start // 10 + 1:02d}.jpg"
        gallery_sheet(output / name, gallery_rows[start:start + 10], images, geoms)
        sheet_rows.append({"file": name, "gallery_paths": [r["relative_path"] for r in gallery_rows[start:start + 10]]})
    known = [r for r in paired if r["is_known"]]
    unknown = [r for r in paired if not r["is_known"]]
    summary = {"scope": "Post-hoc description of immutable completed Test outputs; no model inference, fitting or label changes",
        "test_query_count": len(paired), "known_queries": len(known), "unknown_queries": len(unknown),
        "raw_and_pixel_sha_verified_images": len(images), "union_error_images": len(errors),
        "baseline_saved_csv_audit": baseline_audit, "head_saved_csv_audit": head_audit,
        "known_top1_changes": dict(Counter(r["change"] for r in known)),
        "unknown_acceptance_changes": dict(Counter(r["change"] for r in unknown)),
        "known_successful_identification_gained": sum(r["head_successful_identification"] and not r["baseline_successful_identification"] for r in known),
        "known_successful_identification_lost": sum(r["baseline_successful_identification"] and not r["head_successful_identification"] for r in known),
        "crop_area_statistics": {role: stat([g["retained_area_fraction"] for p, g in geoms.items() if members[p]["role"] == role]) for role in ("gallery", "query", "unknown_query")},
        "model_groups": {}, "contact_sheets": sheet_rows,
        "input_sha256": {str(p): sha(p) for p in [args.test_dir / "COMPLETED.json", args.test_dir / "artifact_hashes.json", args.phase2_dir / "review_inventory.csv", args.phase2_dir / "split_manifest.csv"]},
        "script_sha256": sha(Path(__file__)),
        "crop_helper_sha256": sha(REPO / "scripts/analyze_validation_errors.py"),
        "preprocessing_changed": False, "models_rerun": False, "labels_changed": False,
        "contact_sheets_are_all_errors_visual_review_is_separate": True}
    for model in ("baseline", "head"):
        failures = [r for r in known if not r[model + "_successful_identification"]]
        wrong = [r for r in known if not r[model + "_correct"]]
        ufa = [r for r in unknown if r[model + "_accepted"]]
        confusions = Counter((r["true_bag_id"], r[model + "_top1_predicted_bag_id"]) for r in wrong)
        summary["model_groups"][model] = {"known_top1_wrong": len(wrong), "known_final_failure": len(failures),
            "unknown_false_accept": len(ufa),
            "known_failure_crop_area": stat([r["retained_area_fraction"] for r in failures]),
            "known_success_crop_area": stat([r["retained_area_fraction"] for r in known if r[model + "_successful_identification"]]),
            "known_wrong_true_rank": stat([int(r[model + "_true_identity_rank"]) for r in wrong]),
            "confusion_pairs": [{"true_id": a, "predicted_id": b, "queries": n} for (a, b), n in confusions.most_common()],
            "unknown_false_accept_pairs": [{"true_id": a, "predicted_id": b, "queries": n} for (a, b), n in Counter((r["true_bag_id"], r[model + "_top1_predicted_bag_id"]) for r in ufa).most_common()]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    sections = ["<!doctype html><meta charset='utf-8'><title>MyCarrier locked Test error evidence</title>",
        "<style>body{font:16px sans-serif;max-width:1200px;margin:auto;padding:20px}img{max-width:100%;height:auto}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:5px}</style>",
        "<h1>MyCarrier: locked Test error evidence</h1><p>Saved results only. Frozen model-specific Validation thresholds. No fitting or label changes. Red box shows the original image region retained by the fixed center crop.</p>",
        f"<p>All {len(errors)} Query errors from either model are included below. <a href='paired_query_changes.csv'>Per-query CSV</a> · <a href='summary.json'>Machine-readable summary</a></p>"]
    for s in sheet_rows:
        sections.append(f"<h2>{html.escape(s['file'])}</h2><a href='{html.escape(s['file'])}'><img src='{html.escape(s['file'])}' loading='lazy'></a>")
    (output / "index.html").write_text("\n".join(sections), encoding="utf-8")
    for image in images.values():
        image.close()
    hashes = {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()}
    (output / "artifact_hashes.json").write_text(json.dumps(hashes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output), "union_error_images": len(errors), "sheets": len(sheet_rows),
                      "known_top1_changes": summary["known_top1_changes"], "unknown_acceptance_changes": summary["unknown_acceptance_changes"]}, indent=2))


if __name__ == "__main__":
    main()
