"""Probe study ROI inputs on locked v2 Train rows, with no optimizer or eval data."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "dinov2-carrier-baseline")]
from services.carrier_service.auto_roi import prepare_automatic_roi
from services.carrier_service.detector import YoloDetector
from services.carrier_service.images import DecodedImage, ImageValidationError
from services.carrier_service.model import FixedLast2Embedder, verify_artifacts
from dinov2_features import Dinov2ImageProcessor
from local_finetuning import memory, swap_bytes
from last2_continuation_audit import LOCK_SHA, V2
from v2_data import load_v2_dataset, pixel_sha256


def select_rows(rows, count):
    """Select by pinned bytes before looking at detections, spreading source IDs."""
    buckets = {}
    for row in sorted(rows, key=lambda r: r["raw_sha256"]):
        key = (Path(row["relative_path"]).suffix.lower(), row["frame_policy"])
        buckets.setdefault(key, []).append(row)
    if count < len(buckets):
        raise ValueError("Probe count must cover each source-format/frame-policy bucket")
    chosen = {}
    for bucket in buckets.values():
        candidate = next((r for r in bucket if r["source_label"] not in chosen), None)
        if candidate is not None:
            chosen[candidate["source_label"]] = candidate
    for row in sorted(rows, key=lambda r: r["raw_sha256"]):
        if len(chosen) >= count:
            break
        chosen.setdefault(row["source_label"], row)
    if len(chosen) != count:
        raise ValueError("Not enough distinct Train IDs")
    return list(chosen.values())


def render_review(preview, image, crop, index, label, status, box):
    x = (index % 8) * 175
    y = (index // 8) * 306
    draw = ImageDraw.Draw(preview)
    with image.copy() as original:
        w, h = original.size
        original.thumbnail((169, 130))
        preview.paste(original, (x, y))
        if box:
            sx, sy = original.width / w, original.height / h
            x1, y1, x2, y2 = box
            draw.rectangle((x + x1 * sx, y + y1 * sy, x + x2 * sx, y + y2 * sy),
                           outline="#2dc29e", width=2)
    if crop is not None:
        with crop.copy() as thumb:
            thumb.thumbnail((138, 138))
            preview.paste(thumb, (x, y + 134))
    draw.text((x + 1, y + 275), f"{index + 1:02} {label}", fill="#162232")
    draw.text((x + 1, y + 289), status, fill="#162232")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=40)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("Local MPS is required for the pinned detector")
    if not 1 <= args.count <= 64:
        raise ValueError("ROI probe supports 1–64 distinct Train IDs")
    config = verify_artifacts()
    dataset = load_v2_dataset(V2, args.source_root, expected_lock_sha256=LOCK_SHA,
                              repository_root=ROOT, verify_images=False)
    rows = select_rows(dataset.rows_for("train"), args.count)
    args.output.mkdir(mode=0o700, exist_ok=False)
    os.environ["YOLO_CONFIG_DIR"] = str(args.output.resolve() / "yolo-config")
    detector = YoloDetector(ROOT)
    processor = Dinov2ImageProcessor()
    if processor.configuration != config["preprocessing"]:
        raise ValueError("Probe processor differs from pinned Last2")
    reports = []
    first_crop = None
    max_driver = 0
    swap_start = swap_bytes()
    start = time.monotonic()
    with Image.new("RGB", (8 * 175, ((len(rows) + 7) // 8) * 306), "#eef1f6") as preview:
        for i, row in enumerate(rows):
            if row["partition"] != "train" or row["role"] != "train":
                raise ValueError("Non-Train sample")
            with dataset.read(row) as image:
                decoded = DecodedImage(image, row["raw_sha256"], row["pixel_sha256"],
                                       Path(row["relative_path"]).suffix.lower(), *image.size,
                                       int(row["bytes"]), 0.)
                entry = {"ordinal": i + 1, "source_label": row["source_label"],
                         "raw_sha256": row["raw_sha256"], "input_suffix": decoded.original_format,
                         "frame_policy": row["frame_policy"]}
                try:
                    crop, meta = prepare_automatic_roi(decoded, detector)
                except ImageValidationError as error:
                    entry["status"] = error.code
                    render_review(preview, image, None, i, row["source_label"], error.code, None)
                else:
                    with crop:
                        pixels = processor([crop], return_tensors="pt")["pixel_values"]
                        if (tuple(pixels.shape) != (1, 3, 224, 224) or not torch.isfinite(pixels).all()
                                or pixel_sha256(crop) != meta["roi_metadata"]["input_pixel_sha256"]):
                            raise RuntimeError("ROI or processor consistency check failed")
                        if first_crop is None:
                            first_crop = crop.copy()
                        entry.update(status="auto_roi_accepted", roi=meta["roi_metadata"])
                        render_review(preview, image, crop, i, row["source_label"], "auto accepted", meta["roi"]["box"])
                reports.append(entry)
                m = memory("mps")
                max_driver = max(max_driver, m["mps_driver_bytes"])
                if max_driver > 10 * 1024**3 or swap_bytes() - swap_start > 1024**3:
                    raise RuntimeError("Local MPS memory probe guard reached")
        preview.save(args.output / "review.jpg", quality=88)
    detector_pin = detector.verify_unchanged()
    del detector
    torch.mps.empty_cache()
    result = {"condition": "v2 Train only; pin-preserving ROI probe", "device": "mps", "images": len(rows),
              "counts": dict(Counter(r["status"] for r in reports)), "detector": detector_pin,
              "mps_driver_peak_sampled_bytes": max_driver, "swap_growth_bytes": swap_bytes() - swap_start,
              "one_train_crop_last2_inference": False, "optimizer_steps": 0, "validation_test_images": 0}
    if first_crop is not None:
        restored = FixedLast2Embedder(ROOT)
        with first_crop:
            vector = restored.embed(first_crop).vector
        if vector.shape != (128,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1.0, atol=2e-5):
            raise RuntimeError("Restored Last2 Train crop embedding failed")
        restored.verify_unchanged()
        result["one_train_crop_last2_inference"] = True
    result["wall_seconds"] = time.monotonic() - start
    for file, content in (("summary.json", result), ("rows.json", reports)):
        with (args.output / file).open("x") as out:
            json.dump(content, out, ensure_ascii=False, indent=2)
            out.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
