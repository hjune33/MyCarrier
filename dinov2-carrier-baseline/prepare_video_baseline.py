#!/usr/bin/env python3
"""Prepare a clearly labeled, coarse-crop, same-video pilot from the supplied videos."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageOps


DEFAULT_FRACTIONS = {"reference": (0.10, 0.25, 0.40), "crops": (0.60, 0.70, 0.80, 0.90)}
SPECIAL_FRACTIONS = {
    # The suitcase leaves the frame around the middle of this longer clip.
    "test3": {"reference": (0.06, 0.16, 0.26), "crops": (0.36, 0.82, 0.88, 0.94)},
}
TEST6_SECOND_VIDEO_FRACTIONS = {"reference": (), "crops": (0.15, 0.35, 0.55, 0.75, 0.90)}


def bag_id(video_stem: str, test6_1_identity: str) -> str:
    if video_stem == "tes5":
        return "test5"
    if video_stem == "test6-1" and test6_1_identity == "same":
        return "test6"
    return video_stem


def make_crop(frame) -> Image.Image:
    """Make a generous central crop, keeping the entire suitcase in the image."""
    height, width = frame.shape[:2]
    left, right = round(width * 0.08), round(width * 0.92)
    top, bottom = round(height * 0.16), round(height * 0.86)
    image = Image.fromarray(cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2RGB))
    # Padding avoids DINOv2's square center crop cutting off the suitcase ends.
    return ImageOps.pad(image, (768, 768), method=Image.Resampling.BICUBIC, color=(128, 128, 128))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--test6-1-identity", choices=("same", "different", "exclude"), default="exclude",
        help="Whether test6-1 records the test6 suitcase; excluded until confirmed (default: exclude)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_dir = args.project_dir / "videos"
    output_root = args.output_root or args.project_dir / "video_baseline_data"
    videos = sorted(video_dir.glob("*.mp4"))
    if not videos:
        print(f"Error: no MP4 files in {video_dir}", file=sys.stderr)
        return 2
    if output_root.exists():
        print(f"Error: output already exists; choose a new --output-root: {output_root}", file=sys.stderr)
        return 2

    rows = []
    processed_videos = 0
    for video in videos:
        if video.stem == "test6-1" and args.test6_1_identity == "exclude":
            print("Skipping test6-1.mp4: its identity has not been confirmed.")
            continue
        capture = cv2.VideoCapture(str(video))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or frame_count <= 0 or fps <= 0:
            print(f"Warning: cannot read {video}; skipping.", file=sys.stderr)
            capture.release()
            continue
        processed_videos += 1
        fractions = (
            TEST6_SECOND_VIDEO_FRACTIONS if video.stem == "test6-1" and args.test6_1_identity == "same"
            else SPECIAL_FRACTIONS.get(video.stem, DEFAULT_FRACTIONS)
        )
        for split in ("reference", "crops"):
            for fraction in fractions[split]:
                frame_number = min(frame_count - 1, round((frame_count - 1) * fraction))
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, frame = capture.read()
                if not ok:
                    print(f"Warning: could not read {video.name} frame {frame_number}; skipping.", file=sys.stderr)
                    continue
                destination = output_root / split / bag_id(video.stem, args.test6_1_identity)
                destination.mkdir(parents=True, exist_ok=True)
                output_path = destination / f"{video.stem}_{frame_number:05d}.jpg"
                make_crop(frame).save(output_path, quality=92)
                rows.append({
                    "image_path": str(output_path), "split": split,
                    "bag_id": bag_id(video.stem, args.test6_1_identity),
                    "video": video.name, "frame_number": frame_number,
                    "timestamp_seconds": round(frame_number / fps, 3),
                })
        capture.release()

    if not rows:
        print("Error: no video frames were extracted.", file=sys.stderr)
        return 1
    with (output_root / "manifest.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Prepared {len(rows)} images from {processed_videos} videos in {output_root}")
    print("Pilot only: most reference/query pairs come from the same recording.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
