#!/usr/bin/env python3
"""Extract video frames for manual carrier cropping."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract evenly spaced frames from a video.")
    parser.add_argument("video_path", type=Path, help="Input video file")
    parser.add_argument("--output-dir", type=Path, default=None, help="Destination directory (default: frames/<video name>)")
    parser.add_argument("--frames-per-second", type=float, default=3.0, help="Frames to save per second (default: 3)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.frames_per_second <= 0:
        print("Error: --frames-per-second must be greater than zero.", file=sys.stderr)
        return 2
    if not args.video_path.is_file():
        print(f"Error: video file not found: {args.video_path}", file=sys.stderr)
        return 2

    output_dir = args.output_dir or Path("frames") / args.video_path.stem
    capture = cv2.VideoCapture(str(args.video_path))
    if not capture.isOpened():
        print(f"Error: could not open video: {args.video_path}", file=sys.stderr)
        return 1
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        capture.release()
        print("Error: video FPS could not be read.", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    # Time-based sampling avoids drift when the source FPS is not an integer multiple of 3.
    frame_index = 0
    saved = 0
    next_sample_time = 0.0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        current_time = frame_index / fps
        if current_time + 1e-9 >= next_sample_time:
            output_path = output_dir / f"frame_{saved:05d}_{current_time:09.3f}s.jpg"
            if not cv2.imwrite(str(output_path), frame):
                print(f"Warning: failed to save {output_path}", file=sys.stderr)
            else:
                saved += 1
            next_sample_time += 1.0 / args.frames_per_second
        frame_index += 1
    capture.release()
    print(f"Saved {saved} frame(s) at {args.frames_per_second:g} fps to {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
