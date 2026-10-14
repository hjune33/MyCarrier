#!/usr/bin/env python3
"""DINOv2 carrier Re-ID baseline: reference images vs manually cropped queries."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Iterable

# Sandboxed or shared machines may not permit a cache under the user's home folder.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dinov2-carrier-matplotlib"))

import matplotlib
matplotlib.use("Agg")  # Allows graph generation on machines without a display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError
from transformers import AutoModel


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_MODEL = "facebook/dinov2-base"


class Dinov2ImageProcessor:
    """Standard DINOv2 resize/center-crop preprocessing without torchvision."""

    def __call__(self, images: list[Image.Image], return_tensors: str) -> dict[str, torch.Tensor]:
        if return_tensors != "pt":
            raise ValueError("Only PyTorch tensors are supported.")
        tensors = []
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        for image in images:
            width, height = image.size
            scale = 256 / min(width, height)
            resized = image.resize(
                (round(width * scale), round(height * scale)), Image.Resampling.BICUBIC
            )
            left = (resized.width - 224) // 2
            top = (resized.height - 224) // 2
            cropped = resized.crop((left, top, left + 224, top + 224))
            pixels = (np.asarray(cropped, dtype=np.float32) / 255 - mean) / std
            tensors.append(torch.from_numpy(pixels).permute(2, 0, 1))
        return {"pixel_values": torch.stack(tensors)}


def image_files(directory: Path) -> list[Path]:
    """Return supported image files directly below a directory, consistently sorted."""
    if not directory.is_dir():
        return []
    return sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.name.lower(),
    )


def bag_image_sets(root: Path) -> dict[str, list[Path]]:
    """Read image sets from root/{bag_id}/, ignoring empty/non-directory entries."""
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")

    result: dict[str, list[Path]] = {}
    for bag_dir in sorted((path for path in root.iterdir() if path.is_dir()), key=lambda path: path.name.lower()):
        files = image_files(bag_dir)
        if files:
            result[bag_dir.name] = files
        else:
            print(f"Warning: no supported images in {bag_dir}; skipping.", file=sys.stderr)
    return result


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_pil_image(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as image:
            # Apply phone-camera EXIF rotation and detach image data before closing the file.
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        print(f"Warning: cannot read image {path}: {exc}; skipping.", file=sys.stderr)
        return None


@torch.inference_mode()
def embed_paths(
    paths: Iterable[Path], processor: Dinov2ImageProcessor, model: AutoModel, device: torch.device, batch_size: int
) -> dict[Path, torch.Tensor]:
    """Create unit-length DINOv2 CLS-token embeddings, skipping unreadable files."""
    usable: list[tuple[Path, Image.Image]] = []
    for path in paths:
        image = load_pil_image(path)
        if image is not None:
            usable.append((path, image))

    embeddings: dict[Path, torch.Tensor] = {}
    for start in range(0, len(usable), batch_size):
        batch = usable[start : start + batch_size]
        inputs = processor(images=[image for _, image in batch], return_tensors="pt")
        inputs = {name: value.to(device) for name, value in inputs.items()}
        outputs = model(**inputs)
        vectors = F.normalize(outputs.last_hidden_state[:, 0, :], p=2, dim=1).cpu()
        embeddings.update({path: vector for (path, _), vector in zip(batch, vectors)})
    return embeddings


def reference_vectors(
    references: dict[str, list[Path]], processor: Dinov2ImageProcessor, model: AutoModel, device: torch.device, batch_size: int
) -> dict[str, torch.Tensor]:
    vectors: dict[str, torch.Tensor] = {}
    for bag_id, paths in references.items():
        embedded = embed_paths(paths, processor, model, device, batch_size)
        if not embedded:
            print(f"Warning: no valid reference images for {bag_id}; skipping.", file=sys.stderr)
            continue
        # Average all registration views, then normalize the resulting prototype vector.
        vectors[bag_id] = F.normalize(torch.stack(list(embedded.values())).mean(dim=0), p=2, dim=0)
    return vectors


def threshold_metrics(results: pd.DataFrame, thresholds: np.ndarray) -> pd.DataFrame:
    y_true = results["is_same"].to_numpy(dtype=bool)
    similarities = results["similarity"].to_numpy(dtype=float)
    rows: list[dict[str, float | int]] = []
    for threshold in thresholds:
        y_pred = similarities >= threshold
        tp = int(np.sum(y_true & y_pred))
        fp = int(np.sum(~y_true & y_pred))
        fn = int(np.sum(y_true & ~y_pred))
        tn = int(np.sum(~y_true & ~y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        accuracy = (tp + tn) / len(y_true) if len(y_true) else 0.0
        rows.append({
            "threshold": float(threshold), "precision": precision, "recall": recall,
            "f1": f1, "accuracy": accuracy, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        })
    return pd.DataFrame(rows)


def save_histogram(results: pd.DataFrame, output_path: Path) -> None:
    same = results.loc[results["is_same"], "similarity"]
    different = results.loc[~results["is_same"], "similarity"]
    plt.figure(figsize=(9, 5.5))
    bins = np.linspace(-1, 1, 41)
    if not same.empty:
        plt.hist(same, bins=bins, alpha=0.65, label=f"Same carrier (n={len(same)})", color="#2f7ed8")
    if not different.empty:
        plt.hist(different, bins=bins, alpha=0.65, label=f"Different carrier (n={len(different)})", color="#d95f5f")
    plt.xlabel("Cosine similarity")
    plt.ylabel("Number of comparisons")
    plt.title("DINOv2 similarity distribution")
    plt.xlim(-1, 1)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate manually cropped carrier images using DINOv2 embeddings.")
    parser.add_argument("--reference-dir", type=Path, default=Path("reference"), help="Reference root (default: reference)")
    parser.add_argument("--crops-dir", type=Path, default=Path("crops"), help="Cropped query root (default: crops)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output folder (default: outputs)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Hugging Face model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--batch-size", type=int, default=4, help="Embedding batch size (default: 4)")
    parser.add_argument("--threshold-start", type=float, default=0.00, help="Threshold sweep lower bound (default: 0.00)")
    parser.add_argument("--threshold-stop", type=float, default=1.00, help="Threshold sweep upper bound (default: 1.00)")
    parser.add_argument("--threshold-step", type=float, default=0.01, help="Threshold sweep increment (default: 0.01)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.threshold_step <= 0 or args.threshold_stop < args.threshold_start:
        print("Error: batch size must be positive, and threshold range/step must be valid.", file=sys.stderr)
        return 2

    try:
        references = bag_image_sets(args.reference_dir)
        crops = bag_image_sets(args.crops_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if not references or not crops:
        print("Error: add supported images under both reference/{bag_id}/ and crops/{bag_id}/.", file=sys.stderr)
        return 2

    device = choose_device()
    print(f"Device: {device.type.upper()}")
    print(f"Loading model: {args.model}")
    try:
        processor = Dinov2ImageProcessor()
        model = AutoModel.from_pretrained(args.model).to(device).eval()
    except Exception as exc:
        print(f"Error: unable to load DINOv2 model '{args.model}': {exc}", file=sys.stderr)
        return 1

    print("Embedding reference images...")
    prototypes = reference_vectors(references, processor, model, device, args.batch_size)
    if not prototypes:
        print("Error: no readable reference images remain.", file=sys.stderr)
        return 2

    all_queries = [(bag_id, path) for bag_id, paths in crops.items() for path in paths]
    print(f"Embedding {len(all_queries)} crop image(s)...")
    query_embeddings = embed_paths((path for _, path in all_queries), processor, model, device, args.batch_size)
    if not query_embeddings:
        print("Error: no readable crop images remain.", file=sys.stderr)
        return 2

    similarity_rows: list[dict[str, str | bool | float]] = []
    ranking_rows: list[dict[str, str | bool | float]] = []
    for true_bag_id, query_path in all_queries:
        query = query_embeddings.get(query_path)
        if query is None:
            continue
        scores = {bag_id: float(torch.dot(query, prototype)) for bag_id, prototype in prototypes.items()}
        predicted_bag_id, top1_similarity = max(scores.items(), key=lambda item: item[1])
        ranking_rows.append({
            "query_path": str(query_path), "top1_predicted_bag_id": predicted_bag_id,
            "top1_similarity": top1_similarity, "true_bag_id": true_bag_id,
            "correct": predicted_bag_id == true_bag_id,
        })
        for reference_bag_id, similarity in scores.items():
            similarity_rows.append({
                "query_path": str(query_path), "true_bag_id": true_bag_id,
                "reference_bag_id": reference_bag_id, "is_same": true_bag_id == reference_bag_id,
                "similarity": similarity,
            })

    if not similarity_rows:
        print("Error: no valid comparisons could be made.", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    similarities = pd.DataFrame(similarity_rows)
    rankings = pd.DataFrame(ranking_rows)
    thresholds = np.arange(args.threshold_start, args.threshold_stop + args.threshold_step / 2, args.threshold_step)
    metrics = threshold_metrics(similarities, thresholds)
    similarities.to_csv(args.output_dir / "similarity_results.csv", index=False)
    rankings.to_csv(args.output_dir / "ranking_results.csv", index=False)
    metrics.to_csv(args.output_dir / "threshold_metrics.csv", index=False)
    save_histogram(similarities, args.output_dir / "similarity_histogram.png")

    best = metrics.loc[metrics["f1"].idxmax()]
    top1_accuracy = rankings["correct"].mean() * 100
    print(f"Top-1 accuracy: {top1_accuracy:.2f}% ({len(rankings)} query image(s))")
    print(
        f"Best F1 threshold: {best['threshold']:.2f} | precision={best['precision']:.4f} "
        f"recall={best['recall']:.4f} f1={best['f1']:.4f} accuracy={best['accuracy']:.4f}"
    )
    print(f"Saved results to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
