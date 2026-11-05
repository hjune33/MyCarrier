#!/usr/bin/env python3
"""Mine Train-only similarity candidates without changing any relationship label.

Call ``extract_train_candidates`` with rows and feature arrays already authenticated
by the study loader.  The CLI accepts a hash-bound input bundle, never an implicit
slice of a mixed Train/Validation/Test feature array.  These are review proposals,
not confirmed physical Hard Negative labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

import numpy as np


SCHEMA = "carrier-train-hard-negative-candidates-v1"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(value: str) -> str:
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or ".." in path.parts or "\\" in value
            or path.as_posix() != value or len(path.parts) != 3):
        raise ValueError("Candidate rows require canonical ID/session/image paths")
    return value


def _normalized(value, count: int, description: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != count or array.shape[1] < 1:
        raise ValueError(f"{description} must have one feature row per Train image")
    if not np.isfinite(array).all():
        raise ValueError(f"{description} contains non-finite features")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError(f"{description} contains an undefined zero feature")
    return array / norms


def _id_order(value) -> list[str]:
    value = value.get("ids") if isinstance(value, dict) else value
    if not isinstance(value, (list, tuple)) or not value or any(not isinstance(x, str) or not x for x in value):
        raise ValueError("The authenticated training contract ID order is required")
    if len(set(value)) != len(value):
        raise ValueError("Duplicate target in the contract ID order")
    return list(value)


def _relations(value, count: int) -> dict[str, np.ndarray]:
    result = {}
    for name in ("same_target", "negative_allowed", "uncertain"):
        if name not in value:
            raise ValueError(f"Missing contract relationship matrix: {name}")
        array = np.asarray(value[name])
        if array.dtype != np.bool_ or array.shape != (count, count) or not np.array_equal(array, array.T):
            raise ValueError(f"Invalid symmetric boolean relationship matrix: {name}")
        result[name] = array
    if not np.all(np.diag(result["same_target"])):
        raise ValueError("The same-target relation must include identity self-membership")
    if np.any(np.diag(result["negative_allowed"])) or np.any(
            result["negative_allowed"] & (result["same_target"] | result["uncertain"])):
        raise ValueError("Allowed negatives contradict same-target or uncertain relations")
    if "hard_negative" in value:
        hard = np.asarray(value["hard_negative"])
        if (hard.dtype != np.bool_ or hard.shape != (count, count)
                or not np.array_equal(hard, hard.T) or np.any(hard & ~result["negative_allowed"])):
            raise ValueError("Confirmed Hard Negative matrix contradicts allowed negatives")
        result["hard_negative"] = hard
    return result


def _prototype(array: np.ndarray, indices: list[int]) -> np.ndarray:
    mean = array[indices].mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm <= 1e-12:
        raise ValueError("A Train target has an undefined zero prototype")
    return mean / norm


def _duplicate_pair(left: dict, right: dict) -> bool:
    return any(left.get(key) and left.get(key) == right.get(key)
               for key in ("sha256", "view_pixel_sha256", "duplicate_view_group_id"))


def extract_train_candidates(rows, baseline_embeddings, selected_head_embeddings,
                             train_id_order, relations, top_k: int = 30) -> dict:
    """Return unique ID-pair proposals ranked by hardest eligible image cosine.

    ``rows`` and each feature array must have identical ordering. Every row must
    already be a Train row; passing a full 497-row cache fails instead of quietly
    using Validation rows. The ID order controls matrix lookup even when it is
    not alphabetical. No input row, array, matrix, or label is mutated.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    rows = list(rows)
    if not rows:
        raise ValueError("A nonempty authenticated Train manifest is required")
    ids = _id_order(train_id_order)
    id_index = {target: i for i, target in enumerate(ids)}
    groups = {target: [] for target in ids}
    paths = set()
    for position, row in enumerate(rows):
        if row.get("split") != "train" or row.get("role") != "train":
            raise ValueError("Hard Negative extraction is restricted to role=train, split=train")
        target = row.get("target_id")
        if target not in id_index:
            raise ValueError("Train row target is absent from the contract ID order")
        path = _relative(row.get("relative_path", ""))
        if path in paths:
            raise ValueError("Duplicate source path in the Train manifest")
        paths.add(path)
        if not isinstance(row.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError("Every candidate source must have its authenticated raw SHA-256")
        groups[target].append(position)
    if any(not group for group in groups.values()):
        raise ValueError("Train manifest targets do not exactly match the contract ID order")
    masks = _relations(relations, len(ids))
    baseline = _normalized(baseline_embeddings, len(rows), "Baseline embeddings")
    head = _normalized(selected_head_embeddings, len(rows), "Selected Head embeddings")
    head_scores = np.clip(head @ head.T, -1.0, 1.0)
    baseline_scores = np.clip(baseline @ baseline.T, -1.0, 1.0)
    head_prototypes = {target: _prototype(head, indices) for target, indices in groups.items()}
    baseline_prototypes = {target: _prototype(baseline, indices) for target, indices in groups.items()}
    candidates = []
    skipped = {"masked_id_pairs": 0, "duplicate_image_pairs": 0, "id_pairs_without_distinct_images": 0}
    for left_id in sorted(ids):
        for right_id in sorted(target for target in ids if target > left_id):
            li, ri = id_index[left_id], id_index[right_id]
            if masks["same_target"][li, ri] or masks["uncertain"][li, ri] or not masks["negative_allowed"][li, ri]:
                skipped["masked_id_pairs"] += 1
                continue
            eligible = []
            for left in groups[left_id]:
                for right in groups[right_id]:
                    if _duplicate_pair(rows[left], rows[right]):
                        skipped["duplicate_image_pairs"] += 1
                        continue
                    eligible.append((left, right))
            if not eligible:
                skipped["id_pairs_without_distinct_images"] += 1
                continue
            # Stable tie breaking makes the review package deterministic.
            left, right = min(eligible, key=lambda p: (
                -head_scores[p[0], p[1]], rows[p[0]]["relative_path"], rows[p[1]]["relative_path"]))
            a, b = rows[left], rows[right]
            candidates.append({
                "left_target_id": left_id, "right_target_id": right_id,
                "left_source_label": a.get("source_label", left_id),
                "right_source_label": b.get("source_label", right_id),
                "left_path": a["relative_path"], "right_path": b["relative_path"],
                "left_sha256": a["sha256"], "right_sha256": b["sha256"],
                "left_view_pixel_sha256": a.get("view_pixel_sha256", ""),
                "right_view_pixel_sha256": b.get("view_pixel_sha256", ""),
                "head_hardest_pair_cosine": float(head_scores[left, right]),
                "baseline_same_pair_cosine": float(baseline_scores[left, right]),
                "baseline_hardest_pair_cosine": float(max(baseline_scores[i, j] for i, j in eligible)),
                "head_prototype_cosine": float(np.clip(head_prototypes[left_id] @ head_prototypes[right_id], -1, 1)),
                "baseline_prototype_cosine": float(np.clip(baseline_prototypes[left_id] @ baseline_prototypes[right_id], -1, 1)),
                "eligible_image_pair_count": len(eligible), "negative_allowed_by_existing_contract": True,
                "existing_contract_hard_negative": bool(masks.get("hard_negative", np.zeros((len(ids), len(ids)), bool))[li, ri]),
                "candidate_status": "unverified_candidate", "human_verified": False,
                "label_update_performed": False,
            })
    candidates.sort(key=lambda x: (-x["head_hardest_pair_cosine"], x["left_target_id"], x["right_target_id"]))
    eligible_id_pairs = len(candidates)
    candidates = candidates[:top_k]
    for rank, row in enumerate(candidates, start=1):
        row["rank"] = rank
        row["candidate_id"] = f"HN{rank:02d}"
    return {"schema": SCHEMA, "scope": "train_only", "source_image_count": len(rows),
            "train_id_count": len(ids), "requested_top_k": top_k, "candidate_pairs_returned": len(candidates),
            "eligible_train_id_pairs": eligible_id_pairs,
            "ranking_method": "unique_unordered_allowed_negative_target_pairs_by_max_selected_head_image_cosine",
            "interpretation": "Similarity proposals for human review, not confirmed distinct physical instances or Hard Negative labels.",
            "label_update_performed": False, "test_data_used": False, "validation_data_used": False,
            "skipped": skipped, "candidates": candidates}


def write_candidate_package(report: dict, output_dir: Path, *, data_root: Path | None = None,
                            context: dict | None = None) -> dict:
    """Publish a new review package; preserve all labels, source images and results."""
    if report.get("schema") != SCHEMA or report.get("scope") != "train_only":
        raise ValueError("Only a Train candidate report can be published")
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError("Candidate output directory already exists")
    if data_root is not None:
        data_root = Path(data_root).resolve()
        output = output_dir.resolve()
        if output == data_root or output.is_relative_to(data_root) or data_root.is_relative_to(output):
            raise ValueError("Candidate output must not overlap original images")
    output_dir.mkdir(parents=True)
    document = {**report, "context": context or {}}
    (output_dir / "candidates.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    candidates = report["candidates"]
    fields = list(candidates[0]) if candidates else ["rank", "candidate_id", "candidate_status", "human_verified"]
    with (output_dir / "candidates.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(candidates)
    sheets = []
    if data_root is not None and candidates:
        from PIL import Image, ImageDraw, ImageOps
        import pillow_heif
        pillow_heif.register_heif_opener()
        for offset in range(0, len(candidates), 6):
            batch = candidates[offset:offset + 6]
            canvas = Image.new("RGB", (1260, 290 * len(batch)), "white")
            draw = ImageDraw.Draw(canvas)
            for position, item in enumerate(batch):
                top = position * 290
                draw.text((12, top + 8), f"{item['candidate_id']}  HEAD={item['head_hardest_pair_cosine']:.4f} BASE={item['baseline_same_pair_cosine']:.4f}  UNVERIFIED", fill="black")
                for side, left in (("left", 12), ("right", 640)):
                    relative = _relative(item[side + "_path"])
                    source = data_root / relative
                    if any(p.is_symlink() for p in (source, *source.parents)) or _sha(source) != item[side + "_sha256"]:
                        raise ValueError("Candidate source image changed or uses a symlink")
                    with Image.open(source) as original:
                        original.seek(0)
                        image = ImageOps.exif_transpose(original).convert("RGBA")
                        background = Image.new("RGBA", image.size, "white")
                        image = Image.alpha_composite(background, image).convert("RGB")
                        image.thumbnail((600, 230))
                    canvas.paste(image, (left + (600 - image.width) // 2, top + 42))
                    draw.text((left, top + 275), item[side + "_target_id"] + "  SHA=" + item[side + "_sha256"][:12], fill="black")
            name = f"train-candidates-{offset // 6 + 1:02d}.png"
            canvas.save(output_dir / name)
            sheets.append(name)
    note = ("TRAIN ONLY. These similarity candidates are UNVERIFIED and do not update labels.\n"
            "Original negative masks remain unchanged. Read candidates.csv for source paths and raw SHA-256.\n"
            "Contact sheets show representative source images (MPO frame 0); no extra image is a training sample.\n")
    (output_dir / "README.txt").write_text(note)
    ledger = {p.name: _sha(p) for p in output_dir.iterdir() if p.is_file()}
    (output_dir / "sha256.json").write_text(json.dumps(ledger, indent=2) + "\n")
    return {"output_dir": str(output_dir.resolve()), "candidate_count": len(candidates),
            "contact_sheets": sheets, "label_update_performed": False}


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True,
                        help="JSON with rows, train_id_order, relation_file, feature_file, sha256 map; features have baseline_embeddings and selected_head_embeddings")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--top-k", type=int, default=30)
    args = parser.parse_args()
    bundle = json.loads(args.bundle.read_text())
    paths = {}
    for key in ("relation_file", "feature_file"):
        value = Path(bundle[key])
        path = value if value.is_absolute() else args.bundle.parent / value
        if _sha(path) != bundle.get("sha256", {}).get(key):
            raise ValueError("Bundle file digest differs: " + key)
        paths[key] = path
    with np.load(paths["relation_file"], allow_pickle=False) as r, np.load(paths["feature_file"], allow_pickle=False) as f:
        report = extract_train_candidates(bundle["rows"], f["baseline_embeddings"],
                                           f["selected_head_embeddings"], bundle["train_id_order"], r, args.top_k)
    print(json.dumps(write_candidate_package(report, args.output_dir, data_root=args.data_root,
                                             context={"input_bundle_sha256": _sha(args.bundle)})))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
