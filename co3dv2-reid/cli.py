"""CO3Dv2 Re-ID preparation only. Never imports a model or torch."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import zlib
import zipfile
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LEGACY_REVIEW_FIELDS = ["sequence_name", "status", "travel_suitcase", "quality", "view_diversity",
                 "mask_quality", "physical_group", "duplicate_group", "hard_negative_with",
                 "identity_evidence", "reason", "reviewer", "reviewed_at"]
REVIEW_FIELDS = LEGACY_REVIEW_FIELDS + ["identity_status", "limitations"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def validate_config(config):
    if config["version"] != 1 or config["release"] != "co3dv2_231130":
        raise ValueError("unsupported configuration version/release")
    if not 10 <= config["pilot_sequences"] <= 20 or not 3 <= config["preview_frames"] <= 6:
        raise ValueError("Phase 2-A accepts 10-20 sequences and 3-6 preview frames")
    if not 8 <= config["query_frames"] <= 12 or not 0 < config["minimum_time_fraction"] <= 0.05:
        raise ValueError("invalid query count/time spacing")
    ratios = config["split_ratios"]
    if len(ratios) != 3 or any(r <= 0 for r in ratios) or not math.isclose(sum(ratios), 1):
        raise ValueError("split ratios must be three positive values summing to 1")
    if not 0 < config["unknown_fraction"] < 0.5:
        raise ValueError("invalid unknown fraction")
    for key in ("seed", "pilot_sequences", "preview_frames", "minimum_frames", "minimum_short_side", "query_frames",
                "transfer_limit_bytes", "storage_limit_bytes", "reserve_bytes", "timeout_ms", "attempts", "concurrency"):
        if not isinstance(config[key], int) or config[key] < (0 if key == "seed" else 1):
            raise ValueError(f"invalid integer configuration: {key}")
    if config["transfer_limit_bytes"] > 1024 ** 3 or config["storage_limit_bytes"] > 2 * 1024 ** 3:
        raise ValueError("Phase 2-A pilot budget exceeds 1GiB transfer/2GiB storage")
    if config["attempts"] > 5 or config["concurrency"] > 4:
        raise ValueError("retry/concurrency upper bound exceeded")
    excluded = config.get("excluded_sequences", [])
    if not isinstance(excluded, list) or any(not isinstance(s, str) or not s or
        any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in s) for s in excluded):
        raise ValueError("invalid excluded sequence IDs")
    if len(excluded) != len(set(excluded)):
        raise ValueError("duplicate excluded sequence IDs")


def safe_path(root, relative):
    p = PurePosixPath(relative)
    if not relative or "\\" in relative or "\0" in relative or p.is_absolute() or ".." in p.parts or ":" in relative:
        raise ValueError("unsafe dataset path")
    target = root / str(p)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("path escapes dataset root")
    return target


def worker(root, config, action, **kwargs):
    with tempfile.NamedTemporaryFile(prefix="worker-job-", suffix=".json", dir=root, delete=False) as temp:
        job = Path(temp.name)
    save_json(job, {"root": str(root.resolve()), "config": config, "action": action, **kwargs})
    try:
        result = subprocess.run(["node", str(HERE / "remote_zip.mjs"), str(job)], text=True, capture_output=True)
    finally:
        job.unlink(missing_ok=True)
    log = root / "worker-log.jsonl"
    with log.open("a") as f:
        f.write(json.dumps({"action": action, "code": result.returncode, "stdout": result.stdout.strip(),
                            "stderr": result.stderr.strip()}, sort_keys=True) + "\n")
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    value = json.loads(result.stdout)
    print(json.dumps(value, sort_keys=True))
    return value


def indexes(root):
    result = {}
    for file in sorted((root / "cache").glob("*.directory.json")):
        archive = file.name.removesuffix(".directory.json")
        for e in read_json(file)["entries"]:
            if e["name"].endswith("/"):
                continue
            if e["name"] in result:
                raise ValueError("duplicate member across archives")
            result[e["name"]] = {**e, "archive": archive}
    return result


def metadata(root):
    return json.loads(gzip.decompress((root / "suitcase/frame_annotations.jgz").read_bytes()))


def frame_key(f):
    return f["frame_timestamp"], f["frame_number"], f["image"]["path"]


def candidates(frames, index, config):
    grouped = defaultdict(list)
    for f in frames:
        if (f.get("meta") or {}).get("frame_type") == "test_unseen":
            continue
        image, mask = f.get("image") or {}, f.get("mask") or {}
        if image.get("path") not in index or mask.get("path") not in index:
            continue
        if min(image.get("size", [0, 0])) < config["minimum_short_side"]:
            continue
        if not math.isfinite(f.get("frame_timestamp", float("nan"))):
            continue
        grouped[f["sequence_name"]].append(f)
    return {s: sorted(v, key=frame_key) for s, v in sorted(grouped.items())
            if len(v) >= config["minimum_frames"]}


def choose_preview(grouped, index, config):
    excluded = set(config.get("excluded_sequences", []))
    ordered = sorted(set(grouped) - excluded, key=lambda s: (digest(f"{config['seed']}:{s}".encode()), s))
    records, rejected = [], []
    for s in ordered:
        try:
            chosen = representative(grouped[s], config["preview_frames"], config["minimum_time_fraction"])
        except ValueError as exc:
            rejected.append({"sequence": s, "reason": str(exc)}); continue
        records.extend(frame_record(f, index) for f in chosen)
        if len({r["sequence_name"] for r in records}) == config["pilot_sequences"]:
            break
    if len({r["sequence_name"] for r in records}) != config["pilot_sequences"]:
        raise ValueError("insufficient pilot candidates after exclusions")
    return records, {"eligible": len(grouped), "available_after_exclusions": len(set(grouped) - excluded),
                     "excluded_sequences": sorted(excluded),
                     "selected_sequences": sorted({r["sequence_name"] for r in records}), "rejected": rejected}


def alternative_frames(frames, existing, count, fraction):
    span = frames[-1]["frame_timestamp"] - frames[0]["frame_timestamp"]
    gap = span * fraction
    available = [f for f in frames if all(abs(f["frame_timestamp"] - r["timestamp"]) + 1e-9 >= gap for r in existing)]
    if len(available) < count:
        raise ValueError("not enough alternative frames separated from previous preview")
    remaining_span = available[-1]["frame_timestamp"] - available[0]["frame_timestamp"]
    if remaining_span <= 0:
        raise ValueError("no alternative time diversity")
    return representative(available, count, gap / remaining_span)


def reuse_cache(root, source, config):
    source = source.resolve()
    if source == root or source.is_relative_to(root) or root.is_relative_to(source):
        raise ValueError("cache source and destination must be separate data roots")
    if any((source / n).exists() for n in ("cli.lock", "download.lock")):
        raise ValueError("cache source is active or locked")
    if read_json(source / "run-config.json")["release"] != config["release"]:
        raise ValueError("cache release mismatch")
    files = sorted((source / "cache").glob("*.directory.json")) + [source / "cache/suitcase_000.zip"]
    if len(files) != 8 or not all(f.is_file() and not f.is_symlink() for f in files):
        raise ValueError("incomplete cache source")
    if digest(files[-1].read_bytes()) != config["metadata_sha256"]:
        raise ValueError("source metadata ZIP hash mismatch")
    needed = sum(f.stat().st_size for f in files)
    used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if shutil.disk_usage(root).free - needed < config["reserve_bytes"] or used + needed > config["storage_limit_bytes"]:
        raise ValueError("cache copy disk/storage budget insufficient")
    copied = {}
    (root / "cache").mkdir(exist_ok=True)
    for f in files:
        target = root / "cache" / f.name
        expected = digest(f.read_bytes())
        if target.exists():
            if digest(target.read_bytes()) != expected:
                raise ValueError("existing destination cache differs")
        else:
            shutil.copy2(f, target)
        if digest(target.read_bytes()) != expected:
            raise ValueError("cache copy hash mismatch")
        copied[f.name] = expected
    save_json(root / "cache-reuse.json", {"source": source.name, "files_sha256": copied,
                                         "copy_verified": True, "server_identity_recheck": "required"})


def camera_direction(f):
    v = f.get("viewpoint") or {}
    if "R" not in v or "T" not in v:
        return None
    r, t = np.asarray(v["R"], dtype=float), np.asarray(v["T"], dtype=float)
    if r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(r).all() or not np.isfinite(t).all():
        return None
    center = -t @ r.T  # CO3D: X_cam = X_world @ R + T
    norm = np.linalg.norm(center)
    return center / norm if norm > 1e-8 else None


def representative(frames, count, fraction):
    """Deterministic farthest camera direction selection with normalized time gap."""
    frames = sorted(frames, key=frame_key)
    span = frames[-1]["frame_timestamp"] - frames[0]["frame_timestamp"]
    if span <= 0:
        raise ValueError("no time diversity")
    directions = [camera_direction(f) for f in frames]
    selected = [0]
    while len(selected) < count:
        best = None
        for i, f in enumerate(frames):
            if i in selected:
                continue
            time_distance = min(abs(f["frame_timestamp"] - frames[j]["frame_timestamp"]) / span for j in selected)
            if time_distance + 1e-12 < fraction:
                continue
            angles = [math.acos(float(np.clip(np.dot(directions[i], directions[j]), -1, 1))) / math.pi
                      for j in selected if directions[i] is not None and directions[j] is not None]
            score = (min(angles) if angles else time_distance, time_distance, -i)
            if best is None or score > best[0]:
                best = score, i
        if best is None:
            raise ValueError(f"only {len(selected)} sufficiently separated frames")
        selected.append(best[1])
    return [frames[i] for i in selected]


def frame_record(f, index, role="preview", **kwargs):
    return {"sequence_name": f["sequence_name"], "frame_number": f["frame_number"],
            "timestamp": f["frame_timestamp"], "frame_type": (f.get("meta") or {}).get("frame_type"),
            "image": f["image"]["path"], "mask": f["mask"]["path"],
            "size_hw": f["image"]["size"], "viewpoint": f.get("viewpoint"),
            "image_archive": index[f["image"]["path"]]["archive"],
            "mask_archive": index[f["mask"]["path"]]["archive"], "role": role, **kwargs}


def download_records(root, config, records, stop_after=None):
    items = {r[k]: {"name": r[k], "archive": r[k + "_archive"]} for r in records for k in ("image", "mask")}
    return worker(root, config, "download", items=[items[n] for n in sorted(items)], stop_after=stop_after)


def validate_file(root, name):
    file = safe_path(root, name)
    data = file.read_bytes()
    check = read_json(str(file) + ".verified.json")
    if len(data) != check["size"] or zlib.crc32(data) != check["crc32"] or digest(data) != check["sha256"]:
        raise ValueError(f"integrity mismatch: {name}")
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return image.copy(), check


def pair_quality(root, record):
    rgb, rgb_check = validate_file(root, record["image"])
    mask, mask_check = validate_file(root, record["mask"])
    if rgb.size != mask.size or list(reversed(rgb.size)) != record["size_hw"]:
        raise ValueError("RGB/mask/metadata dimensions mismatch")
    if mask.mode not in ("L", "1"):
        raise ValueError("mask must be grayscale")
    rgb = rgb.convert("RGB")
    if not np.asarray(rgb).any():
        raise ValueError("black placeholder")
    binary = mask.convert("L").point(lambda x: 255 if x >= 128 else 0)
    box = binary.getbbox()
    if box is None:
        raise ValueError("empty mask")
    w, h = rgb.size
    margin = max(1, round(max(box[2] - box[0], box[3] - box[1]) * 0.05))
    crop_box = (max(0, box[0] - margin), max(0, box[1] - margin), min(w, box[2] + margin), min(h, box[3] + margin))
    composite = Image.composite(rgb, Image.new("RGB", rgb.size, (128, 128, 128)), binary)
    crop = composite.crop(crop_box)
    gray = np.asarray(ImageOps.grayscale(crop.resize((32, 32))), dtype=float)
    # Difference hash proposes near duplicates only; never asserts identity.
    small = np.asarray(ImageOps.grayscale(crop.resize((9, 8))))
    dhash = sum(int(x) << i for i, x in enumerate((small[:, 1:] > small[:, :-1]).flat))
    occupancy = float(np.count_nonzero(np.asarray(binary)) / (w * h))
    quality = {"foreground_fraction": occupancy, "bbox": list(crop_box),
               "brightness": float(gray.mean()), "sharpness": float(np.var(np.diff(gray, axis=0))),
               "dhash": f"{dhash:016x}", "warnings": []}
    if not 0.05 <= occupancy <= 0.95:
        quality["warnings"].append("foreground_fraction")
    if min(crop.size) < 128:
        quality["warnings"].append("small_foreground")
    overlay = Image.blend(rgb, Image.composite(Image.new("RGB", rgb.size, (255, 0, 0)), rgb, binary), 0.35)
    return rgb, overlay, crop, quality, {"image": rgb_check, "mask": mask_check}


def quality_proxy(rgb, mask, warnings):
    """Within-sequence search aid only; never a human quality or identity decision."""
    size = ImageOps.contain(rgb, (384, 384)).size
    gray = np.asarray(ImageOps.grayscale(rgb).resize(size), dtype=float)
    fg = np.asarray(mask.convert("L").resize(size, Image.Resampling.NEAREST)) >= 128
    interior = fg[1:-1, 1:-1] & fg[1:-1, 2:] & fg[1:-1, :-2] & fg[2:, 1:-1] & fg[:-2, 1:-1]
    if np.count_nonzero(interior) < 32:
        raise ValueError("foreground too small for quality search")
    lap = gray[1:-1, 2:] + gray[1:-1, :-2] + gray[2:, 1:-1] + gray[:-2, 1:-1] - 4 * gray[1:-1, 1:-1]
    sharpness = float(np.var(lap[interior]))
    pixels = gray[fg]
    clipped = float(np.mean((pixels < 5) | (pixels > 250)))
    border_sides = sum(bool(np.any(edge)) for edge in (fg[0], fg[-1], fg[:, 0], fg[:, -1]))
    score = math.log1p(sharpness) - 4 * clipped - border_sides - 0.5 * len(warnings)
    return {"score": score, "foreground_laplacian_variance": sharpness, "clipped_fraction": clipped,
            "mask_border_sides": border_sides, "manual_quality": "pending", "identity_confirmed": False}


def rank_quality_frames(root, records, count, spans, fraction):
    ranked, rejected, selected = [], [], []
    for r in records:
        try:
            rgb, _, _, quality, _ = pair_quality(root, r)
            mask, _ = validate_file(root, r["mask"])
            proxy = quality_proxy(rgb, mask, quality["warnings"])
            ranked.append({**r, "quality_search": proxy, "review_status": "pending", "identity_status": "pending",
                           "identity_confirmed": False, "split": None})
        except (ValueError, OSError) as exc:
            rejected.append({"image": r["image"], "reason": str(exc)})
    ranked.sort(key=lambda r: (r["sequence_name"], -r["quality_search"]["score"], r["frame_number"], r["image"]))
    for s in sorted({r["sequence_name"] for r in records}):
        choices = []
        for r in [r for r in ranked if r["sequence_name"] == s]:
            if all(abs(r["timestamp"] - c["timestamp"]) + 1e-9 >= spans[s] * fraction for c in choices):
                choices.append(r)
            if len(choices) == count:
                break
        selected.extend(choices)
    if not selected:
        raise ValueError("no decodable quality-search candidates")
    return selected, {"ranked": ranked, "rejected": rejected, "quality_decisions": "not_assigned",
                      "identity_decisions": "not_assigned", "method": "foreground sharpness/exposure/border proxies; within-sequence only"}


def contact_sheets(root, records, output_root=None):
    output_root = output_root or root
    output_root.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    enriched = []
    font = ImageFont.load_default()
    for r in records:
        rgb, overlay, crop, quality, checks = pair_quality(root, r)
        enriched.append({**r, "quality_metrics": quality, "files": checks})
        grouped[r["sequence_name"]].append((r, rgb, overlay, crop, quality))
        target = output_root / "derived" / r["sequence_name"] / (Path(r["image"]).stem + ".png")
        target.parent.mkdir(parents=True, exist_ok=True)
        crop.save(target)
    sheets = output_root / "contact-sheets"
    sheets.mkdir(exist_ok=True)
    for s, entries in sorted(grouped.items()):
        sheet = Image.new("RGB", (900, 32 + len(entries) * 240), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 8), f"{s} | RGB / mask overlay / foreground | review required", fill="black", font=font)
        for i, (r, *images, q) in enumerate(entries):
            y = 32 + i * 240
            for j, im in enumerate(images):
                sheet.paste(ImageOps.contain(im, (292, 208)), (j * 300 + 4, y))
            score = (f" proxy={r['quality_search']['score']:.2f} border={r['quality_search']['mask_border_sides']} manual=pending"
                     if "quality_search" in r else "")
            draw.text((8, y + 210), f"frame={r['frame_number']} t={r['timestamp']:.2f} role={r['role']}{score} warnings={','.join(q['warnings'])}", fill="black", font=font)
        sheet.save(sheets / f"{s}.jpg", quality=88)
    # One compact index for browsing all pilot sequences.
    tiles = []
    for s in sorted(grouped):
        r, rgb, *_ = grouped[s][0]
        tile = Image.new("RGB", (300, 224), "white")
        tile.paste(ImageOps.contain(rgb, (292, 195)), (4, 4))
        ImageDraw.Draw(tile).text((4, 202), s, fill="black", font=font)
        tiles.append(tile)
    overview = Image.new("RGB", (1200, math.ceil(len(tiles) / 4) * 224), "white")
    for i, tile in enumerate(tiles):
        overview.paste(tile, ((i % 4) * 300, (i // 4) * 224))
    overview.save(sheets / "overview.jpg", quality=88)
    save_json(output_root / "quality.json", enriched)
    pairs = []
    for i, a in enumerate(enriched):
        for b in enriched[i + 1:]:
            distance = bin(int(a["quality_metrics"]["dhash"], 16) ^ int(b["quality_metrics"]["dhash"], 16)).count("1")
            exact = a["files"]["image"]["sha256"] == b["files"]["image"]["sha256"]
            if distance <= 6 or exact:
                pairs.append({"a": a["image"], "b": b["image"], "dhash_distance": distance,
                              "exact_rgb_duplicate": exact, "identity_confirmed": False})
    save_json(output_root / "duplicate-proposals.json", pairs)
    # Camera geometry is diagnostic; visual labels remain a human decision.
    diversity = {}
    for s, entries in grouped.items():
        directions = [camera_direction(r) for r, *_ in entries]
        angles = [math.degrees(math.acos(float(np.clip(np.dot(a, b), -1, 1))))
                  for i, a in enumerate(directions) if a is not None
                  for b in directions[i + 1:] if b is not None]
        diversity[s] = {"frames": len(entries), "min_pair_angle_deg": min(angles) if angles else None,
                        "max_pair_angle_deg": max(angles) if angles else None,
                        "visual_review": "pending"}
    save_json(output_root / "view-diversity.json", diversity)
    return enriched


def make_review(file, names):
    if file.exists():
        return
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS, lineterminator="\n")
        writer.writeheader()
        for name in sorted(names):
            writer.writerow({"sequence_name": name, "status": "pending", "identity_status": "pending"})


def load_review(file, names):
    with file.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames not in (REVIEW_FIELDS, LEGACY_REVIEW_FIELDS):
            raise ValueError("review CSV columns mismatch")
        rows = list(reader)
    # Legacy CSV remains readable, but missing identity confirmation never becomes pass.
    for r in rows:
        r.setdefault("identity_status", "pending")
        r.setdefault("limitations", "")
    if len(rows) != len(names) or {r["sequence_name"] for r in rows} != set(names):
        raise ValueError("review IDs missing, duplicated or unknown")
    for r in rows:
        if r["status"] not in ("pending", "accept", "reject"):
            raise ValueError("invalid review status")
        if r["status"] != "pending" and not all(r[k].strip() for k in ("reason", "reviewer", "reviewed_at")):
            raise ValueError("review needs reason, reviewer and date")
        if r["status"] == "accept":
            if r["travel_suitcase"] != "pass":
                raise ValueError("candidate acceptance needs travel form evidence")
        if r["identity_status"] not in ("pending", "reviewed"):
            raise ValueError("invalid identity review status")
        for k in ("travel_suitcase", "quality", "view_diversity", "mask_quality"):
            if r[k] not in ("", "pending", "pass", "fail"):
                raise ValueError(f"invalid quality decision: {k}")
        if r["identity_status"] == "reviewed" and not all(r[k].strip() for k in
            ("physical_group", "identity_evidence", "reviewer", "reviewed_at")):
            raise ValueError("reviewed identity needs physical group and identity evidence")
        for k in ("physical_group", "duplicate_group"):
            if r[k] and any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in r[k]):
                raise ValueError("group ID must use letters, digits, underscores or hyphens")
        peers = r["hard_negative_with"].split(";") if r["hard_negative_with"] else []
        if any(p not in names or p == r["sequence_name"] for p in peers):
            raise ValueError("invalid hard negative peer")
    return sorted(rows, key=lambda r: r["sequence_name"])


def review_ready(row):
    return (row["status"] == "accept" and row.get("identity_status") == "reviewed"
            and all(row[k] == "pass" for k in ("travel_suitcase", "quality", "view_diversity", "mask_quality"))
            and all(row[k].strip() for k in ("physical_group", "identity_evidence", "reviewer", "reviewed_at")))


def review_summary(rows):
    result = {s: sum(r["status"] == s for r in rows) for s in ("pending", "accept", "reject")}
    result["ready_sequences"] = sum(review_ready(r) for r in rows)
    result["ready_physical_groups"] = len({r["physical_group"] for r in rows if review_ready(r)})
    return result


def allocate(n, ratios):
    exact = [n * r for r in ratios]
    counts = [math.floor(v) for v in exact]
    for i in sorted(range(3), key=lambda i: (-(exact[i] - counts[i]), i))[:n - sum(counts)]:
        counts[i] += 1
    return counts


def build_splits(rows, config, ready=review_ready):
    # Alternate protocols supply their own explicit readiness predicate. The
    # legacy RGB+mask CLI keeps its original, stricter default unchanged.
    accepted = [r for r in rows if ready(r)]
    groups = defaultdict(list)
    for r in accepted:
        groups[r["physical_group"]].append(r)
    if len(groups) < 10:
        raise ValueError("human review pending: pilot needs at least 10 fully reviewed physical groups; candidate acceptance alone is insufficient")
    # Union confirmed identity groups linked by duplicate suspicion, never relabel them.
    # Suspicion can connect ready groups through a pending/rejected row. Keep those
    # relations for leakage checks without counting those rows as ready identities.
    parent = {g: g for g in set(groups) | {r["physical_group"] for r in rows if r["physical_group"]}}
    def find(g):
        while parent[g] != g:
            g = parent[g]
        return g
    duplicate = defaultdict(list)
    for r in rows:
        if r["duplicate_group"] and r["physical_group"]:
            duplicate[r["duplicate_group"]].append(r["physical_group"])
    for values in duplicate.values():
        for g in values[1:]:
            parent[find(g)] = find(values[0])
    units = defaultdict(list)
    for g in groups:
        units[find(g)].append(g)
    if any(len(v) > 1 for v in units.values()):
        raise ValueError("unresolved duplicate suspicion between physical groups; resolve or reject before split")
    ordered = sorted(groups, key=lambda g: (digest(f"{config['seed']}:{g}".encode()), g))
    counts = allocate(len(ordered), config["split_ratios"])
    result, start = {}, 0
    for split, count in zip(("train", "validation", "test"), counts):
        gs = ordered[start:start + count]; start += count
        if split != "train" and len(gs) < 2:
            raise ValueError("not enough known and unknown groups")
        n_unknown = 0 if split == "train" else max(1, math.floor(len(gs) * config["unknown_fraction"] + 0.5))
        for i, g in enumerate(gs):
            result[g] = {"split": split, "unknown": i < n_unknown,
                         "sequences": sorted(r["sequence_name"] for r in groups[g])}
    return result


def verify_records(root, records, splits=None):
    paths, hashes, roles = set(), {}, defaultdict(list)
    idx = indexes(root) if (root / "cache").exists() else None
    for r in records:
        if r["frame_type"] == "test_unseen":
            raise ValueError("hidden frame in manifest")
        if r["image"] in paths:
            raise ValueError("duplicate frame path")
        paths.add(r["image"])
        _, _, _, _, checks = pair_quality(root, r)
        if r.get("files") is not None and r["files"] != checks:
            raise ValueError("manifest file hashes/checkpoints changed")
        if idx is not None:
            for kind in ("image", "mask"):
                entry = idx.get(r[kind])
                check = checks[kind]
                if entry is None or check["archive"] != entry["archive"] or check["size"] != entry["uncompressed"] or check["crc32"] != entry["crc"]:
                    raise ValueError("file checkpoint differs from original central directory")
        h = checks["image"]["sha256"]
        if h in hashes:
            raise ValueError("identical RGB in selected manifest")
        hashes[h] = r["image"]
        if splits is not None:
            if (root / "review.json").exists() and r.get("review_sha256") is not None:
                if r["review_sha256"] != read_json(root / "review.json")["source_sha256"]:
                    raise ValueError("review changed since manifest was frozen")
            if r.get("review_status") != "accept" or r.get("identity_confirmed") is not True or r.get("identity_status") != "reviewed":
                raise ValueError("unreviewed final identity")
            g = r["physical_group"]
            if g not in splits or r["split"] != splits[g]["split"] or r["sequence_name"] not in splits[g]["sequences"]:
                raise ValueError("group split leakage")
            if r["unknown"] != splits[g]["unknown"] or r["role"] not in ("gallery", "query"):
                raise ValueError("unknown/role mismatch")
            if r["unknown"] and r["role"] == "gallery":
                raise ValueError("unknown group in gallery")
            roles[g].append(r["role"])
    if splits is not None:
        if set(roles) != set(splits):
            raise ValueError("split group missing data")
        sequence_owners = {}
        duplicate_owners = {}
        for g, info in splits.items():
            for s in info["sequences"]:
                if s in sequence_owners and sequence_owners[s] != g:
                    raise ValueError("sequence assigned to multiple groups")
                sequence_owners[s] = g
            rr = [r for r in records if r["physical_group"] == g]
            for r in rr:
                d = r.get("duplicate_group")
                if d and d in duplicate_owners and duplicate_owners[d] != r["split"]:
                    raise ValueError("duplicate group split leakage")
                if d:
                    duplicate_owners[d] = r["split"]
            if roles[g].count("gallery") != (0 if info["unknown"] else 3) or not 8 <= roles[g].count("query") <= 12:
                raise ValueError("gallery/query count mismatch")
            # Near duplicates are warnings requiring human inspection, exact bytes always fail above.
            by_sequence = defaultdict(list)
            for r in rr:
                by_sequence[r["sequence_name"]].append(r)
            ff = {f["image"]["path"]: f for f in metadata(root)} if (root / "suitcase/frame_annotations.jgz").exists() else {}
            fraction = read_json(root / "run-config.json")["minimum_time_fraction"] if (root / "run-config.json").exists() else 0.05
            for sequence, selected in by_sequence.items():
                source_times = [f["frame_timestamp"] for f in ff.values() if f["sequence_name"] == sequence
                                and (f.get("meta") or {}).get("frame_type") != "test_unseen"]
                if source_times:
                    gap = (max(source_times) - min(source_times)) * fraction
                    times = sorted(r["timestamp"] for r in selected)
                    if any(b - a + 1e-9 < gap for a, b in zip(times, times[1:])):
                        raise ValueError("adjacent frame leakage")
    return {"pairs": len(records), "rgb": len(records), "masks": len(records), "crc_sha_decode": "passed",
            "split_leakage": "passed" if splits is not None else "not_run_pending_human_review"}


def command(args):
    root = args.data_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = read_json(args.config)
    validate_config(config)
    lock = root / getattr(args, "lock_file", "download.lock")
    if args.command == "recover-lock":
        pid = read_json(lock)["pid"]
        if not args.confirm_stale:
            raise ValueError("use --confirm-stale only after checking the previous process has stopped")
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            lock.unlink(); print("stale lock removed"); return
        raise ValueError("lock process still exists; refuse removal")
    config_path = root / "run-config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("configuration changed; use a new data root")
    save_json(config_path, config)
    if args.command == "preflight":
        disk = shutil.disk_usage(root)
        worker(root, config, "index", urls=[read_json(REPO / "CO3Dv2_Suitcase_Evidence/links.json")["full"]["suitcase"][0]])
        save_json(root / "environment.json", {"system": platform.system(), "machine": platform.machine(),
                  "execution_environment": "local_macos" if platform.system() == "Darwin" else "unconfirmed",
                  "free_bytes": disk.free, "range_access": "passed", "cross_session_persistence": "not_verified",
                  "data_root": str(root), "python": platform.python_version(),
                  "node": subprocess.check_output(["node", "--version"], text=True).strip()})
        print(json.dumps(read_json(root / "environment.json"), sort_keys=True))
    elif args.command == "metadata":
        if getattr(args, "reuse_cache_from", None):
            reuse_cache(root, args.reuse_cache_from, config)
        urls = read_json(REPO / "CO3Dv2_Suitcase_Evidence/links.json")["full"]["suitcase"]
        worker(root, config, "index", urls=urls)
        if (root / "cache-reuse.json").exists():
            reuse = read_json(root / "cache-reuse.json")
            reuse["server_identity_recheck"] = "passed"
            save_json(root / "cache-reuse.json", reuse)
        idx = indexes(root)
        names = ["suitcase/frame_annotations.jgz", "suitcase/sequence_annotations.jgz", "suitcase/LICENSE"]
        worker(root, config, "metadata-zip", url=urls[0])
        with zipfile.ZipFile(root / "cache/suitcase_000.zip") as archive:
            for name in names:
                data = archive.read(name)  # zipfile checks each member CRC32.
                e = idx[name]
                if len(data) != e["uncompressed"] or zlib.crc32(data) != e["crc"]:
                    raise ValueError("metadata CRC/size mismatch")
                target = safe_path(root, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                save_json(str(target) + ".verified.json", {"archive": e["archive"], "size": len(data),
                          "crc32": e["crc"], "sha256": digest(data)})
        frames = metadata(root)
        sequences = json.loads(gzip.decompress((root / "suitcase/sequence_annotations.jgz").read_bytes()))
        expected = {f["image"]["path"] for f in frames}
        observed = {n for n in idx if "/images/" in n and n.endswith(".jpg")}
        if expected != observed or len(expected) != len(frames):
            raise ValueError("metadata/archive RGB mismatch")
        masks = {f["mask"]["path"] for f in frames if f.get("mask")}
        if len(masks) != len(frames) or not masks.issubset(idx):
            raise ValueError("metadata/archive mask mismatch")
        metadata_archive = read_json(root / "cache/suitcase_000.zip.directory.json")
        save_json(root / "metadata-audit.json", {"frames": len(frames), "sequences": len(sequences),
                  "non_hidden": sum((f.get("meta") or {}).get("frame_type") != "test_unseen" for f in frames),
                  "rgb_path_difference": len(expected ^ observed), "mask_paths": len(masks),
                  "release": config["release"], "metadata_zip_sha256": digest((root / "cache/suitcase_000.zip").read_bytes()),
                  "phase1_expected_zip_sha256": config["metadata_sha256"],
                  "metadata_archive": {k: v for k, v in metadata_archive.items() if k != "entries"}})
    elif args.command == "preview":
        idx = indexes(root)
        frames = metadata(root)
        if set(config.get("excluded_sequences", [])) - {f["sequence_name"] for f in frames}:
            raise ValueError("excluded sequence ID not present in metadata")
        grouped = candidates(frames, idx, config)
        records, summary = choose_preview(grouped, idx, config)
        save_json(root / "preview-selection.json", records)
        save_json(root / "candidate-summary.json", summary)
        download_records(root, config, records, args.stop_after)
        enriched = contact_sheets(root, records)
        with (root / "preview-manifest.jsonl").open("w") as stream:
            for r in enriched:
                stream.write(json.dumps({**r, "release": config["release"], "review_status": "pending",
                                         "identity_confirmed": False, "split": None}, sort_keys=True) + "\n")
        make_review(root / "review.csv", {r["sequence_name"] for r in records})
        save_json(root / "preview-verification.json", verify_records(root, records))
    elif args.command == "review-import":
        names = set(read_json(root / "candidate-summary.json")["selected_sequences"])
        rows = load_review(args.review_csv, names)
        sources = [{"batch": root.name, "csv_sha256": digest(args.review_csv.read_bytes()), "sequences": sorted(names)}]
        for source in getattr(args, "include_batch", []) or []:
            source = source.resolve()
            if source == root or any((source / n).exists() for n in ("cli.lock", "download.lock")):
                raise ValueError("included batch must be different and unlocked")
            if read_json(source / "run-config.json")["release"] != config["release"]:
                raise ValueError("included review release mismatch")
            prior_names = set(read_json(source / "candidate-summary.json")["selected_sequences"])
            if names & prior_names:
                raise ValueError("duplicate sequence IDs in review batches")
            prior_csv = source / "review.csv"
            rows.extend(load_review(prior_csv, prior_names))
            sources.append({"batch": source.name, "csv_sha256": digest(prior_csv.read_bytes()), "sequences": sorted(prior_names)})
            names.update(prior_names)
        rows = sorted(rows, key=lambda r: r["sequence_name"])
        if getattr(args, "candidate_only", False):
            if any(r["identity_status"] != "pending" or any(r[k] for k in
                   ("physical_group", "duplicate_group", "hard_negative_with")) for r in rows):
                raise ValueError("candidate-only review must keep identity pending and group/negative fields empty")
        source_hash = sources[0]["csv_sha256"] if len(sources) == 1 else digest(json.dumps(sorted(sources, key=lambda s: s["batch"]), sort_keys=True).encode())
        save_json(root / "review.json", {"source_sha256": source_hash, "sources": sources, "rows": rows})
        print(json.dumps(review_summary(rows)))
    elif args.command == "reconsider":
        current = read_json(root / "review.json")["rows"]
        selected = set(args.sequences)
        pending = {r["sequence_name"] for r in current if r["status"] == "pending"}
        if not selected or not selected.issubset(pending):
            raise ValueError("reconsider requires pending candidates from current review")
        idx = indexes(root)
        grouped = candidates(metadata(root), idx, config)
        old = read_json(root / "preview-selection.json")
        records = []
        for s in sorted(selected):
            previous = [r for r in old if r["sequence_name"] == s]
            alternatives = alternative_frames(grouped[s], previous, config["preview_frames"], config["minimum_time_fraction"])
            records.extend(frame_record(f, idx, "reconsideration") for f in alternatives)
        output = root / "reconsideration"
        save_json(output / "selection.json", records)
        download_records(root, config, records)
        contact_sheets(root, records, output)
        save_json(output / "verification.json", {**verify_records(root, records), "human_review": "pending",
                                                "original_preview_unchanged": True})
    elif args.command == "quality-search":
        rows = read_json(root / "review.json")["rows"]
        selected = set(args.sequences)
        pending = {r["sequence_name"] for r in rows if r["status"] == "pending"}
        if not selected or len(selected) > 6 or not selected.issubset(pending) or not 6 <= args.pool_frames <= 18:
            raise ValueError("quality-search requires 1-6 pending sequences and a 6-18 frame pool")
        idx = indexes(root)
        grouped = candidates(metadata(root), idx, config)
        output = root / "quality-search"
        pool_path = output / "pool-selection.json"
        search_config = {"sequences": sorted(selected), "pool_frames": args.pool_frames}
        if (output / "search-config.json").exists():
            if read_json(output / "search-config.json") != search_config:
                raise ValueError("quality-search inputs changed; preserve prior output and use a new root")
            pool = read_json(pool_path)
        else:
            pool = []
            for s in sorted(selected):
                available = [f for f in grouped[s] if not safe_path(root, f["image"]["path"]).exists()]
                if len(available) < args.pool_frames:
                    raise ValueError("not enough unseen frames for quality search")
                span = grouped[s][-1]["frame_timestamp"] - grouped[s][0]["frame_timestamp"]
                available_span = available[-1]["frame_timestamp"] - available[0]["frame_timestamp"]
                chosen = representative(available, args.pool_frames, span * config["minimum_time_fraction"] / available_span)
                pool.extend(frame_record(f, idx, "quality_search") for f in chosen)
            save_json(pool_path, pool)
            save_json(output / "search-config.json", search_config)
        download_records(root, config, pool)
        spans = {s: grouped[s][-1]["frame_timestamp"] - grouped[s][0]["frame_timestamp"] for s in selected}
        best, ranking = rank_quality_frames(root, pool, config["preview_frames"], spans, config["minimum_time_fraction"])
        save_json(output / "ranking.json", ranking)
        save_json(output / "selection.json", best)
        contact_sheets(root, best, output)
        contact_sheets(root, ranking["ranked"], output / "pool")
        save_json(output / "verification.json", {**verify_records(root, best), "pool_pairs": len(pool),
                  "pool_decode_rejections": len(ranking["rejected"]), "human_review": "pending",
                  "review_csv_changed": False, "quality_pass_assigned": False})
    elif args.command == "compare":
        other = args.against_root.resolve()
        if other == root or any((other / n).exists() for n in ("cli.lock", "download.lock")):
            raise ValueError("comparison source must be a different unlocked data root")
        incoming, previous = read_json(root / "quality.json"), read_json(other / "quality.json")
        verify_records(root, incoming)
        verify_records(other, previous)
        accepted = {r["sequence_name"] for r in read_json(other / "review.json")["rows"] if r["status"] == "accept"}
        proposals = []
        for a in incoming:
            for b in previous:
                distance = bin(int(a["quality_metrics"]["dhash"], 16) ^ int(b["quality_metrics"]["dhash"], 16)).count("1")
                exact = a["files"]["image"]["sha256"] == b["files"]["image"]["sha256"]
                if exact or distance <= 6:
                    proposals.append({"new_image": a["image"], "previous_image": b["image"], "dhash_distance": distance,
                                      "exact_rgb_duplicate": exact, "previous_candidate_accepted": b["sequence_name"] in accepted,
                                      "identity_confirmed": False})
        names = {r["sequence_name"] for r in incoming}
        prior_names = {r["sequence_name"] for r in previous}
        save_json(root / "cross-batch-comparison.json", {"against_batch": other.name, "shared_sequence_ids": sorted(names & prior_names),
                  "exact_duplicate_pairs": sum(p["exact_rgb_duplicate"] for p in proposals),
                  "proposals": proposals, "physical_duplicates": "unconfirmed_requires_human_review"})
        # Put accepted previous candidates next to all new candidates for global manual comparison.
        tiles = []
        for label, source, entries in (("previous candidate", other, [r for r in previous if r["sequence_name"] in accepted]),
                                       ("new pending", root, incoming)):
            for s in sorted({r["sequence_name"] for r in entries}):
                r = next(r for r in entries if r["sequence_name"] == s)
                rgb, _ = validate_file(source, r["image"])
                tile = Image.new("RGB", (300, 240), "white")
                tile.paste(ImageOps.contain(rgb.convert("RGB"), (292, 195)), (4, 4))
                ImageDraw.Draw(tile).text((4, 201), f"{label}\n{s}", fill="black", font=ImageFont.load_default())
                tiles.append(tile)
        sheet = Image.new("RGB", (1200, math.ceil(len(tiles) / 4) * 240), "white")
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i % 4) * 300, (i // 4) * 240))
        sheet.save(root / "contact-sheets/cross-batch-overview.jpg", quality=88)
    elif args.command in ("select", "download", "split"):
        rows = read_json(root / "review.json")["rows"]
        splits = build_splits(rows, config)
        if args.command == "select":
            idx = indexes(root)
            grouped = candidates(metadata(root), idx, config)
            records = []
            for g, info in sorted(splits.items()):
                # A confirmed multi-sequence group contributes one deterministic representative session.
                s = info["sequences"][0]
                review = next(r for r in rows if r["sequence_name"] == s)
                chosen = representative(grouped[s], config["query_frames"] + (0 if info["unknown"] else 3), config["minimum_time_fraction"])
                for i, f in enumerate(chosen):
                    records.append(frame_record(f, idx, "gallery" if not info["unknown"] and i < 3 else "query",
                                   physical_group=g, duplicate_group=review["duplicate_group"], split=info["split"],
                                   unknown=info["unknown"], review_status="accept", identity_confirmed=True,
                                   identity_status="reviewed"))
            save_json(root / "selected.json", records)
            save_json(root / "proposed-splits.json", splits)
        elif args.command == "download":
            records = read_json(root / "selected.json")
            download_records(root, config, records, args.stop_after)
            contact_sheets(root, records)
            # New frames require human approval before final manifest promotion.
            print("Final selected-frame sheets need human approval via split --frames-reviewed.")
        else:
            if not args.frames_reviewed:
                raise ValueError("selected-frame review required; use --frames-reviewed after human inspection")
            if read_json(root / "proposed-splits.json") != splits:
                raise ValueError("review changed; rerun select")
            records = read_json(root / "selected.json")
            verify_records(root, records, splits)
            enriched = contact_sheets(root, records)
            for r in enriched:
                r.update(release=config["release"], config_sha256=digest(args.config.read_bytes()),
                         review_sha256=read_json(root / "review.json")["source_sha256"], selected_frames_reviewed=True)
            save_json(root / "splits.json", splits)
            with (root / "manifest.jsonl").open("w") as stream:
                for r in enriched:
                    stream.write(json.dumps(r, sort_keys=True) + "\n")
            # Keep hard negatives as human annotations and report per-split availability.
            pairs = set()
            seq_to_g = {s: g for g, v in splits.items() for s in v["sequences"]}
            for r in rows:
                for peer in r["hard_negative_with"].split(";") if r["hard_negative_with"] else []:
                    a, b = seq_to_g.get(r["sequence_name"]), seq_to_g.get(peer)
                    if a and b and a != b and splits[a]["split"] == splits[b]["split"]:
                        pairs.add(tuple(sorted((a, b))))
            save_json(root / "hard-negatives.json", [{"groups": list(p), "split": splits[p[0]]["split"]} for p in sorted(pairs)])
    elif args.command == "verify":
        final = (root / "manifest.jsonl").exists()
        records = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()] if final else read_json(root / "preview-selection.json")
        result = verify_records(root, records, read_json(root / "splits.json") if final else None)
        result["human_review"] = "completed" if final else "pending"
        if (root / "review.json").exists():
            summary = review_summary(read_json(root / "review.json")["rows"])
            result["candidate_review"] = summary
            if not final and summary["accept"] + summary["reject"]:
                result["human_review"] = "partial_pending_quality_identity"
        save_json(root / "verification.json", result)
        print(json.dumps(result, sort_keys=True))
    elif args.command == "export":
        if (root / "download.lock").exists():
            raise ValueError("cannot export while downloader is active")
        dest = args.destination.resolve()
        if dest.exists() or dest == root or dest.is_relative_to(root):
            raise ValueError("export destination must be new and outside source root")
        files = {str(p.relative_to(root)): digest(p.read_bytes()) for p in root.rglob("*")
                 if p.is_file() and p.name not in ("download.lock", "cli.lock", "worker-job.json", "export.json")
                 and not p.name.startswith("worker-job-") and not p.name.endswith(".part")}
        needed = sum((root / name).stat().st_size for name in files)
        if shutil.disk_usage(dest.parent).free - needed < config["reserve_bytes"]:
            raise ValueError("export disk reserve insufficient")
        for name in files:
            source, target = safe_path(root, name), safe_path(dest, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            if digest(target.read_bytes()) != files[name]:
                raise ValueError("export hash mismatch")
        save_json(dest / "restore-inventory.json", files)
        save_json(root / "export.json", {"files": len(files), "bytes": needed, "sha256_copy_check": "passed",
                  "destination": str(dest), "cross_session_persistence": "not_verified"})
        print(json.dumps(read_json(root / "export.json"), sort_keys=True))
    elif args.command == "snapshot":
        dest = args.destination.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        # Explicit allowlist: never include media, metadata ZIP, full index or worker jobs.
        allowed = ["environment.json", "metadata-audit.json", "candidate-summary.json", "view-diversity.json",
                   "preview-verification.json", "verification.json", "export.json", "transfer.json",
                   "preview-manifest.jsonl", "manifest.jsonl", "splits.json", "hard-negatives.json",
                   "review.json", "duplicate-proposals.json", "run-config.json", "cache-reuse.json", "cross-batch-comparison.json"]
        for name in allowed:
            if (root / name).exists():
                if name in ("environment.json", "export.json"):
                    value = read_json(root / name)
                    for key in ("data_root", "destination"):
                        if key in value:
                            absolute = Path(value[key]).resolve()
                            value[key] = str(absolute.relative_to(REPO)) if absolute.is_relative_to(REPO) else "<external-data-root>"
                    save_json(dest / name, value)
                else:
                    shutil.copy2(root / name, dest / name)
        # Preserve a human's existing tracked CSV; snapshot never overwrites it.
        if (root / "review.csv").exists() and not (dest / "review.csv").exists():
            shutil.copy2(root / "review.csv", dest / "review.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO / "datasets/co3dv2-pilot")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "metadata", "preview", "review-import", "reconsider", "quality-search", "compare", "select", "download", "split", "verify", "export", "snapshot", "recover-lock"):
        sub = subs.add_parser(name)
        if name in ("preview", "download"):
            sub.add_argument("--stop-after", type=int)
        if name == "review-import":
            sub.add_argument("--review-csv", type=Path, required=True)
            sub.add_argument("--include-batch", type=Path, action="append", default=[], help="merge another batch's current review.csv without changing it")
            sub.add_argument("--candidate-only", action="store_true", help="require pending identity and empty group/negative fields")
        if name == "metadata":
            sub.add_argument("--reuse-cache-from", type=Path)
        if name in ("reconsider", "quality-search"):
            sub.add_argument("--sequences", nargs="+", required=True)
        if name == "quality-search":
            sub.add_argument("--pool-frames", type=int, default=12)
        if name == "compare":
            sub.add_argument("--against-root", type=Path, required=True)
        if name == "split":
            sub.add_argument("--frames-reviewed", action="store_true", help="human confirms final frame sheets")
        if name in ("export", "snapshot"):
            sub.add_argument("--destination", type=Path, required=True)
        if name == "recover-lock":
            sub.add_argument("--confirm-stale", action="store_true")
            sub.add_argument("--lock-file", choices=("download.lock", "cli.lock"), default="download.lock")
    args = parser.parse_args()
    lock_file = None
    acquired = False
    try:
        if args.command != "recover-lock":
            args.data_root.mkdir(parents=True, exist_ok=True)
            lock_file = args.data_root / "cli.lock"
            with lock_file.open("x") as stream:
                json.dump({"pid": os.getpid()}, stream)
            acquired = True
        command(args)
    except FileExistsError as exc:
        print(f"Error: active/stale CLI lock: {exc}", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if acquired:
            lock_file.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
