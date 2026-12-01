"""Seal reviewed continuation inputs without opening old evaluation images."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

from last2_continuation_audit import ROOT, V2, LOCK_SHA, read_csv, read_json, sha256_file

sys.path.insert(0, str(ROOT))
from local_finetuning import write_json
from phase8_open_set import gallery_protocol
from v2_data import _file, load_v2_dataset, read_v2_image

OLD_SOURCE = ROOT / "datasets/phase7-v2-source"
UPLOAD = ROOT / "carrier-runs/image-upload-2026-11-25"
NEW_SOURCE = UPLOAD / "new-originals"
PREFLIGHT = ROOT / "carrier-runs/last2-continuation-2026-12-01"
PRE_EVIDENCE = ROOT / "experiments/last2-continuation-2026-12-01/preflight.json"
SOURCE_ROOTS = {"v2": OLD_SOURCE, "added": NEW_SOURCE}
REVIEWED_CROP = "00535fe89fc62335b50e1e1d48dca58c5048833815b5c4213d043c8fd99d2432"


def counts(rows):
    return {"images": len(rows), "ids": len({r["source_label"] for r in rows}),
            "origin": dict(Counter(r.get("origin", "v2") for r in rows))}


def group_rows(rows):
    out = defaultdict(list)
    for row in rows:
        out[row["source_label"]].append(row)
    return out


def protected_labels(dataset):
    configuration = dataset.protocol
    held = set(configuration["reserved_source_labels"])
    held |= {r["source_label"] for r in dataset.rows_for("validation", "test")}
    held |= {r["source_label"] for r in read_csv(V2 / "split-assignment-plan.csv")
             if r["partition"] in ("validation", "test")}
    groups = configuration["leakage_groups"]
    keys = {groups[label] for label in held}
    return held | {label for label, group in groups.items() if group in keys}


def check_partition(train, val, proxy, blocked, protected):
    for key in ("source_label", "raw_sha256", "pixel_sha256", "view_group", "leakage_group"):
        sets = [{r[key] for r in split} for split in (train, val, proxy)]
        if any(sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError(f"Partition overlap on {key}")
    for split, expected in ((train, "train"), (val, "validation"), (proxy, "proxy")):
        if any(r["partition"] != expected for r in split):
            raise ValueError("Invalid partition tag")
        for key in ("raw_sha256", "pixel_sha256"):
            if len({r[key] for r in split}) != len(split):
                raise ValueError(f"Repeated media {key} within {expected}")
    if any(r["source_label"] in blocked or r["role"] != "train" for r in train):
        raise ValueError("Excluded label in Train")
    for r in train + proxy:
        if any(r[key] in protected[key] for key in ("raw_sha256", "pixel_sha256")):
            raise ValueError("Protected image/hash found")
    if any(r.get("crop") for r in val + proxy):
        raise ValueError("Evaluation crop policy changed")
    pg = group_rows(proxy)
    if not pg:
        raise ValueError("Empty Proxy split")
    for group in pg.values():
        roles = Counter(r["role"] for r in group)
        known = roles["gallery"] == 2 and roles["query_known"] >= 1 and len(group) == 2 + roles["query_known"]
        unknown = roles["query_unknown"] == len(group)
        if (not known and not unknown) or len({r["view_group"] for r in group}) != len(group):
            raise ValueError("Invalid Proxy Gallery/Query roles")
    if not any(r["role"] == "query_known" for r in proxy) or not any(r["role"] == "query_unknown" for r in proxy):
        raise ValueError("Proxy requires both Query populations")
    if any(len({r["view_group"] for r in group}) < 2 for group in group_rows(train).values()):
        raise ValueError("Train ID lacks distinct positive views")


def evidence(dataset):
    report = read_json(PRE_EVIDENCE)
    audit = PREFLIGHT / "intake-audit.json"
    review_file = PREFLIGHT / "label-review/group-review.json"
    receipts_file = UPLOAD / "upload-receipts-final.json"
    for p in (audit, review_file):
        assert sha256_file(p) == report["local_run_evidence_sha256"][p.relative_to(PREFLIGHT).as_posix()]
    review = read_json(review_file)
    assert sha256_file(receipts_file) == review["source_inventory_sha256"]
    approved = {r["candidate_id"]: r for r in review["groups"]
                if r["contact_sheet_reviewed"] and r["specified_issues"] is None}
    flagged = {r["candidate_id"] for r in review["groups"] if r["specified_issues"] is not None}
    assert len(flagged) == 33 and len(approved) == 71
    old_near = UPLOAD / "existing-perceptual-review.json"
    review_records = read_json(old_near)
    assert dict(Counter(r["status"] for r in review_records)) == report["intake"]["duplicate_scan"]["previous_existing_visual_reviews"]
    duplicate_ids = {r[side].split("/")[0] for r in review_records
                     if r["status"] != "retain_distinct_view_or_object"
                     for side in ("left_path", "right_path")}
    assert all(r["decision"] == "retain_distinct_views" for r in read_json(UPLOAD / "near-candidates.json"))
    held = protected_labels(dataset)
    groups = dataset.protocol["leakage_groups"]
    affected = {groups[label] for label in duplicate_ids}
    related = {label for label, group in groups.items() if group in affected}
    blocked = held | related | flagged
    protect = [r for r in read_csv(V2 / "curation.csv") if r["source_label"] in held]
    banned = {key: {r[key] for r in protect if r[key]} | set(dataset.protocol["reserved_" + key])
              for key in ("raw_sha256", "pixel_sha256")}
    return approved, flagged, blocked, banned, related, (audit, review_file, receipts_file, old_near)


def prepare(output):
    v2 = load_v2_dataset(V2, OLD_SOURCE, expected_lock_sha256=LOCK_SHA, repository_root=ROOT, verify_images=False)
    approved, flagged, blocked, banned, duplicate_ids, inputs = evidence(v2)
    upload_rows = read_json(inputs[2])
    source_group_owners = defaultdict(set)
    for item in upload_rows:
        source_group_owners[item["group"]].add(item["carrier"])
    if any(len(ids) != 1 for ids in source_group_owners.values()):
        raise ValueError("Source series crosses upload IDs")
    added = []
    for item in upload_rows:
        label = item["carrier"]
        if label not in approved or label in blocked:
            continue
        relative = Path(item["path"]).resolve().relative_to(NEW_SOURCE.resolve()).as_posix()
        added.append({"source_label": label, "relative_path": relative, "origin": "added",
                      "raw_sha256": item["sha256"], "pixel_sha256": item["pixel_sha256"],
                      "bytes": item["bytes"], "frame_count": 1, "frame_policy": "single_frame",
                      "view_group": "new-view:" + item["sha256"],
                      "leakage_group": "added:" + item["group"], "crop": None})
    added_groups = group_rows(added)
    for label, group in added_groups.items():
        if len(group) != approved[label]["files"] or len(group) < 3:
            raise ValueError("Reviewed cohort differs from upload evidence")
    # Deterministic selection solely on stable IDs, before model scores.
    ordered = sorted(added_groups, key=lambda label: hashlib.sha256(f"mycarrier-proxy-v1:{label}".encode()).digest())
    known, unknown = set(ordered[:16]), set(ordered[16:24])
    if len(known) != 16 or len(unknown) != 8 or len(ordered) - 24 < 4:
        raise ValueError("Insufficient reviewed upload groups")
    old_train = [dict(r, origin="v2", crop=None) for r in v2.rows_for("train") if r["source_label"] not in blocked]
    val = v2.rows_for("validation")  # canonical order and metadata for the verified baseline cache
    crop = next(r["roi"] for r in read_json(PREFLIGHT / "roi-probe/rows.json") if r["raw_sha256"] == REVIEWED_CROP)
    assert crop["source_sha256"] == REVIEWED_CROP
    crop_rows = [r for r in old_train if r["raw_sha256"] == REVIEWED_CROP]
    assert len(crop_rows) == 1
    crop_rows[0]["crop"] = crop  # reviewed C295 body; substantial background in original
    train = list(old_train)
    proxy = []
    for label in ordered:
        group = sorted(added_groups[label], key=lambda r: r["raw_sha256"])
        if label in known or label in unknown:
            proxy.extend(dict(r, partition="proxy", role=(
                "query_unknown" if label in unknown else "gallery" if i < 2 else "query_known"))
                for i, r in enumerate(group))
        else:
            train.extend(dict(r, partition="train", role="train") for r in group)
    check_partition(train, val, proxy, blocked, banned)
    overview = {"train": counts(train), "validation": counts(val), "proxy": counts(proxy),
                "proxy_roles": dict(Counter(r["role"] for r in proxy)),
                "proxy_gallery_ids": len(known), "proxy_unknown_ids": len(unknown),
                "new_flagged_folders_excluded": len(flagged), "duplicate_or_near_repeat_related_ids": len(duplicate_ids),
                "protected_id_folders": len(protected_labels(v2)), "explicit_train_crops": 1,
                "old_train_rows_excluded": len(v2.rows_for("train")) - len(old_train)}
    split = {"version": "mycarrier-last2-continuation-proxy-v1", "v2_lock_sha256": LOCK_SHA,
             "review_evidence_sha256": {p.name: sha256_file(p) for p in inputs},
             "split_code_sha256": sha256_file(Path(__file__)),
             "overview": overview, "val_gallery": gallery_protocol(val, "reduced_mean2"),
             "protocol": {"proxy_labels": "visually reviewed same-folder group; physical identity and upstream source not verified",
                          "training_contrast": "P4K2 fully covered masked SupCon; no admitted cross-ID hard labels",
                          "preprocessing": "v2 resize256/224; source-bound C295 body crop in Train only",
                          "selection": "Validation FPIR cap .05, min FNIR then max mAP/top1 then earlier epoch",
                          "proxy_known": "two minimum raw SHA gallery photos, rest query",
                          "fpir_thresholds": "Validation only, freeze both before Proxy",
                          "real_airport_videos": "regression_only"},
             "train_rows": train, "validation_rows": val, "proxy_rows": proxy}
    write_json(output, split)
    print({"manifest_sha256": sha256_file(output), **overview}, flush=True)


def read_media(row, approved_frames):
    source = SOURCE_ROOTS[row.get("origin", "v2")]
    if source == NEW_SOURCE:
        from services.carrier_service.images import decode_image
        path = _file(source, row["relative_path"])
        if (path.suffix.lower() != ".webp" or row["frame_policy"] != "single_frame"
                or row["frame_count"] != 1 or row.get("crop") or path.stat().st_size != row["bytes"]):
            raise ValueError("Unexpected reviewed upload media")
        with decode_image(path.read_bytes()) as decoded:
            if (decoded.original_format != "WEBP" or decoded.raw_sha256 != row["raw_sha256"]
                    or decoded.pixel_sha256 != row["pixel_sha256"]):
                raise ValueError("Reviewed upload raw/pixel identity differs")
            return decoded.image.copy()
    rgb = read_v2_image(source, row, approved_frame0_raw_sha256=approved_frames)
    if not row.get("crop"):
        return rgb
    from services.carrier_service.images import DecodedImage
    from services.carrier_service.roi import prepare_roi
    with rgb:
        decoded = DecodedImage(rgb, row["raw_sha256"], row["pixel_sha256"], "RGB", *rgb.size, int(row["bytes"]), 0.)
        cropped, meta = prepare_roi(decoded, {"source_sha256": row["raw_sha256"], "box": row["crop"]["box"]})
        if meta != row["crop"]:
            cropped.close()
            raise ValueError("Reviewed crop bytes or policy changed")
        return cropped


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.output)
