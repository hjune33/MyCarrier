"""Read-only intake audit for Last2 continuation using the verified Drive inventory."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from unicodedata import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dinov2-carrier-baseline"))
from v2_data import load_v2_dataset, sha256_file

LOCK_SHA = "519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3"
INVENTORY_SHA = "3ac9269b8dc8739426c2d6e17cbd45737ca3dcc4a108e08e4f51d672365e3799"
V2 = ROOT / "audits/2026-11-18/v2-finalization"
FIELDS = ("title", "mime_type", "size", "relative", "parent_id", "file_or_folder", "modified_time")


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Repeated {key}")
    return result


def compare_listings(before, current):
    root_id = before["root"]["id"]
    if current["root_id"] != root_id or not before["complete"]:
        raise ValueError("The folder or historical coverage differs")
    children = {r["id"]: r for r in before["children"]}
    top = {r["id"]: dict(r, relative=r["title"], parent_id=root_id)
           for r in before["root_children"]}
    old = children | top  # Historical listing also includes root-level MOVs as children.
    new = index(current["entries"], "id")
    changed = sorted(
        key for key in old.keys() & new.keys()
        if any(old[key].get(field) != new[key].get(field) for field in FIELDS)
    )
    return new, dict(added=sorted(new.keys() - old.keys()),
                     removed=sorted(old.keys() - new.keys()), changed=changed)


def audit(prior, current, source_root):
    mirror, differences = compare_listings(read_json(prior / "drive-after.json"), read_json(current))
    if any(differences.values()):
        raise ValueError("Refresh affected files and hashes before reusing the inventory")
    manifest = prior / "reports/whole-folder-inventory.csv"
    if sha256_file(manifest) != INVENTORY_SHA:
        raise ValueError("Historical verified inventory SHA differs")
    raw_rows = read_csv(manifest)
    rows_by_drive_id = index(raw_rows, "drive_id")
    if set(rows_by_drive_id) != {k for k, r in mirror.items() if r["file_or_folder"] != "folder"}:
        raise ValueError("Inventory does not cover all current files")
    images = [r for r in raw_rows if r["decode_status"] == "ok"]
    if len(images) + sum(r["decode_status"] == "video_byte_hash_only" for r in raw_rows) != len(raw_rows):
        raise ValueError("Unreadable inventory file")
    normalized_paths = 0
    for r in raw_rows:
        m = mirror[r["drive_id"]]
        if (normalize("NFC", r["relative_path"]) != normalize("NFC", m["relative"])
                or int(r["bytes"]) != int(m["size"])):
            raise ValueError("Inventory source path or size differs")
        normalized_paths += r["relative_path"] != m["relative"]
    same_name = Counter(normalize("NFC", r["relative_path"]) for r in images)

    v2 = load_v2_dataset(V2, source_root, expected_lock_sha256=LOCK_SHA,
                         repository_root=ROOT, verify_images=False)
    protocol = v2.protocol
    memberships = {part: v2.rows_for(part) for part in ("train", "validation", "test")}
    curation = index(read_csv(V2 / "curation.csv"), "relative_path")
    v2_originals = {}
    aliased = 0
    for r in v2.rows:
        c = curation[r["relative_path"]]
        old = rows_by_drive_id[c["drive_file_id"]]
        path = Path(old["relative_path"])
        canonical = normalize("NFC", path.as_posix())
        alternate = normalize("NFC", path.with_name(path.stem + "__" + old["drive_id"] + path.suffix).as_posix())
        locked_path = normalize("NFC", r["relative_path"])
        if (old["sha256"] != r["raw_sha256"] or int(old["bytes"]) != int(r["bytes"])
                or locked_path not in {canonical, alternate}):
            raise ValueError("Locked v2 member does not match the historical readback")
        aliased += locked_path != canonical
        v2_originals[r["relative_path"]] = old
    holdout = set(protocol["reserved_source_labels"])
    holdout.update(r["source_label"] for part in ("validation", "test") for r in memberships[part])
    holdout.update(r["source_label"] for r in read_csv(V2 / "split-assignment-plan.csv")
                   if r["partition"] in ("validation", "test"))
    component = protocol["leakage_groups"]
    held_components = {component[label] for label in holdout}
    holdout.update(label for label, key in component.items() if key in held_components)
    protected = [r for r in images if r["relative_path"].split("/", 1)[0] in holdout]
    raw_protected = {r["sha256"] for r in protected} | set(protocol["reserved_raw_sha256"])
    audit_pixel_protected = {r["pixel_sha256"] for r in protected}

    train = memberships["train"]
    for r in train:
        old = v2_originals[r["relative_path"]]
        if (r["source_label"] in holdout or r["raw_sha256"] in raw_protected
                or old["pixel_sha256"] in audit_pixel_protected):
            raise ValueError("Train overlaps the protected registry")
        with v2.read(r):
            pass  # Verifies the original raw/RGB SHA and approved frame policy.

    additions = read_json(prior / "upload-receipts-final.json")
    for r in additions:
        path = normalize("NFC", f'{r["carrier"]}/session01/{r["name"]}')
        old = rows_by_drive_id[r["id"]]
        if (normalize("NFC", old["relative_path"]) != path or old["sha256"] != r["sha256"]
                or old["pixel_sha256"] != r["pixel_sha256"]):
            raise ValueError("New upload differs from the historical byte readback")
        if sha256_file(Path(r["path"])) != r["sha256"]:
            raise ValueError("Local new image SHA differs")

    # Audit-pixel and v2-pixel hashes use different framing. Compare each in its own domain.
    audit_image_ids = {r["id"] for r in additions}
    protected_ids = {r["drive_id"] for r in protected}
    exact_new = sum(r["sha256"] in raw_protected or r["pixel_sha256"] in audit_pixel_protected
                    or r["carrier"] in holdout for r in additions)
    near = []
    present = [(r, int(r["phash"], 16)) for r in images]
    for i, (left, a) in enumerate(present):
        for j in range(i):
            right, b = present[j]
            d = (a ^ b).bit_count()
            if d <= 6:
                near.append((left["drive_id"], right["drive_id"], d))
    near_cross_held = sum((a in audit_image_ids and b in protected_ids)
                          or (b in audit_image_ids and a in protected_ids) for a, b, _ in near)
    prior_review = read_json(prior / "existing-perceptual-review.json")
    return {
        "source_sha256": {"current_listing": sha256_file(current), "verified_drive_inventory": INVENTORY_SHA,
                          "v2_lock": v2.lock_sha256},
        "drive": {"entries": len(mirror), "files": len(raw_rows), "images": len(images),
                  "videos": len(raw_rows) - len(images), "no_metadata_delta": True,
                  "cross_manifest_unicode_normalization_matches": normalized_paths,
                  "v2_same_name_drive_id_aliases_verified": aliased,
                  "remote_bytes_redownloaded_this_run": 0},
        "duplicate_scan": {"raw_duplicate_groups": sum(n > 1 for n in Counter(r["sha256"] for r in raw_rows).values()),
                           "pixel_duplicate_groups": sum(n > 1 for n in Counter(r["pixel_sha256"] for r in images).values()),
                           "same_path_distinct_file_groups": sum(n > 1 for n in same_name.values()),
                           "phash_candidates_at_most_6": len(near),
                           "previous_existing_visual_reviews": dict(Counter(r["status"] for r in prior_review))},
        "v2": {k: {"ids": len({r["source_label"] for r in rows}), "images": len(rows)}
               for k, rows in memberships.items()},
        "protected": {"known_source_ids": len(holdout), "drive_images_under_protected_ids": len(protected),
                      "includes_old_validation_test_id_folders_and_preassignments": True,
                      "auxiliary_reserved": protocol["auxiliary_physical_instances_reserved"],
                      "auxiliary_unmapped": protocol["auxiliary_unmapped_reservation_slots"]},
        "added": {"folders": len({r["carrier"] for r in additions}), "images": len(additions),
                  "exact_links_to_known_protection": exact_new, "phash_candidates_to_protected_at_most_6": near_cross_held,
                  "local_original_sha_verified": len(additions), "independent_identity_verified": False,
                  "train_admitted": 0},
        "train_media_bytes_and_pixels_verified": len(train),
        "validation_or_test_media_opened_by_this_script": 0,
        "reid_inference_or_training_executed_by_this_script": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-drive-audit", type=Path, required=True)
    parser.add_argument("--current-drive-listing", type=Path, required=True)
    parser.add_argument("--v2-source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.prior_drive_audit, args.current_drive_listing, args.v2_source_root)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
