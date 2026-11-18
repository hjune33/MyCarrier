#!/usr/bin/env python3
"""Describe v2 technical capacity and evaluation reservations after binary audit.

This reads saved metadata only. It does not create training labels, a dataset
split, a model, or a physical-identity mapping. Exact duplicated images link
whole source folders conservatively for leakage handling; uncertain links live
in a separate review graph and never become confirmed physical relations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def truth(value):
    return value is True or str(value).lower() == "true"


def ordered(values):
    return sorted(values, key=lambda s: int(s[1:]))


class Components:
    def __init__(self, labels):
        self.parent = {label: label for label in labels}

    def find(self, label):
        if self.parent[label] != label:
            self.parent[label] = self.find(self.parent[label])
        return self.parent[label]

    def join(self, labels):
        roots = ordered({self.find(label) for label in labels})
        for root in roots[1:]:
            self.parent[root] = roots[0]

    def groups(self):
        result = defaultdict(set)
        for label in self.parent:
            result[self.find(label)].add(label)
        return sorted(result.values(), key=lambda group: int(ordered(group)[0][1:]))

    def closure(self, seeds):
        roots = {self.find(label) for label in seeds if label in self.parent}
        return {label for label in self.parent if self.find(label) in roots}


def exact_components(rows):
    graph = Components({row["source_label"] for row in rows})
    edges = []
    for field in ("sha256", "pixel_sha256"):
        matches = defaultdict(list)
        for row in rows:
            if row.get(field):
                matches[row[field]].append(row)
        for value, members in sorted(matches.items()):
            labels = {row["source_label"] for row in members}
            if len(labels) > 1:
                graph.join(labels)
                edges.append({"match_field": field, "digest": value,
                              "source_labels": ordered(labels),
                              "relative_paths": [row["relative_path"] for row in members]})
    return graph, edges


def pinned_label_matches(rows, evidence):
    """A historical reserved image stays blocked even if its old folder drifts."""
    drive_ids = {row.get("drive_file_id") for row in evidence if row.get("drive_file_id")}
    raw = {value for row in evidence for value in
           (row.get("sha256"), row.get("expected_historical_sha256")) if value}
    pixels = {value for row in evidence for value in
              (row.get("pixel_sha256"), row.get("view_pixel_sha256")) if value}
    return {row["source_label"] for row in rows
            if row.get("drive_file_id") in drive_ids or row.get("sha256") in raw
            or row.get("pixel_sha256") in pixels}


def verify_inputs(audit, media):
    manifest_path = audit / "drive-files.json"
    deny_path = audit / "evaluation-reservation-denylist.json"
    manifest, deny = read_json(manifest_path), read_json(deny_path)
    repo = audit.resolve().parents[1]
    for name, expected in deny["source_sha256"].items():
        if digest(repo / name) != expected:
            raise ValueError("Reservation source evidence SHA mismatch: " + name)
    summary = read_json(media / "summary.json")
    ledger = read_json(media / "METADATA_SHA256.json")
    for name in ("inventory.csv", "exact_duplicate_groups.json", "perceptual_candidates.csv", "summary.json"):
        if name not in ledger:
            raise ValueError("Binary audit integrity ledger is incomplete: " + name)
    for name, expected in ledger.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or digest(media / relative) != expected:
            raise ValueError("Binary audit artifact SHA mismatch: " + name)
    rows = read_csv(media / "inventory.csv")
    expected = {row["relative_path"] for row in manifest["files"]}
    if (summary.get("audit_completed") is not True
            or summary.get("original_source_files_unchanged") is not True
            or summary.get("source_manifest_sha256") != digest(manifest_path)
            or summary.get("reservation_policy_sha256") != digest(deny_path)
            or len(rows) != manifest["file_count"]
            or len(rows) != summary["file_count"]
            or len({row["relative_path"] for row in rows}) != len(rows)
            or {row["relative_path"] for row in rows} != expected
            or summary.get("missing_local_paths") or summary.get("extra_local_paths")
            or any(not row.get("sha256") or not truth(row["byte_count_matches_drive"]) for row in rows)):
        raise ValueError("Full immutable binary audit and source membership verification required")
    return rows, manifest, deny, summary


def analyze(audit, media, cross_id_review_overlay=None):
    rows, manifest, deny, binary = verify_inputs(audit, media)
    physical_path = audit / "physical-holdout-confirmation.json"
    physical = read_json(physical_path)
    if (physical.get("total_count_clarification_resolved") is not True
            or set(physical.get("known_source_labels", [])) !=
               set(deny["physical_final_evaluation"]["known_source_labels"])
            or physical["total_physical_instances"] - len(physical["known_source_labels"]) !=
               physical["remaining_reserved_slots"]):
        raise ValueError("Physical reservation confirmation does not match known registry")
    labels = {row["source_label"] for row in rows}
    by_label = {label: [row for row in rows if row["source_label"] == label] for label in labels}
    exact, exact_edges = exact_components(rows)
    reserved_seeds = set(deny["block_source_labels"])
    development_seeds = set(deny["historical_development"]["train_source_labels"]
                            + deny["historical_development"]["validation_source_labels"])
    reserved_pin_matches = pinned_label_matches(rows, deny["entries"]
                                                + deny.get("current_drive_reserved_entries", []))
    history_path = audit.resolve().parents[1] / "recovery/2026-11-05/phase2-replay-v1/phase2/review_inventory.csv"
    history = read_csv(history_path)
    development_pin_matches = pinned_label_matches(rows, [row for row in history
                                                          if row["source_label"] in development_seeds])
    reserved = exact.closure(reserved_seeds | reserved_pin_matches)
    development = exact.closure(development_seeds | development_pin_matches)
    phash = read_csv(media / "perceptual_candidates.csv")
    pair_path = history_path.parent / "review_inputs/pair_reviews.csv"
    historical_protocol = read_json(history_path.parent / "protocol.json")
    if digest(pair_path) != historical_protocol["input_hashes"]["pair_reviews.csv"]:
        raise ValueError("Historical human pair-review SHA does not match its protocol")
    prior_pairs = {frozenset(((row["left_path"], row["left_sha256"]),
                             (row["right_path"], row["right_sha256"]))): row
                   for row in read_csv(pair_path)}
    reused_pair_reviews = []
    review = Components(labels)
    # An uncertain relation also quarantines exact copies of either endpoint.
    # This is a disposition graph, not a new physical-identity labeling graph.
    for edge in exact_edges:
        review.join(edge["source_labels"])
    relations = []
    for record in phash:
        if (record["left_id"] == record["right_id"]
                or truth(record["byte_exact"]) or truth(record["pixel_exact"])):
            continue
        prior = prior_pairs.get(frozenset(((record["left_path"], record["left_sha256"]),
                                          (record["right_path"], record["right_sha256"]))))
        if (prior and prior["identity_relation"] == "confirmed_distinct"
                and prior["image_relation"] == "not_duplicate"):
            reused_pair_reviews.append({"source_labels": ordered({record["left_id"], record["right_id"]}),
                "relative_paths": [record["left_path"], record["right_path"]],
                "raw_sha256": [record["left_sha256"], record["right_sha256"]],
                "identity_relation": prior["identity_relation"], "image_relation": prior["image_relation"],
                "product_relation": prior["product_relation"], "source_relation": prior["source_relation"],
                "reviewed_at": prior["reviewed_at"], "reopened_as_unresolved": False})
            continue
        involved = ordered({record["left_id"], record["right_id"]})
        review.join(involved)
        relations.append({"kind": "phash_similarity_only", "source_labels": involved,
                          "relative_paths": [record["left_path"], record["right_path"]],
                          "phash_distance": int(record["phash_distance"]),
                          "confirmed_relation": False})
    filename_path = audit / "filename-source-candidates.json"
    filename = read_json(filename_path)
    if filename["source_manifest_sha256"] != digest(audit / "drive-files.json"):
        raise ValueError("Filename audit refers to a different source inventory")
    for item in filename["cross_id_listing_prefix_candidates"]:
        involved = item["source_labels"]
        review.join(involved)
        relations.append({"kind": "filename_listing_token_only", "source_labels": involved,
                          "token": item["token"], "confirmed_relation": False})
    visual_paths = [audit / "visual-a.json", audit / "visual-b.json"]
    visual_seen = set()
    for path in visual_paths:
        data = read_json(path)
        if data["source_manifest_sha256"] != digest(audit / "drive-files.json"):
            raise ValueError("Visual audit refers to a different source inventory")
        if path.name == "visual-a.json":
            if (data.get("actually_viewed_scope_images") != data.get("scope_image_count")
                    or data.get("actually_viewed_scope_ids") != data.get("scope_id_count")):
                raise ValueError("Visual A full assigned preview review is not complete")
        elif data.get("all_assigned_file_entries_actually_viewed") is not True:
            raise ValueError("Visual B full assigned preview review is not complete")
        for row in (data.get("flags") or data.get("findings") or data.get("image_reviews", [])):
            involved = row.get("related_source_labels", row.get("related_labels", []))
            if len(set(involved)) < 2:
                continue
            involved = ordered(set(involved))
            key = tuple(involved)
            if key in visual_seen:
                continue
            visual_seen.add(key)
            review.join(involved)
            relations.append({"kind": "visual_source_or_product_similarity_only",
                              "source_labels": involved, "record": path.name,
                              "confirmed_relation": False})
    if cross_id_review_overlay is not None:
        overlay = read_json(cross_id_review_overlay)
        inventory_bound = False
        repo = audit.resolve().parents[1]
        for name, expected in overlay["input_sha256"].items():
            path = Path(name) if Path(name).is_absolute() else repo / name
            if digest(path) != expected:
                raise ValueError("Cross-ID review overlay source SHA mismatch: " + name)
            inventory_bound |= path.resolve() == (media / "inventory.csv").resolve()
        if not inventory_bound:
            raise ValueError("Cross-ID review overlay must bind the current binary inventory")
        existing_relations = {tuple(item["source_labels"]): item for item in relations}
        for item in overlay["review_relation_groups"]:
            involved = ordered(set(item["related_labels"]))
            if len(involved) < 2 or not set(involved) <= labels or item.get("confirmed") is not False:
                raise ValueError("Cross-ID overlay must contain only unconfirmed existing-label review groups")
            review.join(involved)
            key = tuple(involved)
            if key in existing_relations:
                existing_relations[key].setdefault("additional_review_overlay_groups", []).append(item["group_id"])
                continue
            relation = {"kind": "cross_id_review_overlay_candidate", "source_labels": involved,
                        "group_id": item["group_id"], "record": str(cross_id_review_overlay),
                        "disposition": item["disposition"], "confirmed_relation": False}
            relations.append(relation)
            existing_relations[key] = relation
    direct_review_endpoints = {label for relation in relations for label in relation["source_labels"]}
    touched = review.closure(direct_review_endpoints)
    # This graph propagates REVIEW status only. It never labels identities equal.
    near_reserved = review.closure(reserved) - reserved
    near_development = review.closure(development) - development
    within_phash = Counter(row["left_id"] for row in phash if row["left_id"] == row["right_id"]
                           and not truth(row["pixel_exact"]))
    per_id = []
    for label in ordered(labels):
        entries = by_label[label]
        decoded = [row for row in entries if row["decode_status"] == "ok"]
        compatible = [row for row in decoded if truth(row["discovery_extension_supported"])
                      and (int(row["frame_count"]) == 1 or truth(row["existing_frame0_review_reused"]))]
        old_approved_used = [row for row in entries
                            if row["historical_split"] in {"train", "validation"}
                            and truth(row["historical_raw_sha_matches"])
                            and truth(row["historical_pixel_sha_matches"])]
        new_count = sum(not truth(row["historical_drive_id"]) for row in entries)
        if label in reserved:
            status = "reserved_from_all_v2_splits"
        elif label in touched:
            status = "review_relation_quarantine_no_split_assignment"
        elif label in development:
            status = "historical_development_train_only_candidate_after_review"
        else:
            status = "label_and_source_review_pending_no_split_assignment"
        per_id.append({"source_label": label, "file_count": len(entries),
            "decoded_files": len(decoded), "unique_raw_hashes": len({row["sha256"] for row in decoded}),
            "unique_pixel_hashes": len({row["pixel_sha256"] for row in decoded}),
            "legacy_discovery_and_frame_compatible_files": len(compatible),
            "legacy_discovery_and_frame_compatible_unique_pixels": len({row["pixel_sha256"] for row in compatible}),
            "historical_used_development_images_hash_matched": len(old_approved_used),
            "new_files": new_count, "new_id_folder": int(label[1:]) >= 176,
            "direct_evaluation_reservation": label in reserved_seeds,
            "exact_reserved_component": label in reserved,
            "exact_historical_development_component": label in development,
            "uncertain_cross_id_relation_review": label in touched,
            "uncertain_relation_connects_to_reserved_review_only": label in near_reserved,
            "uncertain_relation_connects_to_historical_development_review_only": label in near_development,
            "within_id_nonexact_phash_pairs": within_phash[label],
            "proposed_eligibility_status": status, "new_label_approved": False,
            "final_split_assigned": False, "notes": "Unique pixels are a technical count, not independent approved views or verified physical identity."})
    new_ids = {label for label in labels if int(label[1:]) >= 176}
    fresh_technical = {row["source_label"] for row in per_id if row["new_id_folder"]
                       and row["unique_pixel_hashes"] >= 2
                       and row["source_label"] not in reserved | development}
    fresh_without_relation_candidates = fresh_technical - touched
    old_count = sum(row["historical_used_development_images_hash_matched"] for row in per_id)
    verified_new_approvals = sum(truth(row["v2_label_approved"]) for row in rows
                                 if not truth(row["historical_drive_id"]))
    if verified_new_approvals:
        raise ValueError("Unexpected new label approvals; this task must not create them")
    before_path = audit / "preservation-before.json"
    before = read_json(before_path)
    repo = audit.resolve().parents[1]
    current = {name: digest(repo / name) for name in before["files"] if (repo / name).is_file()}
    missing = sorted(set(before["files"]) - set(current))
    changed = sorted(name for name, value in current.items() if value != before["files"][name])
    preservation = {"schema": "carrier-v2-post-audit-preservation-v1",
                    "before_snapshot_sha256": digest(before_path),
                    "file_count": len(before["files"]), "missing_files": missing,
                    "changed_files": changed, "all_existing_files_unchanged": not missing and not changed,
                    "scope": before["scope"], "files": current}
    if missing or changed:
        raise ValueError("Pre-existing protected tracked files changed during audit")
    summary = {"schema": "carrier-v2-post-binary-eligibility-v1", "date_seoul": "2026-11-18",
        "script_sha256": digest(Path(__file__)),
        "status": "technical_description_and_reservations_only_no_split_or_approval",
        "source_files": len(rows), "source_ids": len(labels),
        "decoded_files": sum(row["decode_status"] == "ok" for row in rows),
        "unique_raw_hashes_all_files": len({row["sha256"] for row in rows}),
        "unique_pixel_hashes_decoded_files": len({row["pixel_sha256"] for row in rows if row["decode_status"] == "ok"}),
        "ids_with_two_or_more_unique_decoded_pixels": sum(row["unique_pixel_hashes"] >= 2 for row in per_id),
        "direct_reserved_ids": ordered(reserved_seeds),
        "direct_reserved_files": sum(row["source_label"] in reserved_seeds for row in rows),
        "reserved_historical_hash_or_drive_id_match_seed_ids": ordered(reserved_pin_matches),
        "physical_total_instances_user_confirmed": physical["total_physical_instances"],
        "physical_total_count_clarification_resolved": physical["total_count_clarification_resolved"],
        "remaining_physical_source_id_mapping_verified": physical["remaining_three_instance_source_id_mapping_verified"],
        "physical_reservation_source_id_mapping_still_pending":
            not physical["remaining_three_instance_source_id_mapping_verified"],
        "historical_physical_total": deny["physical_final_evaluation"]["historical_total_auxiliary_identities"],
        "unmapped_historical_physical_aux_ids": [item["aux_id"]
            for item in deny["physical_final_evaluation"]["registry"] if not item["source_labels"]],
        "exact_reserved_closure_ids": ordered(reserved),
        "exact_reserved_closure_files": sum(row["source_label"] in reserved for row in rows),
        "additional_exact_reserved_ids": ordered(reserved - reserved_seeds),
        "historical_development_seed_ids": ordered(development_seeds),
        "historical_development_hash_or_drive_id_match_seed_ids": ordered(development_pin_matches),
        "historical_development_exact_closure_ids": ordered(development),
        "historical_development_exact_closure_files": sum(row["source_label"] in development for row in rows),
        "additional_exact_historical_development_ids": ordered(development - development_seeds),
        "historical_used_development_images_hash_matched": old_count,
        "cross_id_exact_edges": exact_edges,
        "historical_human_cross_id_pair_reviews_reused": reused_pair_reviews,
        "new_unresolved_cross_id_phash_relations": sum(item["kind"] == "phash_similarity_only" for item in relations),
        "uncertain_relation_candidate_count": len(relations),
        "uncertain_relation_direct_endpoint_ids": ordered(direct_review_endpoints),
        "uncertain_relation_candidate_ids": ordered(touched),
        "uncertain_review_components": [ordered(group) for group in review.groups() if group & direct_review_endpoints],
        "uncertain_quarantine_propagates_through_exact_copy_edges": True,
        "uncertain_review_connected_to_reserved_ids": ordered(near_reserved),
        "uncertain_review_connected_to_historical_development_ids": ordered(near_development),
        "uncertain_relations_are_not_confirmed_identity_merges": True,
        "new_id_folders": len(new_ids), "new_upload_files": sum(not truth(row["historical_drive_id"]) for row in rows),
        "new_label_approved_files": 0, "new_label_approved_ids": 0,
        "fresh_new_eval_technical_upper_bound_ids_before_human_review": len(fresh_technical),
        "fresh_new_eval_technical_upper_bound_excluding_uncertain_cross_id_candidates": len(fresh_without_relation_candidates),
        "fresh_new_eval_approved_ids": 0,
        "existing_legacy_discovery_compatible_new_id_folders_with_two_unique_pixels": sum(row["new_id_folder"] and row["legacy_discovery_and_frame_compatible_unique_pixels"] >= 2 for row in per_id),
        "v2_train_ready": False, "final_split_created": False, "training_executed": False,
        "model_inference_executed": False, "original_labels_or_reservations_modified": False,
        "binary_audit_original_source_files_unchanged": binary["original_source_files_unchanged"],
        "preexisting_protected_tracked_files": len(before["files"]),
        "all_preexisting_protected_tracked_files_unchanged": True,
        "limitations": ["Technical unique pixels are not approved independent views or physical identities.",
            "Exact copy links only impose leakage reservations; no canonical identity labels are merged.",
            "pHash/listing/visual edges propagate review quarantine only, not physical identity.",
            "Source/product/physical relations not evidenced by these audits remain unknown.",
            "Every new upload remains unapproved; technical upper bounds are not a training or final evaluation manifest.",
            "Historical development files remain train-only candidates for v2, never a fresh independent evaluation set."]}
    refs = [audit / "drive-files.json", audit / "evaluation-reservation-denylist.json",
            audit / "filename-source-candidates.json", *visual_paths,
            media / "inventory.csv", media / "exact_duplicate_groups.json",
            media / "perceptual_candidates.csv", media / "summary.json", media / "METADATA_SHA256.json",
            before_path, physical_path, pair_path, history_path]
    summary["input_sha256"] = {str(path): digest(path) for path in refs}
    if cross_id_review_overlay is not None:
        summary["input_sha256"][str(cross_id_review_overlay)] = digest(cross_id_review_overlay)
        summary["expanded_cross_id_review_overlay_applied"] = True
    return summary, per_id, relations, preservation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--media-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cross-id-review-overlay", type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise ValueError("Eligibility overlay output must be new")
    output = args.output_dir.resolve()
    repo = args.audit_dir.resolve().parents[1]
    for protected in (args.media_dir.resolve(), repo / "recovery", repo / "experiments",
                      repo / "dinov2-carrier-baseline"):
        if output == protected or output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Eligibility overlay must not overlap immutable scientific inputs")
    if any(parent.is_symlink() for parent in (args.output_dir, *args.output_dir.parents)):
        raise ValueError("Eligibility overlay symlink parent is not allowed")
    summary, ids, relations, preservation = analyze(args.audit_dir, args.media_dir, args.cross_id_review_overlay)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, value in (("summary.json", summary), ("review-relation-candidates.json", relations),
                        ("preservation-after.json", preservation)):
        (args.output_dir / name).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    with (args.output_dir / "per-id-technical-eligibility.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ids[0]))
        writer.writeheader()
        writer.writerows(ids)
    hashes = {path.name: digest(path) for path in sorted(args.output_dir.iterdir()) if path.is_file()}
    (args.output_dir / "METADATA_SHA256.json").write_text(json.dumps(hashes, sort_keys=True, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in {"input_sha256", "cross_id_exact_edges"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
