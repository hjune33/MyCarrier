#!/usr/bin/env python3
"""Create an immutable reviewed v2 proxy split; never run a model or tune a threshold.

The source graph is a conservative guard over *known candidates*, not evidence
that all web sources or physical identities have been independently verified.
Existing protocols and original media are read only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "dinov2-carrier-baseline"
if str(BASELINE) not in sys.path:
    sys.path.insert(0, str(BASELINE))

FIELDS = ["source_label", "relative_path", "raw_sha256", "pixel_sha256", "partition", "role",
          "leakage_group", "view_group", "label_scope", "frame_policy", "bytes", "frame_count",
          "eligible_gallery_query", "gallery_query_reviewed", "cohort", "decision_basis"]
PREPROCESSING = {"version": "legacy-dinov2-resize256-centercrop224-imagenet-v1",
                 "resize_short_edge": 256, "resize_rounding": "python_round", "resample": "PIL_BICUBIC",
                 "center_crop": [224, 224], "input_mode": "RGB", "scale": "divide_by_255",
                 "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "augmentation": False}


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest(path):
    return sha_bytes(Path(path).read_bytes())


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_bytes(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def truth(value):
    return value is True or str(value).lower() == "true"


def label_key(label):
    return int(label.removeprefix("proxy:")[1:])


def ordered(values):
    return sorted(set(values), key=label_key)


def rank(seed, value):
    return sha_bytes((str(seed) + ":" + str(value)).encode("utf-8"))


class Components:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def join(self, values):
        values = list(values)
        if any(value not in self.parent for value in values):
            raise ValueError("Relation references a source ID outside the source inventory")
        roots = ordered({self.find(value) for value in values})
        for root in roots[1:]:
            self.parent[root] = roots[0]

    def mapping(self):
        members = defaultdict(list)
        for value in self.parent:
            members[self.find(value)].append(value)
        result = {}
        for labels in members.values():
            group = "v2-source:" + sha_bytes("|".join(ordered(labels)).encode("ascii"))[:20]
            for label in labels:
                result[label] = group
        return result


def choose_groups(groups, target, seed, minimum=0, maximum=None):
    """Deterministic subset sum over indivisible source groups, nearest target.

    Input order has no effect. Ties prefer the lower count; the seeded order
    resolves which components supply that count without inspecting image/model scores.
    """
    maximum = sum(len(labels) for labels in groups.values()) if maximum is None else maximum
    choices = {0: ()}
    for group in sorted(groups, key=lambda item: (rank(seed, item), item)):
        size = len(groups[group])
        for count, selected in sorted(list(choices.items()), reverse=True):
            total = count + size
            if total <= maximum and total not in choices:
                choices[total] = selected + (group,)
    possible = [count for count in choices if minimum <= count <= maximum]
    if not possible:
        raise ValueError("Source groups cannot satisfy minimum/maximum ID counts")
    selected_count = min(possible, key=lambda count: (abs(count - target), count))
    return set(choices[selected_count])


def _relation_pairs(records):
    pairs = []
    for record in records:
        labels = record.get("source_labels", record) if isinstance(record, dict) else record
        labels = ordered(label.removeprefix("proxy:") for label in labels)
        if len(labels) != 2:
            raise ValueError("Identity relation must have exactly two endpoints")
        pairs.append(labels)
    return sorted({tuple(pair) for pair in pairs}, key=lambda pair: (label_key(pair[0]), label_key(pair[1])))


def build_records(curation, inventory, relations, deny, historical_graph, historical_split,
                  assignment_plan=None, approved_train_additions=()):
    """Return rows/protocol/selection exclusions from reviewed metadata only."""
    all_by_path = {row["relative_path"]: row for row in inventory}
    decisions = {row["relative_path"]: row for row in curation}
    if len(all_by_path) != len(inventory) or len(decisions) != len(curation) or set(decisions) != set(all_by_path):
        raise ValueError("Curation must account for every original image exactly once")
    all_labels = {row["source_label"] for row in inventory}
    graph = Components(all_labels)
    source_groups = []
    for relation in relations.get("leakage_groups", []):
        labels = ordered(relation["source_labels"])
        graph.join(labels)
        if len(labels) > 1:
            source_groups.append(labels)
    # Preserve all historical physical/source/product graph components.
    for group in historical_graph.get("groups", []):
        labels = [label for label in group["source_labels"] if label in all_labels]
        if labels:
            graph.join(labels)
            if len(labels) > 1:
                source_groups.append(ordered(labels))
    # Exact matches link whole source identities, including excluded originals.
    for field in ("sha256", "pixel_sha256"):
        seen = defaultdict(set)
        for row in inventory:
            seen[row[field]].add(row["source_label"])
        for labels in seen.values():
            if len(labels) > 1:
                graph.join(labels)
                source_groups.append(ordered(labels))
    leakage = graph.mapping()
    reserved = set(deny["block_source_labels"])
    pinned = deny["entries"] + deny.get("current_drive_reserved_entries", [])
    reserved_raw = {value for row in pinned for value in (row.get("sha256"), row.get("expected_historical_sha256")) if value}
    reserved_pixels = {value for row in pinned for value in (row.get("pixel_sha256"), row.get("view_pixel_sha256")) if value}
    for row in inventory:
        if row["source_label"] in reserved:
            reserved_raw.add(row["sha256"])
            reserved_pixels.add(row["pixel_sha256"])
        if row["sha256"] in reserved_raw or row["pixel_sha256"] in reserved_pixels:
            reserved.add(row["source_label"])
    reserved_groups = {leakage[label] for label in reserved if label in leakage}
    reserved |= {label for label, group in leakage.items() if group in reserved_groups}
    development = set(deny["historical_development"]["train_source_labels"] +
                      deny["historical_development"]["validation_source_labels"])
    selected_historical = {row["relative_path"]: row for row in historical_split
                           if row["source_label"] in development and row["split"] in ("train", "validation")}
    candidates = defaultdict(list)
    excluded = []
    for path, decision in sorted(decisions.items()):
        original = all_by_path[path]
        if decision["source_label"] != original["source_label"] or decision["raw_sha256"] != original["sha256"] or decision["pixel_sha256"] != original["pixel_sha256"]:
            raise ValueError("Curation identity/hash does not match verified inventory")
        if decision["decision"] not in ("include", "exclude", "quarantine"):
            raise ValueError("Unknown curation decision")
        if decision["decision"] != "include":
            continue
        label = decision["source_label"]
        if label in reserved or leakage[label] in reserved_groups:
            raise ValueError("Curation attempts to include a reserved image or related source identity")
        if str(decision.get("label_scope")) != "proxy":
            raise ValueError("Only explicit proxy-reviewed labels are permitted")
        if label_key(label) <= 175:
            historical = selected_historical.get(path)
            if label not in development or not historical or historical["sha256"] != original["sha256"] or historical["view_pixel_sha256"] != original["pixel_sha256"]:
                raise ValueError("Historical unselected/unapproved data cannot be reinstated")
        elif decision.get("cohort") != "new_id":
            raise ValueError("New IDs must retain new_id provenance cohort")
        candidates[label].append({**decision, "bytes": original["bytes"], "frame_count": original["frame_count"],
                                  "frame_policy": "frame0_approved" if truth(decision.get("frame0_approved")) else "single_frame",
                                  "leakage_group": leakage[label]})
    # An ID with no distinct-view positive is not a valid training ID either.
    for label in list(candidates):
        if len({row["view_group"] for row in candidates[label]}) < 2:
            for row in candidates.pop(label):
                excluded.append({"relative_path": row["relative_path"], "source_label": label,
                                 "reason": "insufficient_distinct_training_views"})
    groups = defaultdict(list)
    for label in ordered(candidates):
        groups[leakage[label]].append(label)
    forced = set()
    for group, labels in groups.items():
        if any(label in development or any(row.get("partition_constraint") == "train_only" for row in candidates[label])
               or len({row["view_group"] for row in candidates[label] if truth(row.get("eligible_gallery_query"))}) < 2
               for label in labels):
            forced.add(group)
    # Training losses can mask uncertain cross-ID relations; retrieval ranking
    # cannot. Keep every component touching an unresolved physical relation
    # out of both independent evaluation partitions.
    pending_pairs = _relation_pairs(relations.get("uncertain_identity_pairs", []))
    pending_pairs += _relation_pairs(historical_graph.get("uncertain_direct_identity_pairs", []))
    uncertain_groups = {leakage[label] for pair in pending_pairs for label in pair if label in leakage}
    forced |= uncertain_groups & set(groups)
    if assignment_plan is None:
        total = len(candidates)
        validation_target = round(total * .2)
        test_target = total - round(total * .6) - validation_target
        eval_groups = {group: labels for group, labels in groups.items() if group not in forced}
        if total < 30 or sum(map(len, eval_groups.values())) < 20:
            raise ValueError("Insufficient reviewed source groups for independent known/unknown evaluation")
        val_groups = choose_groups(eval_groups, validation_target, 43, minimum=10,
                                   maximum=sum(map(len, eval_groups.values())) - 10)
        remaining = {group: labels for group, labels in eval_groups.items() if group not in val_groups}
        test_groups = choose_groups(remaining, test_target, 44, minimum=10)
        assignment = {group: "validation" if group in val_groups else "test" if group in test_groups else "train" for group in groups}
        unknown_groups = set()
        for partition, seed in (("validation", 43), ("test", 44)):
            subset = {group: labels for group, labels in groups.items() if assignment[group] == partition}
            count = sum(map(len, subset.values()))
            unknown_groups |= choose_groups(subset, max(5, round(count * .2)), seed + 100,
                                            minimum=5, maximum=count - 5)
        plan_paths = None
    else:
        # Freeze only pre-model-selection membership/status. Visual rejection
        # removes images/IDs; it must never refill evaluation with unseen images.
        plan_paths = set()
        plan_by_id = defaultdict(list)
        for row in assignment_plan:
            path = row["relative_path"]
            if (path in plan_paths or path not in all_by_path
                    or row["source_label"] != all_by_path[path]["source_label"]
                    or row["raw_sha256"] != all_by_path[path]["sha256"]
                    or row["pixel_sha256"] != all_by_path[path]["pixel_sha256"]):
                raise ValueError("Invalid frozen assignment plan membership/hash")
            plan_paths.add(path)
            plan_by_id[row["source_label"]].append(row)
        additions = set(approved_train_additions)
        if additions - {"C435"}:
            raise ValueError("Only the explicitly user-confirmed C435 Train addition is authorized")
        assignment, unknown_groups = {}, set()
        for label, members in plan_by_id.items():
            partitions = {row["partition"] for row in members}
            status = {row["role"] == "query_unknown" for row in members}
            if len(partitions) != 1 or len(status) != 1 or not partitions <= {"train", "validation", "test"}:
                raise ValueError("Frozen plan changed identity partition/enrollment status")
            group = leakage[label]
            partition = next(iter(partitions))
            roles = {row["role"] for row in members}
            if ((partition == "train" and roles != {"train"})
                    or (partition != "train" and roles not in ({"query_unknown"}, {"gallery", "query_known"}))):
                raise ValueError("Frozen plan has invalid identity roles")
            if group in assignment and assignment[group] != partition:
                raise ValueError("Frozen assignment would split a source component")
            if group in uncertain_groups and partition != "train":
                raise ValueError("Unresolved physical relation cannot enter frozen evaluation")
            assignment[group] = partition
            if status == {True}:
                unknown_groups.add(group)
        for label in additions:
            if label not in candidates:
                raise ValueError("Approved Train addition has no reviewed eligible images")
            group = leakage[label]
            if group in assignment and assignment[group] != "train":
                raise ValueError("New Train addition would leak into frozen evaluation source")
            assignment[group] = "train"
        for label in list(candidates):
            if label not in plan_by_id and label not in additions:
                for row in candidates.pop(label):
                    excluded.append({"relative_path": row["relative_path"], "source_label": label,
                                     "reason": "not_in_pre_model_selection_assignment_plan"})
        for group, labels in groups.items():
            planned = [label for label in labels if label in plan_by_id]
            if planned and len({any(row["role"] == "query_unknown" for row in plan_by_id[label]) for label in planned}) != 1:
                raise ValueError("Frozen source group crosses known/unknown status")
    rows = []
    for label in ordered(candidates):
        entries = candidates[label]
        group = leakage[label]
        partition = assignment[group]
        if partition == "train":
            selected = {row["relative_path"]: "train" for row in entries}
        else:
            by_view = defaultdict(list)
            for row in entries:
                if (truth(row.get("eligible_gallery_query"))
                        and (plan_paths is None or (row["relative_path"] in plan_paths
                                                   and truth(row.get("gallery_query_reviewed"))))):
                    by_view[row["view_group"]].append(row)
            if len(by_view) < 2:
                for row in entries:
                    excluded.append({"relative_path": row["relative_path"], "source_label": label,
                                     "reason": "frozen_evaluation_identity_insufficient_reviewed_whole_views"})
                continue
            seed = 43 if partition == "validation" else 44
            representatives = [min(members, key=lambda row: (rank(seed, row["raw_sha256"]), row["relative_path"]))
                               for _, members in sorted(by_view.items())]
            representatives.sort(key=lambda row: (rank(seed, row["raw_sha256"]), row["relative_path"]))
            selected = {row["relative_path"]: "query_unknown" if group in unknown_groups else "query_known" for row in representatives}
            if group not in unknown_groups:
                selected[representatives[0]["relative_path"]] = "gallery"
            for row in entries:
                if row["relative_path"] not in selected:
                    excluded.append({"relative_path": row["relative_path"], "source_label": label,
                                     "reason": "evaluation_ineligible_partial_or_uncertain_view" if not truth(row.get("eligible_gallery_query")) else "not_in_reviewed_frozen_evaluation_view_plan" if plan_paths is not None and (row["relative_path"] not in plan_paths or not truth(row.get("gallery_query_reviewed"))) else "repeated_view_representative_not_selected"})
        for row in entries:
            if row["relative_path"] in selected:
                rows.append({**{key: row.get(key, "") for key in FIELDS}, "partition": partition,
                             "role": selected[row["relative_path"]], "label_scope": "proxy",
                             "eligible_gallery_query": str(truth(row.get("eligible_gallery_query"))).lower(),
                             "decision_basis": row.get("reason", "")})
    rows.sort(key=lambda row: (("train", "validation", "test").index(row["partition"]), label_key(row["source_label"]), row["relative_path"]))
    counts = {}
    for partition in ("train", "validation", "test"):
        members = [row for row in rows if row["partition"] == partition]
        counts[partition] = {"ids": len({row["source_label"] for row in members}), "images": len(members)}
    confirmed = _relation_pairs(relations.get("confirmed_distinct_pairs", []))
    confirmed += _relation_pairs(historical_graph.get("confirmed_distinct_identity_pairs", []))
    uncertain = _relation_pairs(relations.get("uncertain_identity_pairs", []))
    uncertain += _relation_pairs(historical_graph.get("uncertain_direct_identity_pairs", []))
    if set(map(tuple, confirmed)) & set(map(tuple, uncertain)):
        raise ValueError("Confirmed-distinct relations cannot simultaneously be uncertain")
    protocol = {"schema_version": "carrier-v2-protocol-v1", "dataset_identity": "reviewed-v2-proxy-2026-11-18",
                "label_scope": "proxy", "reserved_source_labels": ordered(reserved),
                "reserved_raw_sha256": sorted(reserved_raw), "reserved_pixel_sha256": sorted(reserved_pixels),
                "approved_frame0_raw_sha256": sorted(row["sha256"] for row in inventory if truth(row.get("existing_frame0_review_reused"))),
                "reserved_leakage_groups": sorted(reserved_groups), "historical_development_source_labels": ordered(development),
                "leakage_groups": leakage, "source_relation_groups": [list(group) for group in sorted({tuple(labels) for labels in source_groups}, key=lambda labels: list(map(label_key, labels)))],
                "uncertain_id_pairs": [list(pair) for pair in sorted(set(map(tuple, uncertain)))],
                "confirmed_distinct_id_pairs": [list(pair) for pair in sorted(set(map(tuple, confirmed)))],
                "negative_policy": "mask_uncertain", "partition_counts": counts, "preprocessing": PREPROCESSING,
                "seeds": {"validation_partition": 43, "test_partition": 44, "validation_unknown": 143,
                          "test_unknown": 144, "validation_gallery": 43, "test_gallery": 44},
                "train_assignment": "frozen pre-model-selection Train IDs plus explicit user-confirmed C435 addition" if assignment_plan is not None else "forced Train components plus remaining groups after validation/test selection",
                "partition_method": "frozen assignment with visual exclusions only" if assignment_plan is not None else "seeded SHA-256 rank and atomic component subset sum",
                "target_id_ratios": {"train": .6, "validation": .2, "test": .2},
                "unknown_id_fraction_target": .2, "gallery_images_per_known_id": 1,
                "minimum_known_unknown_ids_per_eval_split": 5,
                "frozen_pre_model_selection_assignment_used": assignment_plan is not None,
                "approved_new_train_source_labels": ordered(approved_train_additions),
                "evaluation_view_review_required": assignment_plan is not None,
                "assignment_revision_policy": "drop failed evaluation photos/IDs only; no reshuffling or new evaluation views; explicit user-confirmed C435 may enter Train",
                "evaluation_view_policy": "one representative per reviewed eligible whole-object view group; gallery and query never share a view group",
                "physical_identity_globally_verified": False, "source_independence_globally_verified": False,
                "source_guard_scope": "known candidate physical/source/product and exact duplicate graph; unknown web provenance remains unverified",
                "auxiliary_physical_instances_reserved": 5, "auxiliary_unmapped_reservation_slots": 3,
                "test_locked_before_model_selection": True, "training_executed": False,
                "threshold_tuning_executed": False, "new_test_inference_executed": False,
                "old_experiments_or_originals_modified": False}
    return rows, protocol, sorted(excluded, key=lambda row: row["relative_path"])


def summarize(rows, curation, exclusions):
    partitions = {}
    for partition in ("train", "validation", "test"):
        subset = [row for row in rows if row["partition"] == partition]
        roles = Counter(row["role"] for row in subset)
        labels = {row["source_label"] for row in subset}
        unknown = {row["source_label"] for row in subset if row["role"] == "query_unknown"}
        partitions[partition] = {"ids": len(labels), "images": len(subset), "source_groups": len({row["leakage_group"] for row in subset}),
                                 "known_ids": len(labels - unknown) if partition != "train" else 0,
                                 "unknown_ids": len(unknown), "roles": dict(sorted(roles.items())),
                                 "source_labels": ordered(labels), "unknown_source_labels": ordered(unknown)}
    curation_counts = Counter(row["decision"] for row in curation)
    selected = {row["relative_path"] for row in rows}
    if curation_counts["include"] != len(rows) + len(exclusions):
        raise ValueError("Curation/split selection accounting does not conserve image counts")
    return {"schema_version": "carrier-v2-split-summary-v1", "partitions": partitions,
            "final_total_ids": len({row["source_label"] for row in rows}), "final_total_images": len(rows),
            "trainable_ids": partitions["train"]["ids"], "trainable_images": partitions["train"]["images"],
            "curation_decisions": dict(sorted(curation_counts.items())),
            "additional_split_selection_exclusions": dict(sorted(Counter(row["reason"] for row in exclusions).items())),
            "final_unselected_images": len(curation) - len(selected), "source_total_images": len(curation),
            "actual_model_training_executed": False, "actual_new_test_inference_executed": False,
            "proxy_labels_are_not_verified_physical_identity": True}


def write_once(path, data):
    """Never replace a previously locked split, even with an apparently better one."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Immutable output differs; use a separately approved new version: " + str(path))
        return
    with path.open("xb") as stream:
        stream.write(data)


def create_bundle(repo, audit, output):
    repo, audit, output = Path(repo), Path(audit), Path(output)
    curation = read_csv(output / "curation.csv")
    from analyze_v2_eligibility import verify_inputs
    inventory, _, _, _ = verify_inputs(audit, audit / "media-v1")
    relations = json.loads((output / "relations.json").read_text())
    deny = json.loads((audit / "evaluation-reservation-denylist.json").read_text())
    phase2 = repo / "recovery/2026-11-05/phase2-replay-v1/phase2"
    historical_graph = json.loads((phase2 / "graph_groups.json").read_text())
    history = read_csv(phase2 / "split_manifest.csv")
    plan_path = output / "split-assignment-plan.csv"
    plan_metadata_path = output / "split-assignment-plan.json"
    if not plan_path.is_file() or not plan_metadata_path.is_file():
        raise ValueError("Final creation requires an explicit frozen pre-model-selection assignment plan")
    plan_metadata = json.loads(plan_metadata_path.read_text())
    if (plan_metadata.get("schema_version") != "carrier-v2-pre-model-selection-assignment-v1"
            or plan_metadata.get("assignment_csv_sha256") != digest(plan_path)
            or plan_metadata.get("model_inference_or_selection_used") is not False):
        raise ValueError("Frozen assignment provenance/hash is invalid")
    additions = plan_metadata.get("approved_new_train_source_labels", [])
    if additions:
        proof = output / "physical-confirmations.json"
        if plan_metadata.get("train_addition_physical_confirmation_sha256") != digest(proof):
            raise ValueError("New Train addition lacks pinned user confirmation evidence")
    review_path = output / "curation-view-review.json"
    review = json.loads(review_path.read_text())
    if (review.get("schema") != "carrier-v2-evaluation-view-review-v1"
            and review.get("schema_version") != "carrier-v2-evaluation-view-review-v1"):
        raise ValueError("Actual per-image evaluation view review is required")
    plan_rows = read_csv(plan_path)
    planned_eval = {row["relative_path"]: row for row in plan_rows if row["partition"] != "train"}
    actual_reviews = review.get("image_reviews")
    if not isinstance(actual_reviews, list):
        raise ValueError("Actual view review must contain image_reviews")
    review_index = {row["relative_path"]: row for row in actual_reviews}
    if (len(review_index) != len(actual_reviews) or set(review_index) != set(planned_eval)
            or any(row.get("actually_viewed") is not True
                   or row.get("raw_sha256") != planned_eval[path]["raw_sha256"]
                   for path, row in review_index.items())):
        raise ValueError("Actual view review must cover every frozen evaluation candidate with matching raw SHA")
    rows, protocol, excluded = build_records(curation, inventory, relations, deny, historical_graph, history,
                                             assignment_plan=plan_rows, approved_train_additions=additions)
    for row in rows:
        if row["partition"] != "train":
            actual = review_index[row["relative_path"]]
            if actual.get("eligible_gallery_query") is not True or actual.get("raw_sha256") != row["raw_sha256"]:
                raise ValueError("Final evaluation image lacks a positive actual whole-object review")
    protocol["assignment_plan_sha256"] = digest(plan_path)
    protocol["evaluation_view_review_sha256"] = digest(review_path)
    from v2_data import validate_records
    validate_records(rows, protocol)
    contract = {"schema_version": "carrier-v2-negative-contract-v1", "negative_policy": "mask_uncertain",
                "uncertain_id_pairs": protocol["uncertain_id_pairs"], "confirmed_distinct_id_pairs": protocol["confirmed_distinct_id_pairs"],
                "same_source_group_is_not_positive_identity": True,
                "positive": "same proxy ID and different view_group; source grouping never creates a positive",
                "supcon": "exclude sample self-pairs and uncertain identity pairs from positive mask AND contrastive denominator",
                "triplet": "exclude uncertain and same-target pairs BEFORE negative mining",
                "invalid_anchor": "skip anchor lacking a distinct-view positive or valid negative",
                "empty_batch": "skip backward, optimizer update and update-based scheduler when no valid anchors",
                "historical_contract_sha256": digest(phase2 / "training_contract.json"),
                "historical_graph_sha256": digest(phase2 / "graph_groups.json"), "training_executed": False}
    data = {"dataset.csv": csv_bytes(rows, FIELDS), "protocol.json": json_bytes(protocol),
            "split-summary.json": json_bytes(summarize(rows, curation, excluded)),
            "negative-contract.json": json_bytes(contract),
            "split-selection-exclusions.csv": csv_bytes(excluded, ["source_label", "relative_path", "reason"])}
    external_names = ["scripts/build_v2_dataset.py", "scripts/curate_v2_dataset.py",
                      "scripts/analyze_v2_eligibility.py", "dinov2-carrier-baseline/v2_data.py",
                      "audits/2026-11-18/drive-files.json", "audits/2026-11-18/media-v1/inventory.csv",
                      "audits/2026-11-18/media-v1/perceptual_candidates.csv", "audits/2026-11-18/evaluation-reservation-denylist.json",
                      "audits/2026-11-18/visual-a.json", "audits/2026-11-18/visual-b.json",
                      "audits/2026-11-18/physical-holdout-confirmation.json",
                      "recovery/2026-11-05/phase2-replay-v1/phase2/graph_groups.json",
                      "recovery/2026-11-05/phase2-replay-v1/phase2/split_manifest.csv",
                      "recovery/2026-11-05/phase2-replay-v1/phase2/training_contract.json",
                      "dinov2-carrier-baseline/dinov2_features.py", "dinov2-carrier-baseline/requirements-v2-media.txt"]
    # Include the complete per-image decision overlay and user relation evidence.
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name.startswith(("curation", "relations", "physical", "review", "exclusions", "split-assignment-plan")):
            data.setdefault(path.name, path.read_bytes())
    lock = {"schema_version": "carrier-v2-lock-v1", "dataset_identity": protocol["dataset_identity"],
            "manifest_path": "dataset.csv", "protocol_path": "protocol.json",
            "files": {name: sha_bytes(value) for name, value in sorted(data.items())},
            "external_files": {name: digest(repo / name) for name in sorted(external_names)},
            "locked_before_model_selection": True, "new_test_inference_executed": False,
            "training_executed": False, "threshold_tuning_executed": False}
    # If a lock exists, establish exact sameness before writing anything at all.
    lock_data = json_bytes(lock)
    lock_path = output / "dataset-lock.json"
    if lock_path.exists() and lock_path.read_bytes() != lock_data:
        raise ValueError("An immutable lock already exists; no split files were changed")
    for name, value in data.items():
        write_once(output / name, value)
    write_once(lock_path, lock_data)
    return {"lock_sha256": sha_bytes(lock_data), "summary": summarize(rows, curation, excluded)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--audit", type=Path, default=REPO / "audits/2026-11-18")
    parser.add_argument("--output", type=Path, default=REPO / "audits/2026-11-18/v2-finalization")
    parser.add_argument("--verify", action="store_true", help="Verify existing lock only; never create or change a split")
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--expected-lock-sha256")
    args = parser.parse_args()
    if args.verify:
        if args.source_root is None or args.expected_lock_sha256 is None:
            parser.error("--verify requires --source-root and --expected-lock-sha256")
        from v2_data import load_v2_dataset
        dataset = load_v2_dataset(args.output, args.source_root, expected_lock_sha256=args.expected_lock_sha256,
                                  repository_root=args.repo, verify_images=True)
        print(json.dumps({"verified": True, "lock_sha256": args.expected_lock_sha256, "model_inference_executed": False}))
    else:
        print(json.dumps(create_bundle(args.repo, args.audit, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
