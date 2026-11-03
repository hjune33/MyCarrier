"""Phase 2 protocol construction. No inference, loss, gradients, or training.

Product/leakage components never define Negative masks. Only confirmed-same
identity aliases propagate pair judgments; uncertainty itself is non-transitive.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

SCHEMA = "carrier-phase2-protocol-v1"
EXPECTED_AUXILIARY_HOLDOUTS = 5
STATES = {"verified_physical", "provisional_listing"}
MANIFEST_FIELDS = ["protocol", "split", "role", "relative_path", "sha256", "view_pixel_sha256",
                   "target_id", "original_target_id", "source_label", "session", "capture_session_id", "frame_index",
                   "review_state", "evidence_tier", "source_type", "product_model_id", "leakage_group_id", "duplicate_view_group_id"]


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    Path(path).write_bytes(_json_bytes(value))


def _write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


class _DSU:
    def __init__(self, nodes):
        self.parent = {node: node for node in nodes}

    def find(self, node):
        parent = self.parent[node]
        if parent != node:
            self.parent[node] = self.find(parent)
        return self.parent[node]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)

    def groups(self):
        groups = defaultdict(list)
        for node in sorted(self.parent):
            groups[self.find(node)].append(node)
        return dict(groups)


def _parts(value):
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [v.strip() for v in str(value or "").split(";") if v.strip()]


def _reviewed(record):
    return record.get("reviewed") in (True, "yes", "true", "True", "1")


def _pair(a, b):
    return tuple(sorted((a, b)))


def _graphs(rows, relations):
    by_path = {r["relative_path"]: r for r in rows}
    if len(by_path) != len(rows):
        raise ValueError("Duplicate inventory relative_path")
    targets = {r.get("target_id") for r in rows if r.get("target_id") and r.get("review_state") in STATES}
    identity = _DSU(targets)
    leakage, repeats = _DSU(by_path), _DSU(by_path)
    # source_label is an original collection, not a physical identity assertion.
    for field in ("source_label", "target_id", "listing_id", "product_model_id", "source_group_id", "sha256", "view_pixel_sha256"):
        first = {}
        for path, row in sorted(by_path.items()):
            value = row.get(field)
            if value:
                if value in first:
                    leakage.union(path, first[value])
                    if field in {"sha256", "view_pixel_sha256"}:
                        repeats.union(path, first[value])
                else:
                    first[value] = path
    for field in ("pixel_sha256",):
        first = {}
        for path, row in sorted(by_path.items()):
            # Only original first-frame hashes are used when no reviewed view hash exists.
            value = row.get("view_pixel_sha256") or row.get(field)
            if value:
                if value in first:
                    leakage.union(path, first[value]); repeats.union(path, first[value])
                else:
                    first[value] = path
    for relation in relations:
        a, b = relation["left_path"], relation["right_path"]
        if a not in by_path or b not in by_path or a == b:
            raise ValueError("Unknown or self relation path")
        if not _reviewed(relation):
            continue
        kind = relation.get("identity_relation", "unreviewed")
        if kind not in {"unreviewed", "confirmed_same", "confirmed_distinct", "possible_same"}:
            raise ValueError("Unknown identity_relation")
        if kind in {"confirmed_same", "possible_same"} or relation.get("product_relation") == "same" or relation.get("source_relation") == "same" or relation.get("image_relation") == "repeated":
            leakage.union(a, b)
        if relation.get("image_relation") == "repeated":
            repeats.union(a, b)
        ta, tb = by_path[a].get("target_id"), by_path[b].get("target_id")
        if kind == "confirmed_same" and ta in targets and tb in targets:
            identity.union(ta, tb)
    uncertain, distinct = set(), set()
    for relation in relations:
        if not _reviewed(relation):
            continue
        a, b = (by_path[relation[k]].get("target_id") for k in ("left_path", "right_path"))
        if a not in targets or b not in targets:
            continue
        a, b = identity.find(a), identity.find(b)
        kind = relation.get("identity_relation")
        if kind == "confirmed_distinct":
            if a == b:
                raise ValueError("Confirmed-distinct judgment inside same identity aliases")
            distinct.add(_pair(a, b))
        if kind == "possible_same":
            if a == b:
                raise ValueError("Unresolved possible-same judgment inside confirmed identity aliases")
            uncertain.add(_pair(a, b))
        if relation.get("image_relation") == "repeated" and _pair(a, b) in distinct:
            raise ValueError("Repeated image has conflicting distinct-instance judgment")
    if uncertain & distinct:
        raise ValueError("Conflicting possible-same and confirmed-distinct judgments")
    # Check repeated content after all distinct edges have been collected.
    for paths in repeats.groups().values():
        labels = {identity.find(by_path[p]["target_id"]) for p in paths if by_path[p].get("target_id") in targets}
        if any(_pair(a, b) in distinct for a, b in combinations(labels, 2)):
            raise ValueError("Same/repeated pixels assigned to confirmed-distinct instances")
    return by_path, identity, leakage, repeats, uncertain, distinct


def _reserve(rows, leakage, holdouts):
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["source_label"]].append(row["relative_path"])
    reserved, reasons, seen, source_signatures, registry = set(), [], set(), set(), []
    if len(holdouts) != EXPECTED_AUXILIARY_HOLDOUTS:
        reasons.append("exactly_five_auxiliary_reservations_required")
    for h in holdouts:
        aux = h.get("aux_id", "")
        if not aux or aux in seen:
            reasons.append("auxiliary_ids_missing_or_duplicated")
        seen.add(aux)
        source_state = h.get("source_state", "existing") or "existing"
        if source_state not in {"existing", "awaiting_photos"}:
            raise ValueError("Unknown auxiliary source_state")
        labels = _parts(h.get("source_labels"))
        if source_state == "awaiting_photos" and labels:
            raise ValueError("Awaiting-photo auxiliary IDs must not claim existing source_labels")
        if source_state == "awaiting_photos" and h.get("capture_status") == "complete":
            raise ValueError("Awaiting-photo auxiliary IDs cannot claim complete capture")
        signature = tuple(sorted(labels))
        if signature:
            if signature in source_signatures:
                raise ValueError("Duplicate auxiliary source-label mapping does not establish five distinct suitcases")
            source_signatures.add(signature)
        unknown = set(labels) - set(by_label)
        if unknown:
            raise ValueError("Unknown holdout source labels: " + ",".join(sorted(unknown)))
        valid = h.get("reservation_status") == "reserved" and all(h.get(k) for k in ("reviewer", "reviewed_at", "evidence"))
        matched = [r["relative_path"] for r in rows if r["source_label"] in labels or
                   (r.get("product_model_id") and r["product_model_id"] in _parts(h.get("product_model_ids"))) or
                   (r.get("source_group_id") and r["source_group_id"] in _parts(h.get("source_group_ids")))]
        if not valid or (source_state == "existing" and (not labels or not matched)):
            reasons.append("auxiliary_reservation_unreviewed_or_unmapped:" + str(aux))
            entry_reserved = False
        else:
            entry_reserved = True
            reserved.update(leakage.find(p) for p in matched)
        linked = {leakage.find(p) for p in matched} if entry_reserved else set()
        expanded = sorted(r["relative_path"] for r in rows if leakage.find(r["relative_path"]) in linked)
        registry.append({"aux_id": aux, "source_state": source_state, "source_labels": labels,
                         "video_ids": _parts(h.get("video_ids")), "capture_status": h.get("capture_status") or "pending",
                         "reserved": entry_reserved, "matched_image_count": len(matched),
                         "reserved_image_count": len(expanded), "reserved_relative_paths": expanded,
                         "awaiting_photos": source_state == "awaiting_photos"})
    return reserved, sorted(set(reasons)), registry


def _products(rows, relations, by_path, identity):
    """Product evidence is separate from identity evidence and Negative validity."""
    products = _DSU({identity.find(label) for label in identity.parent})
    first = {}
    for row in rows:
        label = row.get("target_id")
        model = row.get("product_model_id")
        if label in identity.parent and model:
            label = identity.find(label)
            if model in first:
                products.union(label, first[model])
            else:
                first[model] = label
    for relation in relations:
        if not _reviewed(relation) or relation.get("product_relation") != "same":
            continue
        a, b = (by_path[relation[k]].get("target_id") for k in ("left_path", "right_path"))
        if a in identity.parent and b in identity.parent:
            products.union(identity.find(a), identity.find(b))
    return products


def _evaluation_policy(labels, identity, uncertain, evaluation):
    selections = {}
    for row in evaluation:
        label, selection = row.get("target_id", ""), row.get("selection", "")
        if not selection:
            continue
        if label not in identity.parent or selection not in {"retain", "hold"}:
            raise ValueError("Unknown evaluation target or selection")
        label = identity.find(label)
        if label in selections and selections[label] != selection:
            raise ValueError("Conflicting evaluation selection for identity aliases")
        selections[label] = selection
    involved = {v for pair in uncertain for v in pair}
    retained, held = set(), {}
    for label in labels:
        selection = selections.get(label)
        if selection == "hold":
            held[label] = "explicit_pre_score_evaluation_hold"
        elif label in involved and selection != "retain":
            held[label] = "uncertain_identity_default_evaluation_hold"
        else:
            retained.add(label)
    if any(a in retained and b in retained for a, b in uncertain):
        raise ValueError("Uncertain labels compete in primary evaluation; choose representatives or hold")
    return retained, held


def _assign_folds(label_groups):
    labels = sorted(label_groups)
    targets_float = np.array([0.6, 0.2, 0.2]) * len(labels)
    targets = np.floor(targets_float).astype(int)
    for index in sorted(range(3), key=lambda i: (-float(targets_float[i] - targets[i]), i))[:len(labels) - int(targets.sum())]:
        targets[index] += 1
    grouped = defaultdict(list)
    for label, group in sorted(label_groups.items()):
        grouped[group].append(label)
    groups = [grouped[k] for k in sorted(grouped)]
    np.random.Generator(np.random.PCG64(42)).shuffle(groups)
    groups.sort(key=lambda g: -len(g))
    assigned, counts = {}, np.zeros(3, dtype=int)
    for group in groups:
        errors = []
        for index in range(3):
            proposed = counts.copy(); proposed[index] += len(group)
            errors.append(float(np.square((proposed - targets) / np.maximum(targets, 1)).sum()))
        index = min(range(3), key=lambda i: (errors[i], i))
        counts[index] += len(group)
        assigned.update({label: ("train", "validation", "test")[index] for label in group})
    return assigned, targets.tolist()


def _protocol_rows(name, pool, by_path, identity, leakage, repeats, retained, held, reserved, reservation_roles=None):
    reservation_roles = reservation_roles or {}
    pool = sorted(pool, key=lambda r: (identity.find(r["target_id"]), r["relative_path"]))
    unique, seen, excluded = [], set(), []
    for original in pool:
        row = dict(original)
        row["original_target_id"] = row["target_id"]
        row["target_id"] = identity.find(row["target_id"])
        row["view_pixel_sha256"] = row.get("view_pixel_sha256") or row.get("pixel_sha256", "")
        row["leakage_group_id"] = "leakage:" + hashlib.sha256(leakage.find(row["relative_path"]).encode()).hexdigest()[:16]
        row["duplicate_view_group_id"] = "view:" + hashlib.sha256(repeats.find(row["relative_path"]).encode()).hexdigest()[:16]
        row["protocol"] = name
        if leakage.find(row["relative_path"]) in reserved:
            row.update(split="reserved", role=reservation_roles.get(leakage.find(row["relative_path"]), "auxiliary_reserved"))
            excluded.append(row); continue
        group = repeats.find(row["relative_path"])
        if group in seen:
            row.update(split="unused", role="repeated_view_representative_not_selected")
            excluded.append(row); continue
        seen.add(group); unique.append(row)
    groups = defaultdict(list)
    for row in unique:
        groups[row["target_id"]].append(row)
    insufficient = {label for label, images in groups.items() if len(images) < 2}
    for label in insufficient:
        for row in groups.pop(label):
            row.update(split="unused", role="fewer_than_two_unique_views"); excluded.append(row)
    assigned, targets = _assign_folds({k: v[0]["leakage_group_id"] for k, v in groups.items()})
    records, reasons, fold_summary = list(excluded), [], {}
    for fold_index, fold in enumerate(("train", "validation", "test")):
        all_labels = sorted(k for k in groups if assigned[k] == fold)
        current = all_labels if fold == "train" else [k for k in all_labels if k in retained]
        if fold != "train":
            for label in set(all_labels) - set(current):
                for row in groups[label]:
                    row.update(split=fold, role="evaluation_hold"); records.append(row)
        known, unknown = list(current), []
        if fold != "train":
            shuffled = np.array(current, dtype=object)
            np.random.Generator(np.random.PCG64(np.random.SeedSequence([43, fold_index]))).shuffle(shuffled)
            n_unknown = math.floor(0.2 * len(current) + 0.5)
            unknown = sorted(shuffled[:n_unknown].tolist()); known = sorted(shuffled[n_unknown:].tolist())
            if len(known) < 5 or len(unknown) < 5:
                reasons.append(f"{fold}_requires_at_least_five_known_and_five_unknown_ids")
        elif len(current) < 2:
            reasons.append("train_requires_at_least_two_targets")
        role_counts = Counter()
        for label in current:
            images = groups[label]
            if fold == "train":
                for row in images:
                    row.update(split=fold, role="train"); records.append(row); role_counts["train"] += 1
            elif label in unknown:
                for row in images:
                    row.update(split=fold, role="unknown_query"); records.append(row); role_counts["unknown_query"] += 1
            else:
                sorted_images = sorted(images, key=lambda r: r["relative_path"])
                candidate = list(sorted_images)
                if name == "physical_reid_v1":
                    session_of = lambda r: r.get("capture_session_id") or r.get("session", "")
                    sessions = sorted({session_of(r) for r in images})
                    verified = all(r.get("independent_session_verified") in (True, "yes") for r in images)
                    if len(sessions) < 2 or not verified:
                        reasons.append("physical_independent_session_evidence_missing:" + label)
                    candidate = [r for r in sorted_images if session_of(r) == sessions[0]]
                generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence([44, fold_index, *label.encode()])))
                gallery = candidate[int(generator.integers(len(candidate)))]
                for row in sorted_images:
                    role = "gallery" if row is gallery else "query"
                    if name == "physical_reid_v1" and row is not gallery and session_of(row) == session_of(gallery):
                        role = "unused_gallery_session_view"
                    row.update(split=fold, role=role); records.append(row); role_counts[role] += 1
        for key, getter in (("evidence_tiers", lambda r: r.get("evidence_tier", "unknown")),
                            ("source_types", lambda r: r.get("source_type", "unknown"))):
            composition = Counter(getter(r) for r in records if r.get("split") == fold and r.get("role") not in {"evaluation_hold"})
            fold_summary.setdefault(fold, {})[key] = dict(sorted(composition.items()))
        fold_summary[fold].update(labels_before_evaluation_hold=len(all_labels), candidate_label_count=len(current),
                                  known_label_count=len(known) if fold != "train" else 0,
                                  unknown_label_count=len(unknown), roles=dict(role_counts))
    # Structural proof for generated folds/roles, not evidence about unknown real identity.
    memberships = defaultdict(set)
    repeated_roles = defaultdict(set)
    for row in records:
        if row["split"] in {"train", "validation", "test"}:
            memberships[row["leakage_group_id"]].add(row["split"])
        if row["role"] in {"gallery", "query"}:
            repeated_roles[row["duplicate_view_group_id"]].add(row["role"])
    if any(len(folds) > 1 for folds in memberships.values()):
        raise ValueError("Leakage group crosses upper splits")
    if any({"gallery", "query"} <= roles for roles in repeated_roles.values()):
        raise ValueError("Repeated view crosses Gallery/Query")
    return sorted(records, key=lambda r: (r["split"], r["target_id"], r["relative_path"])), {
        "block_reasons": sorted(set(reasons)), "target_counts": targets, "splits": fold_summary,
        "insufficient_view_labels": sorted(insufficient), "evaluation_held_labels": dict(sorted(held.items())),
        "repeated_views_removed": sum(r["role"] == "repeated_view_representative_not_selected" for r in excluded),
        "reserved_images": sum(r["split"] == "reserved" for r in excluded),
        "reservation_image_reasons": dict(Counter(r["role"] for r in excluded if r["split"] == "reserved"))}


def _matrices(ids, uncertain, distinct, products):
    n = len(ids)
    same = np.eye(n, dtype=bool)
    ambiguous, hard = np.zeros((n, n), bool), np.zeros((n, n), bool)
    negative = ~same
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if _pair(a, b) in uncertain:
                ambiguous[i, j] = True; negative[i, j] = False
            if i != j and _pair(a, b) in distinct and products[a] & products[b]:
                hard[i, j] = True
    return {"same_target": same, "positive_candidate": same.copy(), "negative_allowed": negative,
            "uncertain": ambiguous, "hard_negative": hard}


def _pair_stats(ids, uncertain, distinct, products):
    result = Counter({"same_target": 0, "confirmed_distinct": 0, "proxy_assumed_distinct": 0,
                      "uncertain_excluded": 0, "hard_negative": 0, "valid_negative": 0})
    for a, b in combinations(ids, 2):
        pair = _pair(a, b)
        if pair in uncertain:
            result["uncertain_excluded"] += 1
        else:
            result["valid_negative"] += 1
            result["confirmed_distinct" if pair in distinct else "proxy_assumed_distinct"] += 1
            if pair in distinct and products[a] & products[b]:
                result["hard_negative"] += 1
    return dict(result)


def build_protocol(rows, relations, holdouts, evaluation, output_dir, *, context=None):
    """Compile audited review data into reproducible, model-independent protocols.

    Caller validates human review metadata and raw-image hashes. This function
    validates relation semantics, source grouping, split safety, and contracts.
    Missing human decisions block readiness; they are never filled in here.
    """
    context = context or {}
    output = Path(output_dir)
    if not output.is_dir():
        raise ValueError("Protocol output directory must already exist")
    rows = sorted((dict(r) for r in rows), key=lambda r: r["relative_path"])
    by_path, identity, leakage, repeats, uncertain, distinct = _graphs(rows, relations)
    reserved, reservation_reasons, reservation_registry = _reserve(rows, leakage, holdouts)
    product_graph = _products(rows, relations, by_path, identity)
    products = {label: {product_graph.find(label)} for label in product_graph.parent}
    physical_pool_groups = {leakage.find(r["relative_path"]) for r in rows if r.get("review_state") == "verified_physical"}
    labels = sorted({identity.find(k) for k in identity.parent})
    retained, held = _evaluation_policy(labels, identity, uncertain, evaluation)
    protocol_records, analyses = {}, {}
    unreviewed = [r for r in relations if not _reviewed(r) or
                  r.get("candidate_review_pending") in (True, "yes", "true", "True", "1")]
    common_reasons = []
    if not context.get("integrity_ok", True):
        common_reasons.append("input_integrity_not_verified")
    for name, state in (("proxy_listing_v1", "provisional_listing"), ("physical_reid_v1", "verified_physical")):
        pool = [r for r in rows if r.get("review_state") == state and r.get("target_id")]
        scoped_reserved = reserved | physical_pool_groups if state == "provisional_listing" else reserved
        reservation_roles = {group: "physical_evaluation_group_reserved" for group in physical_pool_groups} if state == "provisional_listing" else {}
        reservation_roles.update({group: "auxiliary_reserved" for group in reserved})
        records, analysis = _protocol_rows(name, pool, by_path, identity, leakage, repeats, retained, held, scoped_reserved, reservation_roles)
        selected_paths = {r["relative_path"] for r in pool}
        pending = [r for r in unreviewed if r["left_path"] in selected_paths or r["right_path"] in selected_paths]
        # An explicit reviewed cross-label comparison must resolve its identity
        # question as well. A product or non-duplicate judgment alone does not
        # establish that these two targets can compete as distinct identities.
        for relation in relations:
            left = by_path[relation["left_path"]].get("target_id")
            right = by_path[relation["right_path"]].get("target_id")
            if (left in identity.parent and right in identity.parent
                    and identity.find(left) != identity.find(right)
                    and relation.get("identity_relation", "unreviewed") == "unreviewed"
                    and (relation["left_path"] in selected_paths or relation["right_path"] in selected_paths)
                    and relation not in pending):
                pending.append(relation)
        if pending:
            analysis["block_reasons"].append("selected_images_have_unreviewed_candidate_relations")
        analysis["block_reasons"] = sorted(set(analysis["block_reasons"] + common_reasons + reservation_reasons))
        protocol_records[name], analyses[name] = records, analysis
    proxy_rows = protocol_records["proxy_listing_v1"]
    proxy_groups = {r["leakage_group_id"] for r in proxy_rows if r["split"] in {"train", "validation", "test"}}
    physical_groups = {r["leakage_group_id"] for r in protocol_records["physical_reid_v1"] if r["split"] in {"train", "validation", "test"}}
    if proxy_groups & physical_groups:
        raise ValueError("Proxy and physical protocols share a leakage group")
    train = [r for r in proxy_rows if r["role"] == "train"]
    ids = sorted({r["target_id"] for r in train})
    matrices = _matrices(ids, uncertain, distinct, products)
    counts = Counter(r["target_id"] for r in train)
    no_positive, no_negative = 0, 0
    for i, label in enumerate(ids):
        if counts[label] < 2:
            no_positive += counts[label]
        if not any(matrices["negative_allowed"][i, j] and counts[other] for j, other in enumerate(ids)):
            no_negative += counts[label]
    anchor_summary = {"sample_count": len(train), "without_positive": no_positive,
                      "without_negative": no_negative,
                      "potential_valid_anchors": sum(counts[label] for i, label in enumerate(ids) if counts[label] >= 2 and matrices["negative_allowed"][i].any()),
                      "actual_batches_evaluated": False}
    if not train or not anchor_summary["potential_valid_anchors"]:
        analyses["proxy_listing_v1"]["block_reasons"].append("train_has_no_valid_positive_negative_anchors")
    groups = []
    for root, members in leakage.groups().items():
        groups.append({"group_id": "leakage:" + hashlib.sha256(root.encode()).hexdigest()[:16], "image_count": len(members),
                       "source_labels": sorted({by_path[p]["source_label"] for p in members}),
                       "target_ids": sorted({identity.find(by_path[p]["target_id"]) for p in members if by_path[p].get("target_id") in identity.parent}),
                       "reserved": root in reserved, "physical_evaluation_reserved_from_proxy": root in physical_pool_groups, "paths": members})
    all_records = [r for records in protocol_records.values() for r in records]
    _write_csv(output / "split_manifest.csv", all_records, MANIFEST_FIELDS)
    _write_csv(output / "train_manifest.csv", train, MANIFEST_FIELDS)
    _write_json(output / "train_id_order.json", {"schema_version": SCHEMA, "ids": ids, "ordering": "lexicographic_canonical_target_id"})
    np.savez_compressed(output / "train_relations.npz", **matrices)
    _write_json(output / "graph_groups.json", {"groups": groups, "identity_aliases": identity.groups(),
                "product_groups": product_graph.groups(),
                "uncertain_direct_identity_pairs": sorted(uncertain), "confirmed_distinct_identity_pairs": sorted(distinct),
                "warning": "Leakage connectivity is not Negative masking or proof of physical identity."})
    _write_csv(output / "evaluation_holds.csv", [{"target_id": k, "reason": v} for k, v in sorted(held.items())], ["target_id", "reason"])
    protocol = {"schema_version": SCHEMA, "seeds": {"split": 42, "known_unknown": 43, "gallery": 44},
                "expected_auxiliary_holdouts": EXPECTED_AUXILIARY_HOLDOUTS,
                "reservation_registry": reservation_registry,
                "ratios": [0.6, 0.2, 0.2], "gallery_images_per_known_id": 1, "minimum_known_unknown_ids_per_eval_split": 5,
                "input_hashes": context.get("input_hashes", {}),
                "review_semantics_sha256": hashlib.sha256(_json_bytes({"rows": rows, "relations": sorted(relations, key=lambda r: (r["left_path"], r["right_path"])),
                    "holdouts": sorted(holdouts, key=lambda r: r.get("aux_id", "")), "evaluation": sorted(evaluation, key=lambda r: r.get("target_id", ""))})).hexdigest(),
                "analyses": analyses, "candidate_selection_before_model_scores": True,
                "training_executed": False, "inference_executed": False, "final_test_executed": False}
    _write_json(output / "protocol.json", protocol)
    files = ("train_manifest.csv", "split_manifest.csv", "train_id_order.json", "train_relations.npz", "graph_groups.json", "protocol.json")
    contract = {"schema_version": SCHEMA, "files": {name: _sha(output / name) for name in files},
                "supcon": "exclude uncertain pairs from positive mask AND contrastive denominator; exclude sample self-pairs",
                "triplet": "exclude uncertain and same-target pairs BEFORE negative mining",
                "invalid_anchor": "skip anchor lacking a distinct-view positive or valid negative; average only valid anchors",
                "empty_batch": "skip backward, optimizer update and update-based scheduler step when no valid anchors",
                "static_anchor_summary": anchor_summary, "loss_gradient_tested": False, "training_executed": False,
                "implementation_sha256": _sha(Path(__file__))}
    _write_json(output / "training_contract.json", contract)
    validate_training_contract(output)
    all_stats = _pair_stats(labels, uncertain, distinct, products)
    train_stats = _pair_stats(ids, uncertain, distinct, products)
    proxy_reasons = sorted(set(analyses["proxy_listing_v1"]["block_reasons"]))
    physical_reasons = sorted(set(analyses["physical_reid_v1"]["block_reasons"]))
    summary = {"schema_version": SCHEMA, "proxy_ready": not proxy_reasons,
               "physical_reid_ready": not physical_reasons,
               "physical_aux_ready": False, "reservation_complete": not reservation_reasons,
               "expected_auxiliary_holdouts": EXPECTED_AUXILIARY_HOLDOUTS,
               "reservation_registry": reservation_registry,
               "reserved_auxiliary_count": sum(r["reserved"] for r in reservation_registry),
               "awaiting_photo_auxiliary_count": sum(r["awaiting_photos"] for r in reservation_registry),
               "block_reasons": {"proxy": proxy_reasons, "physical_reid": physical_reasons,
                                 "physical_aux": ["validated_independent_capture_manifest_missing"]},
               "protocols": analyses, "relation_counts": {"accepted_identity_pairs": all_stats, "train_pairs": train_stats,
                   "unreviewed_candidate_pairs": len(unreviewed), "counts_are_physical_proof": False,
                   "reviewed_identity_relations": dict(Counter(r.get("identity_relation", "unreviewed") for r in relations if _reviewed(r))),
                   "reviewed_product_relations": dict(Counter(r.get("product_relation", "unknown") for r in relations if _reviewed(r))),
                   "pair_count_scope": "unordered pairs among accepted canonical targets; zero accepted targets is not proof of distinct instances"},
               "static_anchor_summary": anchor_summary,
               "leakage_group_count": len(groups), "leakage_group_size_histogram": dict(sorted(Counter(g["image_count"] for g in groups).items())),
               "largest_leakage_group_images": max((g["image_count"] for g in groups), default=0),
               "protocol_sha256": _sha(output / "protocol.json"), "training_contract_sha256": _sha(output / "training_contract.json"),
               "training_executed": False, "loss_gradient_tested": False, "final_test_executed": False}
    _write_json(output / "protocol_summary.json", summary)
    return summary


def validate_training_contract(directory, *, expected_protocol_sha256=None, expected_manifest_sha256=None):
    """Validate file links AND static mask semantics. This does not execute losses."""
    directory = Path(directory)
    contract = json.loads((directory / "training_contract.json").read_text())
    if contract.get("schema_version") != SCHEMA:
        raise ValueError("Unsupported training contract schema")
    required_files = {"train_manifest.csv", "split_manifest.csv", "train_id_order.json", "train_relations.npz", "graph_groups.json", "protocol.json"}
    if set(contract.get("files", {})) != required_files:
        raise ValueError("Training contract file membership mismatch")
    for name, expected in contract["files"].items():
        if Path(name).name != name or _sha(directory / name) != expected:
            raise ValueError("Training contract file/hash mismatch: " + name)
    if contract.get("implementation_sha256") != _sha(Path(__file__)):
        raise ValueError("Training contract implementation changed")
    if expected_protocol_sha256 and expected_protocol_sha256 != _sha(directory / "protocol.json"):
        raise ValueError("Expected protocol hash mismatch")
    if expected_manifest_sha256 and expected_manifest_sha256 != _sha(directory / "train_manifest.csv"):
        raise ValueError("Expected manifest hash mismatch")
    ids = json.loads((directory / "train_id_order.json").read_text())["ids"]
    if ids != sorted(set(ids)):
        raise ValueError("Training identity order is not canonical")
    with (directory / "train_manifest.csv").open(encoding="utf-8-sig") as stream:
        manifest = list(csv.DictReader(stream))
    if set(ids) != {r["target_id"] for r in manifest}:
        raise ValueError("Training identity order/manifest mismatch")
    if any(r["role"] != "train" or r["split"] != "train" or r["protocol"] != "proxy_listing_v1" for r in manifest):
        raise ValueError("Non-train row in training manifest")
    graph = json.loads((directory / "graph_groups.json").read_text())
    products = defaultdict(set)
    for product_root, members in graph["product_groups"].items():
        for label in members:
            products[label].add(product_root)
    uncertain = {tuple(p) for p in graph["uncertain_direct_identity_pairs"]}
    distinct = {tuple(p) for p in graph["confirmed_distinct_identity_pairs"]}
    with np.load(directory / "train_relations.npz", allow_pickle=False) as arrays:
        needed = {"same_target", "positive_candidate", "negative_allowed", "uncertain", "hard_negative"}
        if set(arrays.files) != needed:
            raise ValueError("Unexpected training relation arrays")
        for name in needed:
            matrix = arrays[name]
            if matrix.dtype != np.bool_ or matrix.shape != (len(ids), len(ids)) or not np.array_equal(matrix, matrix.T):
                raise ValueError("Invalid relation matrix: " + name)
        same = np.eye(len(ids), dtype=bool)
        expected_uncertain = np.array([[_pair(a, b) in uncertain for b in ids] for a in ids], dtype=bool).reshape(len(ids), len(ids))
        negative = ~(same | expected_uncertain)
        if not np.array_equal(arrays["same_target"], same) or not np.array_equal(arrays["positive_candidate"], same):
            raise ValueError("Positive relation semantics mismatch")
        if not np.array_equal(arrays["uncertain"], expected_uncertain) or not np.array_equal(arrays["negative_allowed"], negative):
            raise ValueError("Negative/uncertainty semantics mismatch")
        for i, a in enumerate(ids):
            for j, b in enumerate(ids):
                expected_hard = i != j and _pair(a, b) in distinct and bool(products[a] & products[b])
                if bool(arrays["hard_negative"][i, j]) != expected_hard or (expected_hard and not negative[i, j]):
                    raise ValueError("Hard Negative semantics mismatch")
    return {"valid": True, "identity_count": len(ids), "loss_gradient_tested": False}
