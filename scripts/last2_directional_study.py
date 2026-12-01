"""Evaluate reviewed direction pairs on existing Last2 caches, without inference."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

import last2_multiview_study as prior
from phase8_open_set import load_validation_vectors
from registration_count_study import digest_json, read_json, sha256_file, unit_rows, write_csv, write_json
from retrieval_metrics import rank_embeddings

ROOT = prior.ROOT
NAMESPACE = ROOT / "carrier-runs/last2-physical-validation-2026-12-01"
CACHE_RUN = ROOT / "carrier-runs/last2-multiview-2026-12-01/run-v1"
OLD_CACHE = ROOT / "carrier-runs/phase7-local-2026-11-18/last2-v1/restored-validation.npz"
OLD_CACHE_SHA = "18df68cf87a8d57f8aa8348588568fe6f752eb4baf5e096f93756f56eafdfeac"
OLD_CHECKPOINT_SHA = "97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973"
NEW_CACHE_SHA = "f87a67edac830d8994d58aaf9b5ebbf851c9a08c6c92ab758b0180c9ccf3bc18"
PAIRS = {
    "front_rear_vs_opposite_obliques": (("front", "rear"), ("upper_left", "upper_right")),
    "front_rear_vs_plus_oblique": (("front", "rear"), ("front", "rear", "upper_oblique")),
    "four_vs_plus_bottom": (("front", "rear", "side", "top"), ("front", "rear", "side", "top", "bottom")),
}
ANGLES = {a for pair in PAIRS.values() for arm in pair for a in arm}


def reviewed_angles(rows, annotations, exclusions):
    result = {}
    for eligible, record in [(True, r) for r in annotations] + [(False, r) for r in exclusions]:
        i = record["index"]
        if (type(i) is not int or not 0 <= i < len(rows) or i in result
                or rows[i]["role"] not in {"gallery", "query_known"}
                or rows[i]["raw_sha256"] != record["raw_sha256"]
                or not isinstance(record["evidence"], str) or not record["evidence"].strip()):
            raise ValueError("Direction review is duplicated, unbound, or lacks visual evidence")
        angle = record.get("angle")
        if ((eligible and angle not in ANGLES)
                or (not eligible and (angle is not None or rows[i]["role"] != "query_known"))):
            raise ValueError("Unknown direction or invalid Query exclusion")
        result[i] = angle
    return {r["index"]: result[r["index"]] for r in annotations}, {r["index"] for r in exclusions}


def study_cohort(rows, annotations, exclusions, pair, scope):
    if scope not in prior.SCOPES or any(row["partition"] != scope for row in rows):
        raise ValueError("Only existing locked development splits are supported")
    angle_by_row, excluded = reviewed_angles(rows, annotations, exclusions)
    arm0, arm1 = PAIRS[pair]
    union = tuple(dict.fromkeys(arm0 + arm1))
    enrolled = defaultdict(list)
    unknown = []
    for i, row in enumerate(rows):
        if row["role"] == "query_unknown":
            unknown.append(i)
        else:
            enrolled[row["source_label"]].append(i)
    union_rows, common_known = {}, []
    size_eligible, full_angle = 0, 0
    for label, indices in sorted(enrolled.items()):
        if len({rows[i]["view_group"] for i in indices}) < len(union) + 1:
            continue
        size_eligible += 1
        sorted_rows = sorted(indices, key=lambda i: rows[i]["raw_sha256"])
        choices = []
        for angle in union:
            labels = {angle, "upper_left", "upper_right"} if angle == "upper_oblique" else {angle}
            choices.append([i for i in sorted_rows if angle_by_row.get(i) in labels])
        if not all(choices):
            continue
        full_angle += 1
        for picked in product(*choices):
            views = {rows[i]["view_group"] for i in picked}
            if len(views) != len(union):
                continue
            known = [i for i in indices if rows[i]["role"] == "query_known" and i not in excluded
                     and rows[i]["view_group"] not in views]
            if known:
                union_rows[label] = list(picked)
                common_known.extend(known)
                break
    result = {"required_views": len(union) + 1, "size_eligible_ids": size_eligible,
              "angle_eligible_ids_before_query_check": full_angle, "matched_ids": len(union_rows),
              "known_queries": len(common_known), "unknown_queries": len(unknown),
              "unknown_ids": len({rows[i]["source_label"] for i in unknown}),
              "unknown_source_groups": len({rows[i]["leakage_group"] for i in unknown}),
              "arms": [list(arm0), list(arm1)], "panel": None}
    if len(union_rows) >= 2 and unknown:
        result["panel"] = prior.build_panel(rows, union_rows, sorted(common_known + unknown), (len(union),), scope)
        result["arm_positions"] = [[union.index(a) for a in arm] for arm in (arm0, arm1)]
    return result


def pinned_inputs():
    old_study = ROOT / "experiments/last2-multiview-2026-12-01"
    earlier = prior.MODEL / "airport-regression.json"
    files = (Path(__file__), CACHE_RUN / "protocol.json", CACHE_RUN / "embeddings.npz",
             CACHE_RUN / "embedding-receipt.json", OLD_CACHE, old_study / "summary.json",
             old_study / "metrics.csv", earlier)
    pins = prior.tracked_hashes()
    pins.update({str(p.relative_to(ROOT)): sha256_file(p) for p in files})
    expected = {str(OLD_CACHE.relative_to(ROOT)): OLD_CACHE_SHA,
                str((CACHE_RUN / "embeddings.npz").relative_to(ROOT)): NEW_CACHE_SHA}
    if any(pins[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected cached embeddings")
    return pins


def prepare(review_path, output):
    reviews = read_json(review_path)
    if reviews["split_sha256"] != prior.SPLIT_SHA or reviews["schema"] != "mycarrier-direction-review-v1":
        raise ValueError("Direction review does not match the sealed split")
    expected_rule_sha = sha256_file(NAMESPACE / "review-rules.json")
    if reviews["review_rules_sha256"] != expected_rule_sha:
        raise ValueError("Direction review rules changed")
    split, _ = prior.load_inputs()
    all_panels = {}
    for scope in prior.SCOPES:
        rows = split[scope + "_rows"]
        reviewed = reviews["scopes"][scope]
        all_panels[scope] = {pair: study_cohort(rows, reviewed["angles"], reviewed["query_exclusions"], pair, scope)
                             for pair in PAIRS}
    plan = {"schema": "mycarrier-last2-direction-pairs-v1", "review_file_sha256": sha256_file(review_path),
            "review_rules_sha256": expected_rule_sha, "pins": pinned_inputs(), "panels": all_panels,
            "independent_physical_data": False, "threshold_source": "validation", "fpir_limit": prior.LIMIT}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", plan)
    print(sha256_file(output / "protocol.json"))


def load_vectors(split):
    receipt = read_json(CACHE_RUN / "embedding-receipt.json")
    if (receipt["checkpoint_sha256"] != prior.CHECKPOINT_SHA or receipt["model_state_sha256"] != prior.MODEL_STATE_SHA
            or receipt["cache_sha256"] != NEW_CACHE_SHA
            or receipt["row_sha256"] != {s: digest_json(split[s + "_rows"]) for s in prior.SCOPES}):
        raise ValueError("New cache membership or checkpoint differs")
    with np.load(CACHE_RUN / "embeddings.npz", allow_pickle=False) as cache:
        if set(cache.files) != set(prior.SCOPES):
            raise ValueError("Unexpected embedding scope")
        candidate = {s: unit_rows(cache[s]) for s in prior.SCOPES}
    original, _ = load_validation_vectors(OLD_CACHE, split["validation_rows"], OLD_CACHE_SHA, OLD_CHECKPOINT_SHA)
    scopes = {"validation": {"epoch3": unit_rows(original), "epoch4": candidate["validation"]},
              "proxy": {"epoch4": candidate["proxy"]}}
    if any(v.shape != (len(split[s + "_rows"]), 128) for s in scopes for v in scopes[s].values()):
        raise ValueError("Embedding dimensions differ")
    return scopes


def rank_arm(rows, vectors, cohort, arm):
    panel = cohort["panel"]
    chosen = cohort["arm_positions"][arm]
    ids = panel["gallery_ids"]
    gallery = [[panel["registered"][label][i] for i in chosen] for label in ids]
    query = panel["query"]
    ranked = rank_embeddings(vectors[gallery].mean(axis=1), ids, vectors[query], [rows[i]["source_label"] for i in query])
    return dict(ranked, split=panel["scope"], query_row_indices=query)


def evaluate(rows, scope, cohorts, vectors, policies):
    results, pairs = [], []
    for pair, cohort in cohorts.items():
        if cohort["panel"] is None:
            continue
        for model, value in vectors.items():
            arm_rankings = [rank_arm(rows, value, cohort, i) for i in range(2)]
            decisions = []
            for arm, ranking in enumerate(arm_rankings):
                key = f"{pair}/{model}/{arm}"
                if scope == "validation":
                    policies[key] = prior.fit(ranking, slice(None))
                threshold = policies.get(key)
                accepted = ranking["top1_scores"] >= threshold if threshold is not None else None
                op = prior.metrics(ranking, accepted) if accepted is not None else {}
                decisions.append(accepted)
                results.append({"scope": scope, "pair": pair, "model": model, "arm": arm,
                                "angles": "+".join(cohort["arms"][arm]), "gallery_ids": cohort["matched_ids"],
                                "known_queries": cohort["known_queries"], "unknown_queries": cohort["unknown_queries"],
                                "top1": ranking["top1_accuracy"], "mAP": ranking["mAP"], "threshold": threshold,
                                "fpir": op.get("fpir"), "fnir": op.get("fnir"),
                                "unknown_accepted": op.get("unknown_accepted"), "known_rejected": op.get("known_rejected"),
                                "known_wrong_accepted": op.get("known_misidentified")})
            before, after = arm_rankings
            known = before["is_known"]
            known_deltas = after["top1_scores"][known] - before["top1_scores"][known]
            unknown_deltas = after["top1_scores"][~known] - before["top1_scores"][~known]
            changes = (prior.paired_changes(before, after, *decisions) if all(d is not None for d in decisions) else None)
            pairs.append({"scope": scope, "pair": pair, "model": model, "decision_transitions": changes,
                          "known_rank1_gained": int(np.count_nonzero(~before["top1_correct"] & after["top1_correct"])),
                          "known_rank1_lost": int(np.count_nonzero(before["top1_correct"] & ~after["top1_correct"])),
                          "known_top_score_deltas": known_deltas.tolist(),
                          "unknown_max_score_increased": int(np.count_nonzero(unknown_deltas > 1e-12)),
                          "unknown_max_score_decreased": int(np.count_nonzero(unknown_deltas < -1e-12))})
    return results, pairs


def analyze(output, plan_sha256):
    protocol_path = output / "protocol.json"
    if sha256_file(protocol_path) != plan_sha256:
        raise ValueError("Unsealed direction protocol")
    plan = read_json(protocol_path)
    if plan["pins"] != pinned_inputs():
        raise ValueError("A frozen input or scoring file differs")
    split, _ = prior.load_inputs()
    scopes = load_vectors(split)
    policies = {}
    validation, val_pairs = evaluate(split["validation_rows"], "validation", plan["panels"]["validation"],
                                     scopes["validation"], policies)
    policy_path = output / "validation-policies.json"
    write_json(policy_path, {"source": "validation", "fpir_limit": prior.LIMIT, "thresholds": policies})
    policy_sha = sha256_file(policy_path)
    proxy, proxy_pairs = evaluate(split["proxy_rows"], "proxy", plan["panels"]["proxy"], scopes["proxy"], policies)
    if plan["pins"] != pinned_inputs() or policy_sha != sha256_file(policy_path):
        raise ValueError("Frozen artifacts changed during analysis")
    write_csv(output / "metrics.csv", validation + proxy)
    write_json(output / "paired-changes.json", val_pairs + proxy_pairs)
    write_json(output / "completed.json", {"protocol_sha256": plan_sha256, "policy_sha256": policy_sha,
               "metrics_sha256": sha256_file(output / "metrics.csv"), "frozen_files_verified": len(plan["pins"]),
               "embedding_reuse": True, "new_inference_count": 0, "independent_test_executed": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "analyze"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--protocol-sha256")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(NAMESPACE) or output == NAMESPACE:
        parser.error("Use a new run subdirectory in the local physical-validation namespace")
    if args.command == "prepare" and args.review:
        prepare(args.review, output)
    elif args.command == "analyze" and args.protocol_sha256:
        analyze(output, args.protocol_sha256)
    else:
        parser.error("Pass --review to prepare or --protocol-sha256 to analyze")


if __name__ == "__main__":
    main()
