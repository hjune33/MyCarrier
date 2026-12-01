"""Compare fixed Last2 matchers on sealed Validation and previously seen Proxy media."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time

import numpy as np

from registration_count_study import (ROOT, digest_json, read_json, score_only_policies, sha256_file,
                                      unit_rows, write_csv, write_json)
from matching_fnir_study import ERROR_CATEGORIES, error_categories, paired_changes, ranking_from_scores
from phase8_open_set import LOCK, accepted_metrics, calibration_folds

PREVIOUS = ROOT / "carrier-runs/last2-continuation-study-2026-12-01"
MODEL = PREVIOUS / "mps-v2"
SPLIT = PREVIOUS / "split-lock-v2.json"
SPLIT_SHA = "d3d7c8d40c641ff0d72a658a0508d67aac3ba31d4e40c41ab22ee77dab1faf18"
CHECKPOINT_SHA = "33bb8f5b8f478f1305f935c8f7ed624db1b925c9ba4dff938eb23e497719e87d"
CONFIG_SHA = "8bd95c6b79c5384f804538f52aec75c69c4bc1bb4eabb6cece2a9cdb3d7b1feb"
MODEL_STATE_SHA = "417da2efa1b97fe72aba11ef2a1364474fa48c8a722099a7bd4c57aeffab8b08"
SCOPES = ("validation", "proxy")
METHODS = ("mean", "max", "top2_mean", "mean_max")
PANELS = {"reference2": (2,), "paired2to3": (2, 3), "paired2to4": (2, 3, 4)}
COMPOSITIONS = {
    "A": ("front", "rear"),
    "B": ("front", "rear", "upper_oblique_left"),  # An equivalent B rule can use the right oblique.
    "C": ("front", "rear", "upper_oblique_left", "upper_oblique_right"),
    "D": ("front", "rear", "side", "top", "bottom"),
    "E": ("front", "rear", "side", "top"),
}
MEDIA_KEYS = ("relative_path", "raw_sha256", "pixel_sha256", "view_group")
LIMIT = .05
BLEND = .5
REPEATS = 1024


def load_inputs():
    sys.path.insert(0, str(ROOT))
    from train_last2_continuation import load_split

    split, dataset = load_split(SPLIT, SPLIT_SHA)
    return split, dataset


def build_panel(rows, registered, queries, counts, scope):
    if scope not in SCOPES or any(row["partition"] != scope for row in rows):
        raise ValueError("Only the pinned Validation and development Proxy are supported")
    gallery_ids = sorted(registered)
    gallery = [i for label in gallery_ids for i in registered[label]]
    all_indices = gallery + queries
    if (len(gallery_ids) < 2 or any(len(r) != max(counts) for r in registered.values())
            or any(type(i) is not int or not 0 <= i < len(rows) for i in all_indices)
            or len(set(all_indices)) != len(all_indices)):
        raise ValueError("Invalid paired Gallery/Query indices")
    for label, slots in registered.items():
        if any(rows[i]["source_label"] != label or rows[i]["role"] not in {"gallery", "query_known"}
               for i in slots):
            raise ValueError("Gallery slot is not an eligible photo for its ID")
    known = [i for i in queries if rows[i]["role"] == "query_known"]
    unknown = [i for i in queries if rows[i]["role"] == "query_unknown"]
    if (not known or not unknown or len(known) + len(unknown) != len(queries)
            or any((rows[i]["source_label"] in registered) != (i in known) for i in queries)):
        raise ValueError("Invalid Known/Unknown Query membership")
    for key in MEDIA_KEYS:
        gallery_keys = {rows[i][key] for i in gallery}
        if len(gallery_keys) != len(gallery) or gallery_keys & {rows[i][key] for i in queries}:
            raise ValueError(f"Duplicate Gallery/Query media or view: {key}")
    source_groups = {rows[i]["leakage_group"] for i in gallery + known}
    if source_groups & {rows[i]["leakage_group"] for i in unknown}:
        raise ValueError("Unknown shares an enrolled source group")
    binding = [[rows[i][k] for k in ("source_label", *MEDIA_KEYS)] for i in queries]
    return {"counts": list(counts), "gallery_ids": gallery_ids, "registered": registered, "query": queries,
            "known": len(known), "unknown": len(unknown),
            "known_ids": len({rows[i]["source_label"] for i in known}),
            "unknown_ids": len({rows[i]["source_label"] for i in unknown}),
            "known_source_groups": len({rows[i]["leakage_group"] for i in known}),
            "unknown_source_groups": len({rows[i]["leakage_group"] for i in unknown}),
            "query_sha256": digest_json(binding), "scope": scope}


def scope_panels(split, scope):
    rows = split[scope + "_rows"]
    if scope == "validation":
        overlay = split["val_gallery"]
        gallery, query = overlay["gallery_indices"], overlay["query_indices"]
    else:
        gallery = [i for i, row in enumerate(rows) if row["role"] == "gallery"]
        query = [i for i, row in enumerate(rows) if row["role"] != "gallery"]
    first = defaultdict(list)
    for i in gallery:
        first[rows[i]["source_label"]].append(i)
    panels = {"reference2": build_panel(rows, dict(first), query, (2,), scope)}
    for name, counts in PANELS.items():
        if name == "reference2":
            continue
        promoted = {}
        remaining = []
        for label, pair in sorted(first.items()):
            used = {rows[i]["view_group"] for i in pair}
            pool = sorted((i for i in query if rows[i]["role"] == "query_known"
                           and rows[i]["source_label"] == label), key=lambda i: rows[i]["raw_sha256"])
            extra = []
            for i in pool:
                if len(pair) + len(extra) == max(counts):
                    break
                view = rows[i]["view_group"]
                if view not in used:
                    used.add(view)
                    extra.append(i)
            left = [i for i in pool if rows[i]["view_group"] not in used]
            if len(pair + extra) == max(counts) and left:
                promoted[label] = pair + extra
                remaining.extend(left)
        remaining.extend(i for i in query if rows[i]["role"] == "query_unknown")
        panels[name] = build_panel(rows, promoted, sorted(remaining), counts, scope)
    return panels


def capacity(rows):
    views = defaultdict(set)
    for row in rows:
        if row["role"] in {"gallery", "query_known"}:
            views[row["source_label"]].add(row["view_group"])
    distribution = Counter(map(len, views.values()))
    requirements = {name: len(angles) + 1 for name, angles in COMPOSITIONS.items()}
    requirements.update(all_A_to_E=len(set().union(*COMPOSITIONS.values())) + 1,
                        D_vs_E=len(COMPOSITIONS["D"]) + 1)
    return {"distinct_view_histogram": {str(k): distribution[k] for k in sorted(distribution)},
            "directional_upper_bounds_before_angle_review": {
                name: {"min_distinct_views_with_one_query": n,
                       "max_eligible_ids": sum(count for views, count in distribution.items() if views >= n)}
                for name, n in requirements.items()}}


def tracked_hashes():
    old = ROOT / "carrier-runs/phase7-local-2026-11-18/last2-v1"
    files = [Path(__file__), SPLIT, *(MODEL / file for file in
             ("config.json", "completed.json", "epoch-004.pt", "proxy-operating-lock.json", "proxy-results.json",
              "airport-regression.json")), old / "epoch-003.pt", ROOT / "datasets/phase7-model-base/model.safetensors",
             ROOT / "audits/2026-11-18/v2-finalization/dataset-lock.json",
             ROOT / "experiments/last2-continuation-study-2026-12-01/results.json"]
    files.extend(ROOT / "scripts" / name for name in ("last2_continuation_split.py", "train_last2_continuation.py",
                 "registration_count_study.py", "matching_fnir_study.py", "phase8_open_set.py"))
    hashes = {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in files}
    for path, pin in ((SPLIT, SPLIT_SHA), (MODEL / "epoch-004.pt", CHECKPOINT_SHA),
                      (MODEL / "config.json", CONFIG_SHA),
                      (ROOT / "audits/2026-11-18/v2-finalization/dataset-lock.json", LOCK)):
        if hashes[path.relative_to(ROOT).as_posix()] != pin:
            raise ValueError(f"Pinned SHA-256 mismatch: {path.name}")
    return hashes


def prepare(output):
    split, _ = load_inputs()
    panels = {scope: scope_panels(split, scope) for scope in SCOPES}
    folds = {}
    for name, panel in panels["validation"].items():
        assignments, protocol = calibration_folds(split["validation_rows"], panel["query"], folds=5, seed=42)
        folds[name] = {"assignment": assignments.tolist(), "counts": protocol["fold_counts"]}
    previous_lock = read_json(MODEL / "proxy-operating-lock.json")
    if (previous_lock["model_state_sha256"], previous_lock["threshold_source"]) != (MODEL_STATE_SHA, "validation"):
        raise ValueError("Unexpected previous evaluation provenance")
    plan = {"schema": "mycarrier-last2-multiview-v1", "input_sha256": tracked_hashes(),
            "scores_used_for_protocol": False, "panels": panels, "validation_folds": folds,
            "capacity": {s: capacity(split[s + "_rows"]) for s in SCOPES},
            "methods": list(METHODS), "prototype_max_weight": BLEND, "fpir_limit": LIMIT,
            "old_threshold_for_reproduction": previous_lock["candidate_threshold"],
            "directions_classified": False, "independent_test_executed": False, "training_executed": False}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", plan)
    print(sha256_file(output / "protocol.json"), flush=True)


def read_protocol(output, expected_sha):
    path = output / "protocol.json"
    if sha256_file(path) != expected_sha:
        raise ValueError("Unsealed protocol")
    protocol = read_json(path)
    if protocol["input_sha256"] != tracked_hashes():
        raise ValueError("A sealed input or code file differs")
    return protocol


def extract(output, expected_sha):
    import torch
    from image_training import assert_frozen_unchanged, frozen_digest
    from train_last2_continuation import configure, embed, host_pixels, restore, sample_memory, swap_bytes

    configure()
    protocol = read_protocol(output, expected_sha)
    split, dataset = load_inputs()
    write_json(output / "embedding-started.json", {"protocol_sha256": expected_sha, "scopes": list(SCOPES)})
    swap = swap_bytes()
    if swap is None:
        raise RuntimeError("Could not measure swap")
    model = restore(MODEL / "epoch-004.pt", read_json(MODEL / "config.json"), CHECKPOINT_SHA).requires_grad_(False)
    assert_frozen_unchanged(model, MODEL_STATE_SHA)
    frames = dataset.protocol["approved_frame0_raw_sha256"]
    vectors, timing = {}, {}
    for scope in SCOPES:
        rows = split[scope + "_rows"]
        started = time.perf_counter()
        pixels = host_pixels(rows, frames, scope)
        transformed = time.perf_counter()
        vectors[scope] = embed(model, pixels, swap)
        timing[scope] = {"images": len(rows), "decode_verify_preprocess_seconds": transformed - started,
                         "mps_embedding_seconds": time.perf_counter() - transformed,
                         "memory_after_embedding": sample_memory(swap)}
        del pixels
    assert_frozen_unchanged(model, MODEL_STATE_SHA)
    if tracked_hashes() != protocol["input_sha256"]:
        raise ValueError("An input changed during inference")
    path = output / "embeddings.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, **vectors)
    write_json(output / "embedding-receipt.json", {"protocol_sha256": expected_sha,
               "checkpoint_sha256": CHECKPOINT_SHA, "cache_sha256": sha256_file(path),
               "model_state_sha256": frozen_digest(model), "device": "mps", "torch": torch.__version__,
               "row_sha256": {s: digest_json(split[s + "_rows"]) for s in SCOPES}, "timing": timing})


def score(method, queries, gallery, prototypes):
    if method not in METHODS:
        raise ValueError("Unknown matcher")
    if method == "mean":
        return np.clip(queries @ prototypes.T, -1., 1.)
    ids, n, dim = gallery.shape
    photos = np.clip((queries @ gallery.reshape(ids * n, dim).T).reshape(len(queries), ids, n), -1., 1.)
    if method == "top2_mean":
        return np.partition(photos, -2, axis=2)[:, :, -2:].mean(axis=2)
    maximum = photos.max(axis=2)
    if method == "max":
        return maximum
    return (1 - BLEND) * score("mean", queries, gallery, prototypes) + BLEND * maximum


def arrays(vectors, panel, count):
    if count not in panel["counts"] or vectors.ndim != 2 or vectors.shape[1] != 128:
        raise ValueError("Unsealed registration count or invalid embedding shape")
    ids = panel["gallery_ids"]
    gallery = vectors[[panel["registered"][label][:count] for label in ids]]
    return vectors[panel["query"]], gallery, unit_rows(gallery.mean(axis=1))


def measure_latency(method, queries, gallery, prototypes, threshold):
    elapsed = np.empty(REPEATS)
    for i in range(-64, REPEATS):
        query = queries[i % len(queries):][:1]
        started = time.perf_counter_ns()
        scores = score(method, query, gallery, prototypes)[0]
        best = scores.argmax()  # Gallery IDs are sorted for ties.
        _accepted = scores[best] >= threshold
        if i >= 0:
            elapsed[i] = (time.perf_counter_ns() - started) / 1e3
    return {"p50_us": float(np.median(elapsed)), "p95_us": float(np.percentile(elapsed, 95))}


def metrics(ranking, accepted):
    categories = Counter(error_categories(ranking, accepted))
    return {"top1": ranking["top1_accuracy"], "mAP": ranking["mAP"],
            **accepted_metrics(accepted, ranking["top1_correct"], ranking["is_known"]),
            **{name + "_count": categories[name] for name in ERROR_CATEGORIES}}


def fit(ranking, mask):
    if ranking["split"] != "validation":
        raise ValueError("Only Validation may calibrate thresholds")
    subset = {key: ranking[key][mask] for key in ("top1_scores", "top1_correct", "is_known")}
    return score_only_policies(dict(subset, split="validation"), (LIMIT,))[1][0]["score_threshold"]


def evaluate_scope(scope, rows, vectors, protocol, policies):
    rankings, results, fold_results = {}, [], []
    for name, panel in protocol["panels"][scope].items():
        qi = panel["query"]
        query_ids = [rows[i]["source_label"] for i in qi]
        for count in panel["counts"]:
            inputs = arrays(vectors, panel, count)
            for method in METHODS:
                key = f"{name}/{count}/{method}"
                ranking = ranking_from_scores(score(method, *inputs), panel["gallery_ids"], query_ids, qi, method)
                ranking["split"] = scope
                scores = ranking["top1_scores"]
                if scope == "validation":
                    folds = np.array(protocol["validation_folds"][name]["assignment"])
                    threshold = fit(ranking, slice(None))
                    thresholds = [fit(ranking, folds != f) for f in range(5)]
                    policies[key] = {"threshold": threshold, "fold_thresholds": thresholds}
                    held = scores >= np.asarray(thresholds)[folds]
                    fold_results.append({"panel": name, "photos": count, "method": method, **metrics(ranking, held)})
                threshold = policies[key]["threshold"]
                accepted = scores >= threshold
                results.append({"scope": scope, "panel": name, "photos": count, "method": method,
                                "gallery_ids": len(panel["gallery_ids"]), "threshold": threshold,
                                **metrics(ranking, accepted), **measure_latency(method, *inputs, threshold)})
                rankings[(name, count, method)] = ranking, accepted
    return results, fold_results, rankings


def compare(scope, rows, rankings):
    summary, changes = [], []
    for (name, count, method), (after, accepted_after) in rankings.items():
        baselines = []
        if method != "mean":
            baselines.append((name, count, "mean"))
        if count != 2:
            baselines.append((name, 2, method))
        for baseline in baselines:
            before, accepted_before = rankings[baseline]
            pair = {"scope": scope, "panel": name, "before_photos": baseline[1], "before_method": baseline[2],
                    "after_photos": count, "after_method": method}
            summary.append({**pair, **paired_changes(before, after, accepted_before, accepted_after)})
            old_categories = error_categories(before, accepted_before)
            new_categories = error_categories(after, accepted_after)
            for pos in np.flatnonzero(old_categories != new_categories):
                row = int(after["query_row_indices"][pos])
                changes.append({**pair, "row_index": row, "query_id": rows[row]["source_label"],
                                "before_id": before["top1_ids"][pos], "after_id": after["top1_ids"][pos],
                                "before_score": float(before["top1_scores"][pos]),
                                "after_score": float(after["top1_scores"][pos]),
                                "before": str(old_categories[pos]), "after": str(new_categories[pos])})
    return summary, changes


def reproduce_mean(protocol, val, proxy, proxy_ranking):
    expected_val = read_json(MODEL / "completed.json")["selected"]["validation"]
    expected_proxy = read_json(MODEL / "proxy-results.json")["candidate"]
    threshold = protocol["old_threshold_for_reproduction"]
    if not np.isclose(val["threshold"], threshold, atol=1e-12, rtol=0):
        raise ValueError("Historical Validation Mean threshold did not reproduce")
    historical_proxy = metrics(proxy_ranking, proxy_ranking["top1_scores"] >= threshold)
    for result, expected in ((val, expected_val), (proxy, expected_proxy), (historical_proxy, expected_proxy)):
        for key in ("top1", "mAP", "fpir", "fnir", "known_correct_accepted", "unknown_accepted"):
            if not np.isclose(result[key], expected[key], atol=1e-12, rtol=0):
                raise ValueError(f"Historical Mean metric did not reproduce: {key}")


def analyze(output, expected_sha):
    protocol = read_protocol(output, expected_sha)
    split, _ = load_inputs()
    receipt = read_json(output / "embedding-receipt.json")
    cache = output / "embeddings.npz"
    if (receipt["protocol_sha256"] != expected_sha or sha256_file(cache) != receipt["cache_sha256"]
            or receipt["checkpoint_sha256"] != CHECKPOINT_SHA or receipt["model_state_sha256"] != MODEL_STATE_SHA
            or receipt["row_sha256"] != {s: digest_json(split[s + "_rows"]) for s in SCOPES}):
        raise ValueError("Cache does not match the sealed checkpoint/row order")
    with np.load(cache, allow_pickle=False) as source:
        if set(source.files) != set(SCOPES):
            raise ValueError("Unexpected cache scope")
        embeddings = {}
        for s in SCOPES:
            if source[s].shape != (len(split[s + "_rows"]), 128):
                raise ValueError("Unexpected cache embedding dimensions or population")
            embeddings[s] = unit_rows(source[s])
    policies = {}
    validation, folds, val_rank = evaluate_scope("validation", split["validation_rows"], embeddings["validation"],
                                                 protocol, policies)
    policy_file = output / "validation-policies.json"
    write_json(policy_file, {"limit": LIMIT, "fit_scope": "validation", "entries": policies})
    policy_sha = sha256_file(policy_file)
    proxy, _, proxy_rank = evaluate_scope("proxy", split["proxy_rows"], embeddings["proxy"], protocol, policies)
    reproduce_mean(protocol, validation[0], proxy[0], proxy_rank[("reference2", 2, "mean")][0])
    pairs, cases = [], []
    for scope, ranking in (("validation", val_rank), ("proxy", proxy_rank)):
        comparison, changed = compare(scope, split[scope + "_rows"], ranking)
        pairs.extend(comparison)
        cases.extend(changed)
    if protocol["input_sha256"] != tracked_hashes() or policy_sha != sha256_file(policy_file):
        raise ValueError("Experiment inputs or frozen thresholds changed")
    write_csv(output / "metrics.csv", validation + proxy)
    write_csv(output / "grouped-validation.csv", folds)
    write_csv(output / "paired-changes.csv", pairs)
    write_json(output / "changed-query-cases.local.json", cases)
    write_json(output / "completed.json", {"protocol_sha256": expected_sha, "policy_sha256": policy_sha,
               "files_sha256": {name: sha256_file(output / name) for name in
                   ("metrics.csv", "grouped-validation.csv", "paired-changes.csv", "changed-query-cases.local.json")},
               "historical_mean_metrics_reproduced": True, "sealed_inputs_unchanged": True,
               "training_executed": False, "independent_test_executed": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "embed", "analyze"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256")
    args = parser.parse_args()
    namespace = ROOT / "carrier-runs/last2-multiview-2026-12-01"
    path = args.output.resolve()
    if not path.is_relative_to(namespace) or path == namespace:
        parser.error("Use a run subdirectory in the ignored multiview namespace")
    if args.command == "prepare":
        prepare(path)
    else:
        if not args.protocol_sha256:
            parser.error("--protocol-sha256 required")
        action = extract if args.command == "embed" else analyze
        action(path, args.protocol_sha256)


if __name__ == "__main__":
    main()
