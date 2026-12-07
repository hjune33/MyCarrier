"""Compare fixed checkpoints on the sealed Dec 1 development cohort."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import last2_multiview_study as prior
from phase8_open_set import allowed_unknown_count
from registration_count_study import digest_json, read_json, sha256_file, unit_rows, write_csv, write_json
from retrieval_metrics import open_set_metrics, rank_embeddings

ROOT = prior.ROOT
RUNS = ROOT / "carrier-runs/model-family-proxy-2026-12-07"
MODELS = ("frozen", "head_only", "lora", "last2", "last2_epoch4")
SCOPES = prior.SCOPES
PANELS = {"main_1to3": 3, "common_1to4": 4, "sensitivity_1to5": 5}
LIMIT = 0.05
LEAK_KEYS = ("source_label", "raw_sha256", "pixel_sha256", "view_group", "leakage_group")


def panel_members(split, scope, maximum, *, unknown_only=False):
    rows = split[scope + "_rows"]
    if any(r["partition"] != scope for r in rows) or unknown_only and scope != "validation":
        raise ValueError("Only sealed development scopes are allowed")
    if scope == "validation":
        overlay = split["val_gallery"]
        seed, pool = overlay["gallery_indices"], overlay["query_indices"]
    else:
        seed = [i for i, r in enumerate(rows) if r["role"] == "gallery"]
        pool = [i for i, r in enumerate(rows) if r["role"] != "gallery"]
    prefixes, positives = defaultdict(list), defaultdict(list)
    for i in seed:
        prefixes[rows[i]["source_label"]].append(i)
    for i in pool:
        if rows[i]["role"] == "query_known":
            positives[rows[i]["source_label"]].append(i)
    selected, known = {}, []
    for label, pair in sorted(prefixes.items()):
        if len(pair) != 2:
            raise ValueError("Original Gallery must contain exactly two photos per ID")
        reg = sorted(pair, key=lambda i: rows[i]["raw_sha256"])
        seen = {rows[i]["view_group"] for i in reg}
        for i in sorted(positives[label], key=lambda i: rows[i]["raw_sha256"]):
            if len(reg) == maximum:
                break
            view = rows[i]["view_group"]
            if view not in seen:
                reg.append(i)
                seen.add(view)
        remaining = [i for i in positives[label] if rows[i]["view_group"] not in seen]
        if len(reg) == maximum and (remaining or unknown_only):
            selected[label] = reg
            if not unknown_only:
                known.extend(remaining)
    unknown = [i for i in pool if rows[i]["role"] == "query_unknown"]
    query = sorted(known + unknown)
    if unknown_only:
        if len(selected) < 2 or not unknown:
            raise ValueError("Unable to calibrate an Unknown-only panel")
        ids = [i for slots in selected.values() for i in slots]
        for key in (*prior.MEDIA_KEYS, "source_label", "leakage_group"):
            if {rows[i][key] for i in ids} & {rows[i][key] for i in query}:
                raise ValueError(f"Calibration gallery overlaps Unknown: {key}")
        for key in prior.MEDIA_KEYS:
            if len({rows[i][key] for i in ids}) != len(ids):
                raise ValueError(f"Duplicate calibration gallery entry: {key}")
    else:
        prior.build_panel(rows, selected, query, (maximum,), scope)
    return {
        "gallery": selected, "query": query, "maximum": maximum,
        "gallery_ids": len(selected), "known_queries": len(known), "unknown_queries": len(unknown),
        "known_source_groups": len({rows[i]["leakage_group"] for i in known}),
        "unknown_source_groups": len({rows[i]["leakage_group"] for i in unknown}),
        "gallery_sha256": digest_json([[rows[i]["raw_sha256"] for i in slots] for slots in selected.values()]),
        "query_sha256": digest_json([rows[i] for i in query]),
    }


def leakage_audit(split, dataset):
    cohorts = {"original_v2_train": dataset.rows_for("train"), "continuation_train": split["train_rows"],
               "validation": split["validation_rows"], "proxy": split["proxy_rows"]}
    fingerprints = {name: {key: {row[key] for row in rows} for key in LEAK_KEYS} for name, rows in cohorts.items()}
    pairs = [(a, b) for a in ("original_v2_train", "continuation_train") for b in SCOPES] + [SCOPES]
    overlaps = {f"{a}:{b}": {key: len(fingerprints[a][key] & fingerprints[b][key]) for key in LEAK_KEYS}
                for a, b in pairs}
    if any(n for keys in overlaps.values() for n in keys.values()):
        raise ValueError("Training or development split leakage detected")
    return {"overlaps": overlaps, "rows": {name: len(rows) for name, rows in cohorts.items()},
            "population_sha256": {name: digest_json(rows) for name, rows in cohorts.items()}}


def build_protocol(split, dataset):
    return {
        "schema": "mycarrier-model-family-proxy-v1", "evaluation_code_sha256": sha256_file(Path(__file__)),
        "split_sha256": prior.SPLIT_SHA, "v2_lock_sha256": dataset.lock_sha256,
        "selection_before_proxy": "Main Validation only: lowest FNIR, highest mAP, highest Top-1, fewer photos, model key",
        "threshold_rule": "Validation Unknown only; smallest float64 above the first disallowed score under FPIR ≤ 0.05 (accept >=)",
        "enrollment_rule": "Pinned two-view Gallery, SHA-sort pair; append eligible original Known views in raw SHA order; remove all max-count views from Query for every count",
        "scopes": {s: digest_json(split[s + "_rows"]) for s in SCOPES},
        "models": list(MODELS), "train_overlap_audit": leakage_audit(split, dataset),
        "panels": {name: {s: panel_members(split, s, maximum, unknown_only=(s == "validation" and maximum == 5))
                          for s in SCOPES} for name, maximum in PANELS.items()},
        "fpir_cap": LIMIT, "prior_proxy_results_seen": True,
    }


def fit_threshold(unknown_scores):
    scores = np.asarray(unknown_scores, dtype=np.float64)
    if scores.ndim != 1 or not np.all(np.isfinite(scores)) or np.any(np.abs(scores) > 1):
        raise ValueError("Expected finite cosine scores")
    cap = allowed_unknown_count(LIMIT, len(scores))
    boundary = np.sort(scores)[::-1][cap]
    return float(np.nextafter(boundary, np.inf))


def rank_count(vectors, rows, panel, photos):
    ids = sorted(panel["gallery"])
    indices = np.array([panel["gallery"][label][:photos] for label in ids])
    query = panel["query"]
    return rank_embeddings(vectors[indices].mean(axis=1), ids, vectors[query],
                           [rows[i]["source_label"] for i in query])


def measure(ranking, threshold, panel, pane, scope, model, photos):
    scores, correct, known = (ranking[k] for k in ("top1_scores", "top1_correct", "is_known"))
    if (int(known.sum()), int((~known).sum())) != (panel["known_queries"], panel["unknown_queries"]):
        raise ValueError("Query population changed")
    metrics = open_set_metrics(scores, correct, known, threshold)
    if not known.any():
        for key in ("precision", "recall", "f1"):
            metrics[key] = None
    return {"panel": pane, "split": scope, "model": model, "photos": photos,
            "gallery_ids": panel["gallery_ids"], "known_queries": panel["known_queries"],
            "unknown_queries": panel["unknown_queries"], "gallery_sha256": panel["gallery_sha256"],
            "query_sha256": panel["query_sha256"], "top1": ranking["top1_accuracy"], "mAP": ranking["mAP"],
            "correct_top1": ranking["top1_correct_count"],
            **{k: metrics[k] for k in ("fpir", "fnir", "precision", "recall", "f1", "threshold",
                                        "tp", "fp", "fn", "tn", "known_misidentified", "known_rejected",
                                        "unknown_accepted")}}


def case_rows(ranking, threshold, panel, pane, model, photos):
    for i, index in enumerate(panel["query"]):
        known = ranking["is_known"][i]
        right = ranking["top1_correct"][i]
        score = ranking["top1_scores"][i]
        accepted = score >= threshold
        if known:
            status = ("correct_accept" if accepted else "correct_rank_rejected") if right else (
                "wrong_id_accepted" if accepted else "wrong_rank_rejected")
        else:
            status = "unknown_accepted" if accepted else "unknown_rejected"
        yield {"panel": pane, "model": model, "photos": photos, "row_index": index,
               "truth": ranking["query_ids"][i], "predicted": ranking["top1_ids"][i],
               "score": float(score), "threshold": threshold, "outcome": status}


def load_embeddings(path, plan, split):
    receipt = read_json(path / "embedding-receipt.json")
    cache = path / "embeddings.npz"
    if (receipt["split_sha256"] != plan["split_sha256"] or receipt["row_sha256"] != plan["scopes"]
            or receipt["embedding_sha256"] != sha256_file(cache)):
        raise ValueError("Embedding receipt does not bind the frozen split and bytes")
    keys = {f"{m}_{s}" for m in MODELS for s in SCOPES}
    with np.load(cache, allow_pickle=False) as data:
        if set(data.files) != keys:
            raise ValueError("Embedding bundle lacks a model or allowed split")
        out = {}
        for model in MODELS:
            for scope in SCOPES:
                matrix = data[f"{model}_{scope}"]
                expected = (len(split[scope + "_rows"]), 768 if model == "frozen" else 128)
                if matrix.shape != expected or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=2e-5, rtol=0):
                    raise ValueError(f"Invalid normalized vector matrix: {model}/{scope}")
                out[model, scope] = unit_rows(matrix)
    return out, receipt


def choose_validation(rows):
    main = [r for r in rows if r["split"] == "validation" and r["panel"] == "main_1to3"]
    return min(main, key=lambda r: (r["fnir"], -r["mAP"], -r["top1"], r["photos"], r["model"]))


def evaluate(plan_path, sha, extract, output):
    if sha256_file(plan_path) != sha:
        raise ValueError("Expected a sealed protocol")
    split, dataset = prior.load_inputs()
    plan = read_json(plan_path)
    if plan != build_protocol(split, dataset):
        raise ValueError("Plan differs from the current locked rows or code")
    vectors, receipt = load_embeddings(extract, plan, split)
    output.mkdir(parents=True, exist_ok=False)
    validation, policies, results, cases = [], {}, [], []
    for pane, scopes in plan["panels"].items():
        panel = scopes["validation"]
        for model in MODELS:
            for photos in range(1, panel["maximum"] + 1):
                rank = rank_count(vectors[model, "validation"], split["validation_rows"], panel, photos)
                threshold = fit_threshold(rank["top1_scores"][~rank["is_known"]])
                metrics = measure(rank, threshold, panel, pane, "validation", model, photos)
                if metrics["unknown_accepted"] > allowed_unknown_count(LIMIT, panel["unknown_queries"]):
                    raise ValueError("Validation FPIR cap exceeded")
                validation.append(metrics)
                policies[f"{pane}/{model}/{photos}"] = threshold
    winner = choose_validation(validation)
    policy_file = output / "validation-policies.json"
    write_json(policy_file, {"fit_scope": "validation_unknown", "fpir_limit": LIMIT, "protocol_sha256": sha,
                             "selected_from_validation": winner, "thresholds": policies})
    policy_sha = sha256_file(policy_file)
    for pane, scopes in plan["panels"].items():
        panel = scopes["proxy"]
        for model in MODELS:
            for photos in range(1, panel["maximum"] + 1):
                rank = rank_count(vectors[model, "proxy"], split["proxy_rows"], panel, photos)
                threshold = policies[f"{pane}/{model}/{photos}"]
                results.append(measure(rank, threshold, panel, pane, "proxy", model, photos))
                cases.extend(case_rows(rank, threshold, panel, pane, model, photos))
    if sha256_file(policy_file) != policy_sha:
        raise ValueError("Thresholds changed during scoring")
    write_csv(output / "metrics.csv", validation + results)
    write_csv(output / "query-outcomes.local.csv", cases)
    write_json(output / "completed.json", {"protocol_sha256": sha, "policy_sha256": policy_sha,
               "metrics_sha256": sha256_file(output / "metrics.csv"), "embedding_receipt_sha256":
               sha256_file(extract / "embedding-receipt.json"), "cache_sha256": receipt["embedding_sha256"],
               "metric_rows": len(validation + results), "scored_query_records": len(cases),
               "old_test_executed": False, "training_executed": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(RUNS) or output == RUNS:
        parser.error("Use a fresh local study subdirectory")
    if args.command == "prepare":
        split, dataset = prior.load_inputs()
        plan = build_protocol(split, dataset)
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "protocol.json", plan)
        print(sha256_file(output / "protocol.json"))
    elif args.protocol and args.protocol_sha256 and args.extract:
        evaluate(args.protocol, args.protocol_sha256, args.extract, output)
    else:
        parser.error("evaluate requires --protocol, --protocol-sha256 and --extract")


if __name__ == "__main__":
    main()
