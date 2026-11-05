#!/usr/bin/env python3
"""Export completed Head study comparisons without selecting or fitting a model.

Uses only published Validation rankings/metrics. No images, features or Test
outputs are read. Every figure displays Validation model-selection evidence,
not an independently held-out generalization estimate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


FIELDS = ("top1_accuracy_known", "mAP_known", "f1", "fpir", "fnir", "precision", "recall")
FAMILIES = (("linear", "supcon"), ("linear", "triplet"), ("mlp", "supcon"), ("mlp", "triplet"))
SEEDS = (42, 43, 44)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_csv(path, rows, fields=None):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def truth(value):
    if value not in ("True", "False"):
        raise ValueError("Unexpected boolean: " + str(value))
    return value == "True"


def flat_metrics(metrics):
    return {key: float(metrics[key] if key in metrics else metrics["open_set_identification"][key])
            for key in (*FIELDS, "threshold")}


def validate_ranking(rows, expected):
    """Independently check aggregate metrics against saved per-query decisions."""
    if len(rows) != 100 or len({r["query_path"] for r in rows}) != 100:
        raise ValueError("Expected exactly 100 unique fixed Validation queries")
    if Counter(r["role"] for r in rows) != {"query": 76, "unknown_query": 24}:
        raise ValueError("Validation known/unknown role counts differ")
    known = [r for r in rows if r["role"] == "query"]
    unknown = [r for r in rows if r["role"] == "unknown_query"]
    for row in rows:
        is_known, correct, accepted = (truth(row[key]) for key in ("is_known", "correct", "accepted"))
        if is_known != (row["role"] == "query"):
            raise ValueError("Known membership differs from role")
        if correct != (row["true_bag_id"] == row["top1_predicted_bag_id"]):
            raise ValueError("Saved Top-1 correctness differs from identity comparison")
        if abs(float(row["threshold"]) - expected["threshold"]) > 1e-12:
            raise ValueError("Ranking uses a different model threshold")
        if accepted != (float(row["top1_similarity"]) >= expected["threshold"]):
            raise ValueError("Saved acceptance differs from model-specific threshold")
        expected_decision = ("known_correct" if correct else "known_misidentified") if is_known and accepted else (
            "known_rejected" if is_known else ("unknown_false_accept" if accepted else "unknown_rejected"))
        if row["decision"] != expected_decision:
            raise ValueError("Inconsistent saved decision")
    top1 = sum(truth(r["correct"]) for r in known)
    tp = sum(truth(r["accepted"]) and truth(r["correct"]) for r in known)
    fp = sum(truth(r["accepted"]) and not truth(r["correct"]) for r in rows)
    fn = len(known) - tp
    ufa = sum(truth(r["accepted"]) for r in unknown)
    actual = {"top1_accuracy_known": top1 / len(known),
              "mAP_known": float(np.mean([float(r["average_precision"]) for r in known])),
              "precision": tp / (tp + fp) if tp + fp else 0., "recall": tp / len(known),
              "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
              "fpir": ufa / len(unknown), "fnir": fn / len(known)}
    errors = {key: abs(actual[key] - expected[key]) for key in FIELDS}
    if max(errors.values()) > 1e-10:
        raise ValueError("Saved aggregate does not match per-query metrics: " + str(errors))
    return {"max_absolute_metric_difference": max(errors.values()), "top1_correct": top1,
            "known_correct_accepted": tp, "unknown_false_accept": ufa,
            "decision_counts": dict(Counter(r["decision"] for r in rows))}


def paired_changes(baseline, selected):
    before = {r["query_path"]: r for r in baseline}
    after = {r["query_path"]: r for r in selected}
    if before.keys() != after.keys():
        raise ValueError("Baseline/Head query paths differ")
    output = []
    for path, b in before.items():
        s = after[path]
        for key in ("source_label", "true_bag_id", "role", "is_known"):
            if b[key] != s[key]:
                raise ValueError("Baseline/Head fixed query metadata differs: " + path)
        known = truth(b["is_known"])
        bc, sc = truth(b["correct"]), truth(s["correct"])
        ba, sa = truth(b["accepted"]), truth(s["accepted"])
        change = ("improved" if sc and not bc else "regressed" if bc and not sc else
                  "unchanged_correct" if bc else "unchanged_wrong") if known else (
                  "new_false_accept" if sa and not ba else "resolved_false_accept" if ba and not sa else
                  "unchanged_false_accept" if ba else "unchanged_rejected")
        output.append({"query_path": path, "true_bag_id": b["true_bag_id"], "role": b["role"],
            "change": change, "baseline_top1_id": b["top1_predicted_bag_id"],
            "head_top1_id": s["top1_predicted_bag_id"], "baseline_correct": bc, "head_correct": sc,
            "baseline_accepted": ba, "head_accepted": sa,
            "baseline_decision": b["decision"], "head_decision": s["decision"],
            "baseline_top1_similarity": float(b["top1_similarity"]), "head_top1_similarity": float(s["top1_similarity"]),
            "baseline_true_rank": b["true_identity_rank"], "head_true_rank": s["true_identity_rank"],
            "baseline_average_precision": b["average_precision"], "head_average_precision": s["average_precision"],
            "baseline_threshold": float(b["threshold"]), "head_threshold": float(s["threshold"]),
            "baseline_successful_identification": bc and ba, "head_successful_identification": sc and sa})
    known = [r for r in output if r["role"] == "query"]
    unknown = [r for r in output if r["role"] == "unknown_query"]
    counts = {"known_top1_changes": dict(Counter(r["change"] for r in known)),
              "unknown_acceptance_changes": dict(Counter(r["change"] for r in unknown)),
              "known_successful_identification_gained": sum(r["head_successful_identification"] and not r["baseline_successful_identification"] for r in known),
              "known_successful_identification_lost": sum(r["baseline_successful_identification"] and not r["head_successful_identification"] for r in known)}
    return output, counts


def plot_families(output_dir, families, grouped, baseline, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.subplots_adjust(left=.055, right=.99, top=.88, bottom=.18, hspace=.48, wspace=.25)
    panels = [("top1_accuracy_known", "Known Top-1 (%)", True), ("mAP_known", "Known mAP (%)", True),
              ("f1", "Identification F1 (%)", True), ("fpir", "FPIR (%)", False),
              ("fnir", "FNIR (%)", False), ("precision", "Identification precision (%)", True)]
    colors = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00"]
    x = np.arange(len(FAMILIES))
    for ax, (metric, label, higher) in zip(axes.flat, panels):
        means = np.array([families[key][metric + "_mean"] for key in FAMILIES]) * 100
        stds = np.array([families[key][metric + "_std"] for key in FAMILIES]) * 100
        ax.axhline(baseline[metric] * 100, color="#333333", ls="--", lw=1.5, zorder=1)
        for i, key in enumerate(FAMILIES):
            values = sorted(grouped[key], key=lambda r: int(r["seed"]))
            ax.scatter(i + np.array([-.13, 0, .13]), [float(r[metric]) * 100 for r in values],
                       color=colors[i], s=29, alpha=.75, zorder=3)
            ax.errorbar(i, means[i], yerr=stds[i], fmt="D", color=colors[i], ecolor=colors[i],
                        capsize=6, markersize=7, markeredgecolor="black", lw=1.5, zorder=4)
        ax.set_xticks(x, [("MLP" if a == "mlp" else "Linear") + "\n" + ("SupCon" if loss == "supcon" else "Triplet") for a, loss in FAMILIES])
        ax.set_ylim(0, 100)
        ax.set_xlim(-.5, len(FAMILIES) - .5)
        ax.set_title(label + ("  ↑" if higher else "  ↓"))
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    legend = [Line2D([0], [0], color="#333333", ls="--", label="Frozen DINOv2 baseline"),
              Line2D([0], [0], marker="o", color="none", markerfacecolor="#777777", label="Seeds 42 / 43 / 44"),
              Line2D([0], [0], marker="D", color="#777777", label="Mean ± sample SD")]
    fig.suptitle("DINOv2 Head-only study — fixed Validation protocol", fontsize=16)
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .065), ncol=3, frameon=False)
    # Keep the qualification embedded in each independently exported artifact.
    fig.text(.5, .035, "Validation selected checkpoints; three seeds per family. Test remains unevaluated.", ha="center", fontsize=10)
    fig.savefig(output_dir / "head_family_comparison.png", dpi=200)
    fig.savefig(output_dir / "head_family_comparison.svg")
    plt.close(fig)


def plot_paired(output_dir, changes, counts, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7), constrained_layout=True)
    top = counts["known_top1_changes"]
    unknown = counts["unknown_acceptance_changes"]
    panels = [(axes[0], ["Improved", "Regressed", "Correct both", "Wrong both"],
               [top.get(k, 0) for k in ["improved", "regressed", "unchanged_correct", "unchanged_wrong"]],
               "Paired Known Query Top-1 (n=76)"),
              (axes[1], ["Resolved FA", "New FA", "FA both", "Rejected both"],
               [unknown.get(k, 0) for k in ["resolved_false_accept", "new_false_accept", "unchanged_false_accept", "unchanged_rejected"]],
               "Paired Unknown Query acceptance (n=24)")]
    for ax, labels, values, title in panels:
        bars = ax.bar(np.arange(4), values, color=["#009E73", "#D55E00", "#56B4E9", "#999999"])
        ax.bar_label(bars, padding=3)
        ax.set_xticks(np.arange(4), labels, rotation=15, ha="right")
        ax.set_ylim(0, max(values) * 1.2 + 1)
        ax.set_title(title)
        ax.set_ylabel("Query images")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    label = "SupCon" if selected["loss"] == "supcon" else "Triplet"
    fig.suptitle(f"Selected {selected['architecture'].upper()} / {label}, seed {selected['seed']}", fontsize=15)
    fig.supxlabel("Baseline vs fixed study winner; model-specific Validation thresholds. Test remains unevaluated.", fontsize=10)
    fig.savefig(output_dir / "selected_paired_query_changes.png", dpi=200)
    fig.savefig(output_dir / "selected_paired_query_changes.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Use a new output path; prior comparisons are preserved")
    summary_path = args.study_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "completed" or summary.get("trial_count") != 12 or summary.get("test_evaluated") is not False:
        raise ValueError("Only a completed 12-trial Validation-only study is accepted")
    if summary.get("original_preprocessing_unchanged") is not True:
        raise ValueError("Comparison requires the unchanged Baseline preprocessing")
    trials = read_csv(args.study_dir / "trials.csv")
    if len(trials) != 12:
        raise ValueError("Expected 12 published trial rows")
    grouped = defaultdict(list)
    declared = {(r["architecture"], r["loss"], int(r["seed"])): r for r in summary["trials"]}
    for trial in trials:
        key = trial["architecture"], trial["loss"], int(trial["seed"])
        if key not in declared:
            raise ValueError("CSV trial differs from completed summary")
        for field in (*FIELDS, "threshold"):
            if abs(float(trial[field]) - float(declared[key][field])) > 1e-12:
                raise ValueError("CSV trial metrics differ from completed summary")
        grouped[key[:2]].append(trial)
    if set(grouped) != set(FAMILIES) or any(sorted(int(r["seed"]) for r in grouped[k]) != list(SEEDS) for k in FAMILIES):
        raise ValueError("Expected exactly three declared seeds per family")
    families = {(r["architecture"], r["loss"]): r for r in summary["families"]}
    for key in FAMILIES:
        for field in FIELDS:
            values = np.array([float(r[field]) for r in grouped[key]])
            for suffix, actual in [("mean", values.mean()), ("std", values.std(ddof=1))]:
                if abs(float(families[key][field + "_" + suffix]) - actual) > 1e-12:
                    raise ValueError("Family aggregate does not match saved trials")
    selected = summary["selected_trial"]
    selected_metrics_path = args.study_dir / "selected" / "metrics.json"
    selected_metrics = flat_metrics(json.loads(selected_metrics_path.read_text()))
    baseline_metrics_path = args.baseline_dir / "metrics.json"
    baseline_metrics = flat_metrics(json.loads(baseline_metrics_path.read_text()))
    for field in (*FIELDS, "threshold"):
        if abs(selected_metrics[field] - float(selected[field])) > 1e-12:
            raise ValueError("Selected metrics differ from already selected study winner")
        if abs(baseline_metrics[field] - flat_metrics(summary["baseline"])[field]) > 1e-12:
            raise ValueError("Study Baseline differs from original Baseline")
    bpath = args.baseline_dir / "ranking_results.csv"
    spath = args.study_dir / "selected" / "ranking_results.csv"
    baseline_rows, selected_rows = read_csv(bpath), read_csv(spath)
    validations = {"baseline": validate_ranking(baseline_rows, baseline_metrics),
                   "selected_head": validate_ranking(selected_rows, selected_metrics)}
    changes, counts = paired_changes(baseline_rows, selected_rows)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    table = [{"model": "baseline", "architecture": "frozen_dinov2", "loss": "none", "seed": "",
              "selected_study_trial": False, "best_epoch": "", **baseline_metrics}]
    for trial in trials:
        chosen = all(str(trial[k]) == str(selected[k]) for k in ("architecture", "loss", "seed"))
        table.append({"model": trial["directory"], "architecture": trial["architecture"],
            "loss": trial["loss"], "seed": int(trial["seed"]), "selected_study_trial": chosen,
            "best_epoch": int(trial["best_epoch"]), **{key: float(trial[key]) for key in (*FIELDS, "threshold")}})
    write_csv(args.output_dir / "comparison_metrics.csv", table)
    write_csv(args.output_dir / "family_summary.csv", [families[k] for k in FAMILIES])
    write_csv(args.output_dir / "paired_query_changes.csv", changes)
    for name, rows in [("known_top1_improvements.csv", [r for r in changes if r["change"] == "improved"]),
                       ("known_top1_regressions.csv", [r for r in changes if r["change"] == "regressed"]),
                       ("unknown_acceptance_changes.csv", [r for r in changes if r["role"] == "unknown_query"])]:
        write_csv(args.output_dir / name, rows, fields=list(changes[0]))
    with tempfile.TemporaryDirectory(prefix="carrier-comparison-plot-") as plot_cache:
        os.environ.setdefault("MPLCONFIGDIR", plot_cache)
        os.environ.setdefault("XDG_CACHE_HOME", plot_cache)
        plot_families(args.output_dir, families, grouped, baseline_metrics, selected)
        plot_paired(args.output_dir, changes, counts, selected)
    result = {"scope": "Validation model-selection evidence only; no Test evaluation",
        "study_model_selection_unchanged": True, "new_threshold_fit": False,
        "test_images_or_features_read": False, "paired_query_path_and_role_equality_verified": True,
        "known_queries": 76, "unknown_queries": 24, "selected_trial": selected,
        "baseline": baseline_metrics, "selected_metrics": selected_metrics,
        "selected_minus_baseline": {key: selected_metrics[key] - baseline_metrics[key] for key in FIELDS},
        "paired_changes": counts, "independent_per_query_metric_checks": validations,
        "three_seed_spread_is_not_confidence_interval": True,
        "input_sha256": {str(p): digest(p) for p in [summary_path, args.study_dir / "trials.csv", bpath, spath, baseline_metrics_path, selected_metrics_path]},
        "script_sha256": digest(Path(__file__))}
    with (args.output_dir / "comparison_summary.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"output_dir": str(args.output_dir), "selected_trial": selected,
                      "selected_minus_baseline": result["selected_minus_baseline"], "paired_changes": counts}, indent=2))


if __name__ == "__main__":
    main()
