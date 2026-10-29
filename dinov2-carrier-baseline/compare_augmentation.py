#!/usr/bin/env python3
"""Run frozen DINOv2 real vs real+AI with a strict preflight gate."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from augmentation_data import audit_manifest, gallery_sets

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dinov2-carrier-matplotlib"))
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / ".cache" / "huggingface"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(summaries, comparisons, per_id, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    x = np.arange(len(summaries))
    for offset, field, label in [(-.18, "top1_accuracy", "Top-1"), (.18, "top3_accuracy", "Top-3")]:
        axes[0].bar(x + offset, [s[field] * 100 for s in summaries], .36, label=label)
    axes[0].set(xticks=x, xticklabels=[s["experiment"] for s in summaries], ylim=(0, 105), ylabel="Accuracy (%)")
    axes[0].legend()
    axes[1].axhline(0, color="gray", linewidth=1)
    axes[1].bar(np.arange(len(comparisons)), [r["B_minus_A_margin"] for r in comparisons])
    axes[1].set(xlabel="Fixed query index", ylabel="Margin B - A")
    carrier_ids = sorted({r["carrier_id"] for r in per_id})
    lookup = {(r["experiment"], r["carrier_id"]): r for r in per_id}
    axes[2].bar(carrier_ids, [100 * (lookup[("B", c)]["top1_accuracy"] - lookup[("A", c)]["top1_accuracy"]) for c in carrier_ids])
    axes[2].set(ylabel="Top-1 change (percentage points)")
    axes[2].tick_params(axis="x", rotation=90)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; existing outputs are never overwritten")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--revision", default="f9e44c814b77203eaa57a6bdbbd535f21ede1415")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--model-dir", type=Path, help="Optional local copy of the pinned facebook/dinov2-base model")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("revision must be an immutable 40-character commit SHA")
    if args.output_dir.exists():
        parser.error("output-dir already exists; choose a new run directory")
    args.output_dir.mkdir(parents=True)
    run = {"started_utc": datetime.now(timezone.utc).isoformat(), "model": "facebook/dinov2-base",
           "revision": args.revision, "python": platform.python_version(), "model_forward_executed": False,
           "status": "preflight", "inference_complete": False, "training_steps": 0}
    try:
        run["packages"] = {}
        for package in ["numpy", "Pillow", "torch", "transformers", "safetensors"]:
            try:
                run["packages"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                run["packages"][package] = None
        run["processor"] = "Prepared object crop/padding per manifest; main.py EXIF-RGB, bicubic short-side 256, center224, ImageNet normalization"
        manifest_bytes = args.manifest.read_bytes()
        (args.output_dir / "manifest.snapshot.json").write_bytes(manifest_bytes)
        run["code_sha256"] = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                              for name in ["main.py", "augmentation_data.py", "augmentation_metrics.py", "compare_augmentation.py"]}
        manifest, audit = audit_manifest(args.manifest)
        run["query_protocol"] = audit.get("query_protocol", "independent_capture")
        write_json(args.output_dir / "data_audit.json", audit)
        if audit["status"] != "ready":
            run["status"] = "blocked_data"
            print(f"BLOCKED: {len(audit['errors'])} data/provenance errors; no model inference.")
            return 2
        if args.audit_only:
            run["status"] = "audit_passed_no_inference"
            return 0
        # Imports intentionally follow data checks: no download on invalid data.
        import torch
        import transformers
        from main import Dinov2ImageProcessor, choose_device, embed_paths, AutoModel
        from augmentation_metrics import evaluate, compare, per_carrier
        device = choose_device()
        model_source = str(args.model_dir) if args.model_dir else "facebook/dinov2-base"
        if args.model_dir:
            weight = args.model_dir / "model.safetensors"
            weight_sha = hashlib.sha256(weight.read_bytes()).hexdigest()
            if weight_sha != "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841":
                raise ValueError("Local weights do not match the historical pinned facebook/dinov2-base SHA")
            run["weights_sha256"] = weight_sha
            from transformers import Dinov2Config
            local_config = json.loads((args.model_dir / "config.json").read_text())
            # The pretrained base checkpoint has a 37x37 positional grid (518/14),
            # unlike the generic config constructor's image_size=224 default.
            if local_config.get("image_size") != 518:
                raise ValueError("Pinned facebook/dinov2-base config requires image_size=518")
            official = Dinov2Config(image_size=518)
            for field in ["hidden_size", "num_hidden_layers", "num_attention_heads", "mlp_ratio", "patch_size", "image_size", "num_channels", "hidden_act", "layer_norm_eps", "layerscale_value", "use_swiglu_ffn", "qkv_bias", "reshape_hidden_states"]:
                if local_config.get(field, getattr(official, field)) != getattr(official, field):
                    raise ValueError(f"Local DINOv2 config differs from expected base architecture: {field}")
            run["config_sha256"] = hashlib.sha256((args.model_dir / "config.json").read_bytes()).hexdigest()
        model = AutoModel.from_pretrained(model_source, revision=args.revision).to(device).eval()
        if model.config.model_type != "dinov2" or model.config.hidden_size != 768 or model.config.num_hidden_layers != 12:
            raise ValueError("Expected facebook/dinov2-base architecture")
        model.requires_grad_(False)
        processor = Dinov2ImageProcessor()
        # An actual forward hook distinguishes loaded weights from model inference.
        def record_forward(module, inputs, outputs):
            run["model_forward_executed"] = True
            run["forward_batches"] = run.get("forward_batches", 0) + 1
            if module.training or torch.is_grad_enabled() or any(p.requires_grad for p in module.parameters()):
                raise RuntimeError("Frozen inference invariant violated")
        model.register_forward_hook(record_forward)
        galleries = gallery_sets(manifest, audit["control_available"])
        queries = [r for r in manifest["images"] if r["role"] == "query"]
        needed = {r["image_id"] for r in queries} | {i for g in galleries.values() for ids in g.values() for i in ids}
        paths = {r["image_id"]: Path(r["path"]) for r in audit["input_files"] if r["image_id"] in needed}
        embedded = embed_paths(paths.values(), processor, model, device, args.batch_size)
        if set(embedded) != set(paths.values()):
            raise RuntimeError("Unreadable/skipped input: embedding set differs from frozen manifest")
        vectors = {iid: embedded[path].numpy() for iid, path in paths.items()}
        rankings, scores, summaries = {}, [], []
        for experiment, gallery in galleries.items():
            rows, candidate_scores, summary = evaluate(vectors, gallery, queries, experiment)
            rankings[experiment] = rows
            scores.extend(candidate_scores)
            summaries.append(summary)
        # Verify inputs and metadata did not change during inference.
        _, after = audit_manifest(args.manifest)
        if after != audit:
            raise RuntimeError("Inputs or manifest changed during inference")
        paired = compare(rankings)
        by_carrier = per_carrier([r for rows in rankings.values() for r in rows])
        write_csv(args.output_dir / "query_results.csv", [r for rows in rankings.values() for r in rows])
        write_csv(args.output_dir / "all_scores.csv", scores)
        write_csv(args.output_dir / "paired_changes.csv", paired)
        write_csv(args.output_dir / "per_carrier.csv", by_carrier)
        write_csv(args.output_dir / "comparison.csv", summaries)
        np.savez(args.output_dir / "embeddings.npz", **vectors)
        plot_results(summaries, paired, by_carrier, args.output_dir / "comparison.svg")
        lines = ["# Real vs real+AI DINOv2 comparison", "", "Frozen CLS → per-image L2 → mean per ID → L2 → cosine.", "",
                 "| Experiment | Queries | Gallery IDs | Top-1 | Top-3 | Mean true cosine | Mean best wrong | Mean margin |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for s in summaries:
            lines.append(f"| {s['experiment']} | {s['n_queries']} | {s['n_carriers']} | {s['top1_accuracy']:.4f} | {s['top3_accuracy']:.4f} | {s['mean_true_similarity']:.6f} | {s['mean_best_wrong_similarity']:.6f} | {s['mean_margin']:.6f} |")
        lines += ["", f"Query protocol: {run['query_protocol']}.", f"C matched-real control available: {audit['control_available']}.", "",
                  "Wrong retrievals are closed-set confusions; no calibrated open-set FP/FN is claimed.",
                  "Inspect paired_changes.csv and source images before assigning causes to improvements or regressions.",
                  "Gallery augmentation alone does not establish fine-tuning benefit.", "", "![Comparison](comparison.svg)"]
        (args.output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        run.update(status="completed", inference_complete=True, device=str(device), torch=torch.__version__,
                   numpy=np.__version__,
                   transformers=transformers.__version__, n_embedded=len(vectors),
                   embedding_file_sha256=hashlib.sha256((args.output_dir / "embeddings.npz").read_bytes()).hexdigest(),
                   resolved_model_revision=getattr(model.config, "_commit_hash", None))
        return 0
    except Exception as exc:
        run.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        print(run["error"], file=sys.stderr)
        return 1
    finally:
        run["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(args.output_dir / "execution.json", run)


if __name__ == "__main__":
    raise SystemExit(main())
