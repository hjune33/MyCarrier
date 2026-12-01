"""Compare only the historical Phase12 cohort, after checkpoint selection."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from train_last2_continuation import (
    ROOT, configure, embed, open_set_metrics, read_json, require_digest, restore,
    frozen_digest, assert_frozen_unchanged, swap_bytes, write_json,
)
from dinov2_features import Dinov2ImageProcessor
from retrieval_metrics import rank_embeddings
from video_reid.protocol import aggregate_vectors
from video_reid.reidentify import _validated_crop

RUN = ROOT / "carrier-runs/phase12-video-2026-11-19"
SUMMARY_SHA = "e00b38f05378ff0659093e8f00fe643fafb037f2823fdbddde1257a74e5d91ae"


def measure(vectors, galleries, query_rows, threshold):
    ids = sorted(galleries)
    prototypes = [aggregate_vectors([vectors[key] for key in galleries[label]]) for label in ids]
    queries = [aggregate_vectors([vectors[key] for key in row["used_observation_ids"]]) for row in query_rows]
    ranking = rank_embeddings(prototypes, ids, queries, [row["physical_annotation_key"] for row in query_rows])
    return {"top1": ranking["top1_accuracy"], "mAP": ranking["mAP"], "score_threshold": threshold,
            **open_set_metrics(ranking["top1_scores"], ranking["top1_correct"], ranking["is_known"], threshold)}


def regression(output):
    if not (output / "proxy-results.json").is_file():
        raise ValueError("Complete the sealed still-image Proxy comparison first")
    lock = read_json(output / "proxy-operating-lock.json")
    if lock["threshold_source"] != "validation":
        raise ValueError("Regression cannot set the operating point")
    reid = RUN / "reid-v1"
    require_digest(reid / "summary.json", SUMMARY_SHA)
    history = read_json(reid / "summary.json")
    for name in ("selection.json", "paired-results.json", "embeddings.npz"):
        require_digest(reid / name, history["artifact_sha256"][name])
    selection = read_json(reid / "selection.json")
    if (len(selection["metric_cohort_endpoint_ids"]) != 20
            or history["model"]["checkpoint_sha256"] != lock["baseline_checkpoint_sha256"]):
        raise ValueError("Unexpected Phase12 baseline cohort or model")
    gallery = selection["gallery"]
    q = read_json(reid / "paired-results.json")["operating_points"]["fpir5"]
    methods = {"single": q["single"], "mean2": q["mean"]}
    endpoints = selection["metric_cohort_endpoint_ids"]
    if any([r["endpoint_observation_id"] for r in rows] != endpoints for rows in methods.values()):
        raise ValueError("Phase12 Query endpoints changed")
    needed = sorted({key for keys in gallery.values() for key in keys}
                    | {key for rows in methods.values() for r in rows for key in r["used_observation_ids"]})
    with np.load(reid / "embeddings.npz", allow_pickle=False) as prior:
        base = dict(zip(prior["observation_ids"].tolist(), prior["embeddings"], strict=True))
    baseline = {method: measure(base, gallery, rows, lock["baseline_threshold"]) for method, rows in methods.items()}
    source_rows = {}
    for video in sorted({key.split(":")[0] for key in needed}):
        manifest = RUN / "crops-v1" / video / "observations.json"
        require_digest(manifest, selection["source_inputs_sha256"][str(manifest)])
        source_rows.update({r["observation_id"]: r for r in read_json(manifest)["observations"]})
    images = []
    try:
        for ident in needed:
            row = source_rows[ident]
            if selection["source_inputs_sha256"].get(row["crop_path"]) != row["crop_raw_sha256"]:
                raise ValueError("Crop is outside the sealed observation set")
            images.append(_validated_crop(row))
        pixels = Dinov2ImageProcessor()(images, return_tensors="pt")["pixel_values"]
    finally:
        for image in images:
            image.close()
    initial_swap = swap_bytes()
    require_digest(output / "config.json", lock["config_sha256"])
    model = restore(output / lock["checkpoint"], read_json(output / "config.json"), lock["checkpoint_sha256"])
    model.requires_grad_(False)
    assert_frozen_unchanged(model, lock["model_state_sha256"])
    vectors = dict(zip(needed, embed(model, pixels, initial_swap), strict=True))
    assert_frozen_unchanged(model, lock["model_state_sha256"])
    candidate = {method: measure(vectors, gallery, rows, lock["candidate_threshold"]) for method, rows in methods.items()}
    report = {"scope": "previously reviewed Phase12 detected crops, 3 Known and 17 Unknown windows",
              "videos_in_cohort": len({v.split(":")[0] for v in endpoints}),
              "new_candidate_crop_embeddings": len(vectors), "baseline_cache_reused": True,
              "redecoded_video_frames": 0, "used_for_selection_or_training": False,
              "threshold_source": "validation", "baseline": baseline, "candidate": candidate}
    write_json(output / "airport-regression.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    configure()
    regression(args.output)
