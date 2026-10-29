"""Deterministic prototype/cosine metrics for the paired augmentation experiment.

This module performs no model inference. Tests using analytic vectors verify
metric calculations and must never be treated as DINOv2 performance evidence.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


def _unit(vector: np.ndarray, label: str) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{label}: expected a finite, nonempty 1-D embedding")
    norm = float(np.linalg.norm(array))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError(f"{label}: embedding norm must be finite and nonzero")
    return array / norm


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Cannot aggregate zero queries")
    return {
        "n_queries": len(rows),
        "top1_accuracy": float(np.mean([row["top1_correct"] for row in rows])),
        "top3_accuracy": float(np.mean([row["top3_correct"] for row in rows])),
        "mean_true_similarity": float(np.mean([row["true_similarity"] for row in rows])),
        "mean_best_wrong_similarity": float(np.mean([row["best_wrong_similarity"] for row in rows])),
        "mean_margin": float(np.mean([row["margin"] for row in rows])),
    }


def evaluate(
    embeddings: dict[str, np.ndarray],
    gallery: dict[str, list[str]],
    queries: list[dict[str, str]],
    experiment: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Evaluate normalized mean ID prototypes against a fixed query list.

    Accuracy values are fractions in [0, 1]. Top-3 means Top-min(3, N), and
    ``n_carriers`` exposes when that metric is trivial. Score ties are resolved
    by ascending carrier ID, consistently for both accuracy and true rank.
    """
    if len(gallery) < 2:
        raise ValueError("At least two gallery carriers are required to measure an impostor margin")
    if not queries:
        raise ValueError("At least one query is required")
    if any(not isinstance(carrier_id, str) or not carrier_id for carrier_id in gallery):
        raise ValueError("Gallery carrier IDs must be nonempty strings")

    image_owner: dict[str, str] = {}
    required: set[str] = set()
    for carrier_id, image_ids in gallery.items():
        if not image_ids:
            raise ValueError(f"Gallery carrier {carrier_id} has no images")
        for image_id in image_ids:
            if image_id in image_owner:
                raise ValueError(f"Gallery image {image_id} occurs more than once")
            image_owner[image_id] = carrier_id
            required.add(image_id)
    query_ids: set[str] = set()
    for query in queries:
        image_id, carrier_id = query["image_id"], query["carrier_id"]
        if image_id in query_ids:
            raise ValueError(f"Duplicate query image ID: {image_id}")
        if carrier_id not in gallery:
            raise ValueError(f"Query {image_id} has no gallery carrier: {carrier_id}")
        query_ids.add(image_id)
        required.add(image_id)

    missing = required - embeddings.keys()
    if missing:
        raise ValueError(f"Missing embeddings: {', '.join(sorted(missing))}")
    units = {image_id: _unit(embeddings[image_id], image_id) for image_id in sorted(required)}
    if len({vector.shape for vector in units.values()}) != 1:
        raise ValueError("All embedding dimensions must match")

    prototypes: dict[str, np.ndarray] = {}
    for carrier_id in sorted(gallery):
        mean = np.mean([units[image_id] for image_id in gallery[carrier_id]], axis=0)
        if float(np.linalg.norm(mean)) <= 1e-12:
            raise ValueError(f"Carrier {carrier_id} has a zero or numerically unstable mean prototype")
        prototypes[carrier_id] = _unit(mean, f"prototype {carrier_id}")

    ranking_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    for query in queries:
        image_id, carrier_id = query["image_id"], query["carrier_id"]
        scores = {
            candidate: float(np.clip(np.dot(units[image_id], prototype), -1.0, 1.0))
            for candidate, prototype in prototypes.items()
        }
        ranked = sorted(scores, key=lambda candidate: (-scores[candidate], candidate))
        best_wrong_id = next(candidate for candidate in ranked if candidate != carrier_id)
        true_rank = ranked.index(carrier_id) + 1
        ranking_rows.append({
            "experiment": experiment,
            "image_id": image_id,
            "carrier_id": carrier_id,
            "predicted_id": ranked[0],
            "top1_correct": ranked[0] == carrier_id,
            "top3_correct": true_rank <= min(3, len(ranked)),
            "true_rank": true_rank,
            "true_similarity": scores[carrier_id],
            "best_wrong_id": best_wrong_id,
            "best_wrong_similarity": scores[best_wrong_id],
            "margin": scores[carrier_id] - scores[best_wrong_id],
            "top3_ids": json.dumps(ranked[:3], ensure_ascii=False),
        })
        for candidate in sorted(scores):
            score_rows.append({
                "experiment": experiment,
                "image_id": image_id,
                "carrier_id": carrier_id,
                "candidate_id": candidate,
                "is_same": candidate == carrier_id,
                "similarity": scores[candidate],
            })

    carrier_rows = per_carrier(ranking_rows)
    summary = {
        "experiment": experiment,
        **_aggregate(ranking_rows),
        "n_carriers": len(gallery),
        "macro_top1_accuracy": float(np.mean([row["top1_accuracy"] for row in carrier_rows])),
    }
    return ranking_rows, score_rows, summary


def _outcome(before: bool, after: bool) -> str:
    if bool(before) == bool(after):
        return "unchanged"
    return "improved" if after else "worsened"


def compare(rankings: Mapping[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Join A/B[/C] by image ID, requiring identical queries and true identities."""
    if not {"A", "B"}.issubset(rankings) or set(rankings) - {"A", "B", "C"}:
        raise ValueError("Paired comparison requires A and B, with optional C only")
    indexed: dict[str, dict[str, dict[str, Any]]] = {}
    for experiment, rows in rankings.items():
        if not rows:
            raise ValueError(f"Experiment {experiment} has no queries")
        indexed[experiment] = {}
        for row in rows:
            image_id = row["image_id"]
            if image_id in indexed[experiment]:
                raise ValueError(f"Duplicate query {image_id} in experiment {experiment}")
            indexed[experiment][image_id] = row
        if set(indexed[experiment]) != {row["image_id"] for row in rankings["A"]}:
            raise ValueError(f"Experiment {experiment} does not have the same query IDs as A")

    fields = (
        "predicted_id", "top1_correct", "top3_correct", "true_rank",
        "true_similarity", "best_wrong_id", "best_wrong_similarity", "margin",
    )
    paired = []
    for image_id in sorted(indexed["A"]):
        baseline = indexed["A"][image_id]
        row: dict[str, Any] = {"image_id": image_id, "carrier_id": baseline["carrier_id"]}
        for experiment in sorted(indexed):
            result = indexed[experiment][image_id]
            if result["carrier_id"] != baseline["carrier_id"]:
                raise ValueError(f"Query {image_id} changes true identity in experiment {experiment}")
            row.update({f"{experiment}_{field}": result[field] for field in fields})
            if experiment != "A":
                for field in ("true_similarity", "best_wrong_similarity", "margin"):
                    row[f"{experiment}_minus_A_{field}"] = result[field] - baseline[field]
                row[f"{experiment}_vs_A_outcome"] = _outcome(baseline["top1_correct"], result["top1_correct"])
                row[f"{experiment}_vs_A_top3_outcome"] = _outcome(baseline["top3_correct"], result["top3_correct"])
        paired.append(row)
    return paired


def per_carrier(rankings: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate each experiment/carrier group without weighting large groups twice."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rankings:
        grouped[(row["experiment"], row["carrier_id"])].append(row)
    return [
        {"experiment": experiment, "carrier_id": carrier_id, **_aggregate(rows)}
        for (experiment, carrier_id), rows in sorted(grouped.items())
    ]
