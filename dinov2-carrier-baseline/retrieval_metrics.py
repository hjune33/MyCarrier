"""Shared cosine retrieval and Validation-only threshold metrics.

This module has no model, image, or dataset I/O. A gallery entry is one identity
prototype, as in the original Baseline's normalized mean registration vector.
Unknown queries have no gallery positive and are excluded from Top-1 and mAP.
Open-set identification metrics also count an accepted wrong known identity as
both a false positive identification and a missed true identification.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


THRESHOLD_SELECTION_POLICY = {
    "split": "validation",
    "objective": "max_identity_f1",
    "tie_break": ["min_fpir", "max_threshold"],
    "acceptance_rule": "top1_cosine >= threshold",
    "candidate_rule": "unique_validation_top1_scores_plus_-1_and_nextafter_1",
}


def _float_array(value: Any, name: str, dimensions: int) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real values")
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if array.ndim != dimensions or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite {dimensions}D array")
    return array


def _bool_array(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D boolean array")
    if array.dtype.kind != "b":
        if array.dtype.kind not in "iuf" or not np.isin(array, (0, 1)).all():
            raise ValueError(f"{name} must contain boolean or 0/1 values")
    return array.astype(bool, copy=False)


def _identity_list(value: Sequence[str], count: int, name: str) -> list[str]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of identity strings")
    identities = list(value)
    if len(identities) != count or any(not isinstance(x, str) or not x for x in identities):
        raise ValueError(f"{name} must match the vectors and contain nonempty strings")
    return identities


def _unit_vectors(value: Any, name: str) -> np.ndarray:
    vectors = _float_array(value, name, 2)
    if not vectors.shape[0] or not vectors.shape[1]:
        raise ValueError(f"{name} must have at least one vector and feature")
    # Scale before the norm so finite large/tiny input values do not overflow or
    # underflow. This does not alter the cosine direction or mutate the input.
    scale = np.max(np.abs(vectors), axis=1)
    if np.any(scale == 0):
        raise ValueError(f"{name} contains a zero-norm vector")
    scaled = vectors / scale[:, None]
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def rank_embeddings(
    gallery_vectors: Any,
    gallery_ids: Sequence[str],
    query_vectors: Any,
    query_ids: Sequence[str],
) -> dict[str, Any]:
    """Rank cosine matches against one prototype per gallery identity.

    ``scores`` columns retain the input gallery order. ``order`` contains those
    original column indices, sorted by descending score then ascending identity
    string for an exact tie. Top-1/mAP are fractions over known queries only;
    they are ``None`` if there are no known queries. Per-query AP is NaN for an
    unknown query, which has no positive and must not enter the mAP denominator.
    """
    gallery = _unit_vectors(gallery_vectors, "gallery_vectors")
    queries = _unit_vectors(query_vectors, "query_vectors")
    if gallery.shape[1] != queries.shape[1]:
        raise ValueError("Gallery and query feature dimensions differ")
    gallery_labels = _identity_list(gallery_ids, len(gallery), "gallery_ids")
    query_labels = _identity_list(query_ids, len(queries), "query_ids")
    if len(set(gallery_labels)) != len(gallery_labels):
        raise ValueError("gallery_ids must be unique identity prototypes")

    scores = np.clip(queries @ gallery.T, -1.0, 1.0)
    labels = np.asarray(gallery_labels)
    identity_order = np.argsort(labels, kind="stable")
    order = identity_order[np.argsort(-scores[:, identity_order], axis=1, kind="stable")]
    ranked_ids = labels[order]
    known = np.isin(np.asarray(query_labels), labels)
    correct = known & (ranked_ids[:, 0] == np.asarray(query_labels))
    ap = np.full(len(queries), np.nan, dtype=np.float64)
    for index in np.flatnonzero(known):
        relevant = ranked_ids[index] == query_labels[index]
        precision_at_rank = np.cumsum(relevant) / np.arange(1, len(labels) + 1)
        ap[index] = float(np.sum(precision_at_rank * relevant) / np.sum(relevant))
    known_count = int(known.sum())
    return {
        "scores": scores,
        "order": order,
        "gallery_ids": gallery_labels,
        "query_ids": query_labels,
        "top1_ids": ranked_ids[:, 0].tolist(),
        "top1_scores": scores[np.arange(len(queries)), order[:, 0]],
        "top1_correct": correct,
        "is_known": known,
        "average_precision": ap,
        "known_query_count": known_count,
        "unknown_query_count": int(len(queries) - known_count),
        "gallery_identity_count": len(gallery_labels),
        "query_count": len(query_labels),
        "top1_correct_count": int(correct.sum()),
        "top1_accuracy": float(correct[known].mean()) if known_count else None,
        "mAP": float(ap[known].mean()) if known_count else None,
        "retrieval_metric_denominator": "known_queries_only",
    }


def _open_set_inputs(
    top1_scores: Any, correct: Any, is_known: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = _float_array(top1_scores, "top1_scores", 1)
    correct_array = _bool_array(correct, "correct")
    known = _bool_array(is_known, "is_known")
    if not len(scores) or len(scores) != len(correct_array) or len(scores) != len(known):
        raise ValueError("Open-set inputs must have the same nonzero length")
    if np.any(correct_array & ~known):
        raise ValueError("An unknown identity cannot be a correct gallery identification")
    return scores, correct_array, known


def _fraction(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def open_set_metrics(
    top1_scores: Any, correct: Any, is_known: Any, threshold: float
) -> dict[str, float | int | None]:
    """Measure query-level open-set identification at a fixed threshold.

    Precision/recall/F1 count an accepted wrong known identity as both FP and FN.
    FPIR is the fraction of unknown queries accepted. FNIR is the fraction of
    known queries not correctly identified and accepted (rejection or wrong ID).
    FPIR/FNIR are None if their respective population is absent. P/R/F1 use the
    usual zero convention for an empty event denominator; population counts are
    always included so such an absent population cannot be mistaken for success.
    """
    scores, correct_array, known = _open_set_inputs(top1_scores, correct, is_known)
    try:
        threshold = float(threshold)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Threshold must be finite") from exc
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    accepted = scores >= threshold
    known_count = int(known.sum())
    unknown_count = int((~known).sum())
    correct_accept = int(np.sum(known & correct_array & accepted))
    wrong_accept = int(np.sum(known & ~correct_array & accepted))
    known_reject = int(np.sum(known & ~accepted))
    unknown_accept = int(np.sum(~known & accepted))
    unknown_reject = int(np.sum(~known & ~accepted))
    tp, fp = correct_accept, wrong_accept + unknown_accept
    fn, tn = known_reject + wrong_accept, unknown_reject
    detection_tp = correct_accept + wrong_accept
    return {
        "threshold": threshold,
        "precision": _fraction(tp, tp + fp),
        "recall": _fraction(tp, tp + fn),
        "f1": _fraction(2 * tp, 2 * tp + fp + fn),
        "accuracy": _fraction(correct_accept + unknown_reject, len(scores)),
        "fpir": unknown_accept / unknown_count if unknown_count else None,
        "fnir": fn / known_count if known_count else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "query_count": len(scores),
        "known_query_count": known_count,
        "unknown_query_count": unknown_count,
        "known_correct_accepted": correct_accept,
        "known_misidentified": wrong_accept,
        "known_rejected": known_reject,
        "unknown_accepted": unknown_accept,
        "unknown_rejected": unknown_reject,
        "known_rejection_rate": known_reject / known_count if known_count else None,
        "known_misidentification_rate": wrong_accept / known_count if known_count else None,
        "detection_precision": _fraction(detection_tp, detection_tp + unknown_accept),
        "detection_recall": _fraction(detection_tp, known_count),
        "detection_f1": _fraction(2 * detection_tp, 2 * detection_tp + unknown_accept + known_reject),
    }


def select_validation_threshold(ranking: Mapping[str, Any]) -> dict[str, Any]:
    """Select a threshold from Validation top-1 scores only.

    All distinct acceptance states are covered by the unique cosine scores,
    -1 (accept all), and nextafter(1, +inf) (accept none). Ties in the maximum
    identification F1 prefer lower FPIR, then the larger threshold. Both known
    and unknown Validation queries are required for open-set calibration. A
    supplied ``split`` marker other than "validation" is explicitly rejected.
    """
    if ranking.get("split", "validation") != "validation":
        raise ValueError("Threshold selection is restricted to Validation")
    scores, correct, known = _open_set_inputs(
        ranking["top1_scores"], ranking["top1_correct"], ranking["is_known"]
    )
    if not known.any() or known.all():
        raise ValueError("Validation calibration requires known and unknown queries")
    if np.any((scores < -1.0) | (scores > 1.0)):
        raise ValueError("Validation cosine scores must lie in [-1, 1]")
    candidates = np.unique(np.concatenate(([-1.0], scores, [np.nextafter(1.0, np.inf)])))
    sweep = [open_set_metrics(scores, correct, known, threshold) for threshold in candidates]
    best = max(sweep, key=lambda row: (row["f1"], -row["fpir"], row["threshold"]))
    return {
        "selected_threshold": best["threshold"],
        "selected_metrics": dict(best),
        "sweep_rows": sweep,
        "candidate_count": len(sweep),
        "selection_policy": {**THRESHOLD_SELECTION_POLICY, "tie_break": list(THRESHOLD_SELECTION_POLICY["tie_break"])},
    }


def pairwise_threshold_metrics(
    is_same: Any, similarities: Any, thresholds: Any
) -> list[dict[str, float | int]]:
    """Legacy pair-level threshold table, shared without changing its meaning.

    This is distinct from query-level open-set identification. It preserves the
    original Baseline's column names and zero-denominator conventions.
    """
    truth = _bool_array(is_same, "is_same")
    scores = _float_array(similarities, "similarities", 1)
    levels = _float_array(thresholds, "thresholds", 1)
    if len(truth) != len(scores):
        raise ValueError("is_same and similarities lengths differ")
    rows = []
    for threshold in levels:
        predicted = scores >= threshold
        tp = int(np.sum(truth & predicted))
        fp = int(np.sum(~truth & predicted))
        fn = int(np.sum(truth & ~predicted))
        tn = int(np.sum(~truth & ~predicted))
        precision = _fraction(tp, tp + fp)
        recall = _fraction(tp, tp + fn)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({
            "threshold": float(threshold), "precision": precision, "recall": recall,
            "f1": f1, "accuracy": _fraction(tp + tn, len(truth)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        })
    return rows
