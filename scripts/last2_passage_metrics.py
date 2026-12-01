"""Rank pre-annotated physical passages at both scheduled frame and event level."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from phase8_open_set import accepted_metrics, allowed_unknown_count
from registration_count_study import unit_rows
from retrieval_metrics import rank_embeddings


@dataclass(frozen=True)
class Passage:
    """Frame crop embeddings in frozen order; None means no usable detection."""

    event_id: str
    physical_id: str
    frames: tuple[tuple[str, np.ndarray | None], ...]


def _ranking(gallery, labels, sample_ids, truth, vectors, split, level):
    available = np.array([value is not None for value in vectors], dtype=bool)
    known = np.isin(truth, labels)
    correct = np.zeros(len(truth), dtype=bool)
    scores = np.full(len(truth), -np.inf)
    ap = np.where(known, 0., np.nan)
    if available.any():
        present = np.stack([v for v in vectors if v is not None])
        ranking = rank_embeddings(gallery, labels, present, list(np.asarray(truth)[available]))
        correct[available] = ranking["top1_correct"]
        scores[available] = ranking["top1_scores"]
        ap[available] = ranking["average_precision"]
    return {"split": split, "level": level, "sample_ids": sample_ids,
            "is_known": known, "top1_correct": correct, "top1_scores": scores,
            "average_precision": ap, "available": available}


def rank_passages(gallery, passages, *, split):
    """Keep every scheduled frame and every reviewed passage in the denominator.

    Gallery values are fixed Mean Pooling prototypes. Passages are supplied by
    human-reviewed session logs, independently of tracker IDs and model scores.
    The caller verifies media, identity, session independence and paired input binding.
    """
    if split not in {"validation", "evaluation"} or len(gallery) < 2 or not passages:
        raise ValueError("Expected a physical Validation or evaluation cohort and at least two Gallery IDs")
    labels = sorted(gallery)
    prototypes = unit_rows(np.stack([gallery[k] for k in labels]))
    if prototypes.shape != (len(labels), 128):
        raise ValueError("Gallery must contain one 128D prototype per ID")
    event_ids, event_truth, event_vectors = [], [], []
    frame_ids, frame_truth, frame_vectors = [], [], []
    for passage in passages:
        if any(not isinstance(v, str) or not v.strip() for v in (passage.event_id, passage.physical_id)) or not passage.frames:
            raise ValueError("Passages require reviewed IDs and at least one scheduled frame")
        event_ids.append(passage.event_id)
        event_truth.append(passage.physical_id)
        seen = []
        for frame_id, vector in passage.frames:
            if not isinstance(frame_id, str) or not frame_id.strip():
                raise ValueError("Every scheduled frame requires a stable ID")
            frame_ids.append((passage.event_id, frame_id))
            frame_truth.append(passage.physical_id)
            if vector is not None:
                value = np.asarray(vector)
                if value.shape != (128,):
                    raise ValueError("Expected a 128D frame embedding or None")
                vector = unit_rows(value[None, :])[0]
                seen.append(vector)
            frame_vectors.append(vector)
        event_vectors.append(unit_rows(np.stack(seen).mean(axis=0, keepdims=True))[0] if seen else None)
    if len(set(event_ids)) != len(event_ids) or len(set(frame_ids)) != len(frame_ids):
        raise ValueError("An event or its scheduled frame is duplicated")
    return {"frame": _ranking(prototypes, labels, frame_ids, frame_truth, frame_vectors, split, "frame"),
            "event": _ranking(prototypes, labels, event_ids, event_truth, event_vectors, split, "event")}


def passage_metrics(ranking, threshold):
    if not np.isfinite(threshold):
        raise ValueError("Expected a finite separately calibrated threshold")
    known, present = ranking["is_known"], ranking["available"]
    correct = ranking["top1_correct"]
    accepted = present & (ranking["top1_scores"] >= threshold)
    outcome = accepted_metrics(accepted, correct, known)
    return {"level": ranking["level"], "score_threshold": float(threshold),
            "top1": float(correct[known].mean()), "mAP": float(ranking["average_precision"][known].mean()),
            "known_no_usable_crop": int(np.count_nonzero(known & ~present)),
            "unknown_no_usable_crop": int(np.count_nonzero(~known & ~present)), **outcome}


def fit_passage_threshold(ranking, fpir_limit=.05):
    """Fit frame and event policies independently, on Validation only."""
    if ranking["split"] != "validation":
        raise ValueError("Only physical Validation can determine a passage threshold")
    cap = allowed_unknown_count(fpir_limit, int(np.count_nonzero(~ranking["is_known"])))
    usable = ranking["top1_scores"][ranking["available"]]
    values = np.unique(np.r_[-1., usable, np.nextafter(1., np.inf)])
    grid = [passage_metrics(ranking, value) for value in values]
    eligible = [row for row in grid if row["unknown_accepted"] <= cap]
    return min(eligible, key=lambda row: (row["fnir"], -row["f1"], row["fpir"], -row["score_threshold"]))
