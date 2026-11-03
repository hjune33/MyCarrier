"""Hand-checked retrieval and open-set metrics; no model or dataset required."""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from retrieval_metrics import (
    open_set_metrics,
    pairwise_threshold_metrics,
    rank_embeddings,
    select_validation_threshold,
)


def test_known_retrieval_ap_and_unknown_exclusion_are_hand_checked():
    ranking = rank_embeddings(
        np.eye(3), ["A", "B", "C"],
        [[1, 0, 0], [2, 1, 0], [4, 2, 1], [0, 0, 2]], ["A", "B", "C", "unknown"],
    )
    assert ranking["top1_ids"] == ["A", "A", "A", "C"]
    assert ranking["known_query_count"] == 3
    assert ranking["unknown_query_count"] == 1
    assert ranking["top1_accuracy"] == pytest.approx(1 / 3)
    assert ranking["mAP"] == pytest.approx(11 / 18)
    np.testing.assert_allclose(ranking["average_precision"][:3], [1, 1 / 2, 1 / 3])
    assert np.isnan(ranking["average_precision"][3])
    assert not ranking["top1_correct"][3]


def test_gallery_score_ties_use_identity_order_and_keep_original_score_columns():
    ranking = rank_embeddings([[1, 0], [2, 0], [3, 0]], ["z", "a", "m"], [[1, 0]], ["m"])
    assert ranking["gallery_ids"] == ["z", "a", "m"]
    assert ranking["order"].tolist() == [[1, 2, 0]]
    assert ranking["top1_ids"] == ["a"]
    assert ranking["average_precision"].tolist() == [0.5]
    np.testing.assert_allclose(ranking["scores"], [[1, 1, 1]])


def test_normalization_handles_scaled_vectors_without_modifying_inputs():
    gallery = np.array([[1e300, 0], [0, 1e-300]])
    query = np.array([[1e-300, 0]])
    original_gallery, original_query = gallery.copy(), query.copy()
    ranking = rank_embeddings(gallery, ["A", "B"], query, ["A"])
    np.testing.assert_allclose(ranking["scores"], [[1, 0]])
    np.testing.assert_array_equal(gallery, original_gallery)
    np.testing.assert_array_equal(query, original_query)


def test_unknown_only_queries_have_no_closed_set_score():
    ranking = rank_embeddings([[1, 0]], ["A"], [[1, 0], [0, 1]], ["U1", "U2"])
    assert ranking["top1_accuracy"] is None
    assert ranking["mAP"] is None
    assert ranking["known_query_count"] == 0
    assert np.isnan(ranking["average_precision"]).all()


@pytest.mark.parametrize("gallery,ids,queries,truth,match", [
    ([[0, 0]], ["A"], [[1, 0]], ["A"], "zero-norm"),
    ([[1, 0]], ["A"], [[np.nan, 0]], ["A"], "finite"),
    ([[np.inf, 0]], ["A"], [[1, 0]], ["A"], "finite"),
    ([[1, 0]], ["A"], [[1, 0, 0]], ["A"], "dimensions"),
    ([[1, 0], [0, 1]], ["A", "A"], [[1, 0]], ["A"], "unique"),
    ([[1, 0]], [""], [[1, 0]], ["A"], "nonempty"),
    ([[1, 0]], ["A"], np.empty((0, 2)), [], "at least"),
    (np.empty((0, 2)), [], [[1, 0]], ["A"], "at least"),
    ([1, 0], ["A"], [[1, 0]], ["A"], "2D"),
    ([[1 + 1j, 0]], ["A"], [[1, 0]], ["A"], "real"),
])
def test_invalid_embeddings_do_not_produce_a_successful_evaluation(gallery, ids, queries, truth, match):
    with pytest.raises(ValueError, match=match):
        rank_embeddings(gallery, ids, queries, truth)


def test_open_set_wrong_known_acceptance_counts_as_fp_and_fn():
    # Correct accept; wrong-ID accept; known reject; unknown accept; unknown reject.
    metrics = open_set_metrics([0.9, 0.8, 0.3, 0.7, 0.2], [1, 0, 1, 0, 0], [1, 1, 1, 0, 0], 0.5)
    assert [metrics[k] for k in ("tp", "fp", "fn", "tn")] == [1, 2, 2, 1]
    assert metrics["precision"] == pytest.approx(1 / 3)
    assert metrics["recall"] == pytest.approx(1 / 3)
    assert metrics["f1"] == pytest.approx(1 / 3)
    assert metrics["fpir"] == 0.5
    assert metrics["fnir"] == pytest.approx(2 / 3)
    assert metrics["accuracy"] == 0.4
    assert metrics["known_misidentified"] == metrics["known_rejected"] == 1
    assert metrics["detection_precision"] == pytest.approx(2 / 3)
    assert metrics["detection_recall"] == pytest.approx(2 / 3)
    assert metrics["detection_f1"] == pytest.approx(2 / 3)


def test_threshold_is_inclusive_and_can_reject_a_perfect_cosine_score():
    inclusive = open_set_metrics([1.0, 0.5], [True, False], [True, False], 1.0)
    assert inclusive["tp"] == 1
    reject_all = open_set_metrics([1.0, 0.5], [True, False], [True, False], np.nextafter(1.0, np.inf))
    assert reject_all["tp"] == 0 and reject_all["known_rejected"] == 1
    assert reject_all["fpir"] == 0 and reject_all["fnir"] == 1


def test_unknown_only_metrics_do_not_invent_fnir():
    metrics = open_set_metrics([0.9, 0.2], [False, False], [False, False], 0.5)
    assert metrics["fnir"] is None and metrics["fpir"] == 0.5
    assert metrics["known_query_count"] == 0
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0


def test_known_only_metrics_do_not_invent_fpir():
    metrics = open_set_metrics([0.9, 0.2], [True, False], [True, True], 0.5)
    assert metrics["fpir"] is None and metrics["fnir"] == 0.5
    assert metrics["unknown_query_count"] == 0
    assert metrics["precision"] == 1 and metrics["recall"] == 0.5


@pytest.mark.parametrize("scores,correct,known,threshold", [
    ([], [], [], 0.5),
    ([0.5], [True, False], [True], 0.5),
    ([np.nan], [False], [False], 0.5),
    ([0.5], [True], [False], 0.5),
    ([0.5], [False], [True], np.nan),
    ([0.5], ["False"], [True], 0.5),
])
def test_invalid_open_set_inputs_are_rejected(scores, correct, known, threshold):
    with pytest.raises(ValueError):
        open_set_metrics(scores, correct, known, threshold)


def test_validation_threshold_optimizes_identification_and_prefers_lower_fpir_on_tie():
    # t=.9: TP1/FN1/FP0 -> F1=2/3, FPIR0.
    # t=.5: TP2/FN0/FP2 -> F1=2/3, FPIR1. Prefer the former.
    result = select_validation_threshold({
        "top1_scores": np.array([0.9, 0.5, 0.8, 0.7]),
        "top1_correct": np.array([True, True, False, False]),
        "is_known": np.array([True, True, False, False]),
    })
    assert result["selected_threshold"] == 0.9
    assert result["selected_metrics"]["f1"] == pytest.approx(2 / 3)
    assert result["selected_metrics"]["fpir"] == 0
    assert result["selection_policy"]["objective"] == "max_identity_f1"
    assert result["selection_policy"]["split"] == "validation"


def test_equal_scores_are_not_split_by_the_threshold_search():
    result = select_validation_threshold({
        "top1_scores": [0.5, 0.5], "top1_correct": [True, False], "is_known": [True, False],
    })
    assert result["candidate_count"] == 3
    assert result["selected_threshold"] == 0.5
    assert result["selected_metrics"]["unknown_accepted"] == 1


def test_no_correct_identification_prefers_reject_all_instead_of_false_confidence():
    result = select_validation_threshold({
        "top1_scores": [0.9, 0.1], "top1_correct": [False, False], "is_known": [True, False],
    })
    assert result["selected_threshold"] > 1.0
    assert result["selected_metrics"]["fpir"] == 0
    assert result["selected_metrics"]["fnir"] == 1


@pytest.mark.parametrize("known", [[True, True], [False, False]])
def test_open_set_calibration_needs_both_populations(known):
    with pytest.raises(ValueError, match="known and unknown"):
        select_validation_threshold({"top1_scores": [0.9, 0.2], "top1_correct": [False, False], "is_known": known})


def test_non_validation_split_marker_is_rejected_before_calibration():
    with pytest.raises(ValueError, match="restricted to Validation"):
        select_validation_threshold({"split": "test"})


def test_calibration_rejects_non_cosine_scores():
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        select_validation_threshold({"top1_scores": [1.1, 0.2], "top1_correct": [True, False], "is_known": [True, False]})


def test_legacy_pairwise_table_matches_hand_checked_original_semantics():
    rows = pairwise_threshold_metrics([True, False, True, False], [0.9, 0.8, 0.4, 0.1], [0, 0.5, 1])
    assert [list(r) for r in rows] == [["threshold", "precision", "recall", "f1", "accuracy", "tp", "fp", "fn", "tn"]] * 3
    assert [rows[0][k] for k in ("tp", "fp", "fn", "tn")] == [2, 2, 0, 0]
    assert rows[0]["f1"] == pytest.approx(2 / 3)
    assert [rows[1][k] for k in ("tp", "fp", "fn", "tn")] == [1, 1, 1, 1]
    assert rows[1]["precision"] == rows[1]["recall"] == rows[1]["f1"] == rows[1]["accuracy"] == 0.5
    assert [rows[2][k] for k in ("tp", "fp", "fn", "tn")] == [0, 0, 2, 2]
    assert rows[2]["f1"] == 0


def test_legacy_empty_pair_table_preserves_zero_conventions():
    row = pairwise_threshold_metrics([], [], [0.5])[0]
    assert row["accuracy"] == row["precision"] == row["recall"] == row["f1"] == 0
    assert all(row[k] == 0 for k in ("tp", "fp", "fn", "tn"))


def test_legacy_main_adapter_keeps_dataframe_columns_and_values():
    # This integration test runs in the model environment. The numpy-only audit
    # environment can still exercise every metric definition above.
    for module in ("torch", "transformers", "pandas", "matplotlib"):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"Legacy model environment dependency missing: {module}")
    import main
    import pandas as pd

    result = main.threshold_metrics(pd.DataFrame({"is_same": [True, False], "similarity": [0.9, 0.8]}), np.array([0.85]))
    assert list(result.columns) == ["threshold", "precision", "recall", "f1", "accuracy", "tp", "fp", "fn", "tn"]
    assert result.loc[0, "precision"] == result.loc[0, "recall"] == result.loc[0, "f1"] == 1
