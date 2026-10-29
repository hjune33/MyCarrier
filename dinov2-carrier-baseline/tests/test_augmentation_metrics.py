"""Analytic vector tests only: these are not DINOv2 experiment results."""

import json
import math
import sys
import unittest
from pathlib import Path

# Support discovery from the repository root as well as the baseline folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from augmentation_metrics import compare, evaluate, per_carrier


class AugmentationMetricsTests(unittest.TestCase):
    def setUp(self):
        self.vectors = {"x": np.array([2.0, 0.0]), "y": np.array([0.0, 6.0]),
                        "minus_x": np.array([-1.0, 0.0]), "q": np.array([1.0, 1.0])}
        self.queries = [{"image_id": "q", "carrier_id": "bag1"}]

    def test_normalize_each_view_before_mean_then_normalize_prototype(self):
        ranking, scores, summary = evaluate(self.vectors, {"bag1": ["x", "y"], "bag2": ["minus_x"]}, self.queries, "A")
        self.assertAlmostEqual(ranking[0]["true_similarity"], 1.0)
        self.assertAlmostEqual(ranking[0]["best_wrong_similarity"], -1 / math.sqrt(2))
        self.assertAlmostEqual(ranking[0]["margin"], 1 + 1 / math.sqrt(2))
        self.assertEqual(summary["top1_accuracy"], 1.0)
        self.assertEqual(summary["top3_accuracy"], 1.0)
        self.assertEqual(len(scores), 2)
        self.assertEqual(sum(row["is_same"] for row in scores), 1)
        self.assertEqual(json.loads(ranking[0]["top3_ids"]), ["bag1", "bag2"])

    def test_tie_order_true_rank_and_top3_are_consistent(self):
        vectors = {"a": [1, 0], "b": [-1, 0], "c": [0, 1], "d": [0, -1], "q": [0, 1]}
        gallery = {key: [key] for key in ("d", "b", "c", "a")}
        ranking, _, _ = evaluate(vectors, gallery, [{"image_id": "q", "carrier_id": "d"}], "A")
        row = ranking[0]
        self.assertEqual(json.loads(row["top3_ids"]), ["c", "a", "b"])
        self.assertEqual(row["true_rank"], 4)
        self.assertFalse(row["top1_correct"])
        self.assertFalse(row["top3_correct"])
        self.assertEqual(row["best_wrong_id"], "c")
        self.assertEqual(row["margin"], -2)

    def paired_results(self):
        vectors = {"x": [1, 0], "y": [0, 1], "ai": [0, 4], "extra": [0, 2], "q1": [1, 2], "q2": [2, 3]}
        queries = [{"image_id": "q1", "carrier_id": "one"}, {"image_id": "q2", "carrier_id": "two"}]
        a, _, _ = evaluate(vectors, {"one": ["x"], "two": ["y"]}, queries, "A")
        b, _, _ = evaluate(vectors, {"one": ["x", "ai"], "two": ["y"]}, queries, "B")
        c, _, _ = evaluate(vectors, {"one": ["x"], "two": ["y", "extra"]}, queries, "C")
        return a, b, c

    def test_augmentation_can_improve_and_worsen_different_queries(self):
        a, b, c = self.paired_results()
        rows = compare({"B": list(reversed(b)), "C": c, "A": a})
        self.assertEqual(rows[0]["B_vs_A_outcome"], "improved")
        self.assertEqual(rows[1]["B_vs_A_outcome"], "worsened")
        self.assertGreater(rows[0]["B_minus_A_margin"], 0)
        self.assertLess(rows[1]["B_minus_A_margin"], 0)
        self.assertEqual(rows[0]["C_vs_A_outcome"], "unchanged")
        self.assertAlmostEqual(rows[0]["C_minus_A_margin"], 0)
        self.assertEqual(rows[0]["B_vs_A_top3_outcome"], "unchanged")
        self.assertAlmostEqual(rows[0]["B_minus_A_true_similarity"], b[0]["true_similarity"] - a[0]["true_similarity"])

    def test_summary_macro_and_carrier_aggregation(self):
        vectors = {"x": [1, 0], "y": [0, 1], "q1": [1, 0], "q2": [1, 0], "q3": [1, 0]}
        queries = [{"image_id": "q1", "carrier_id": "one"}, {"image_id": "q2", "carrier_id": "one"},
                   {"image_id": "q3", "carrier_id": "two"}]
        rankings, _, summary = evaluate(vectors, {"one": ["x"], "two": ["y"]}, queries, "A")
        self.assertAlmostEqual(summary["top1_accuracy"], 2 / 3)
        self.assertEqual(summary["macro_top1_accuracy"], 0.5)
        by_carrier = per_carrier(rankings)
        self.assertEqual([row["n_queries"] for row in by_carrier], [2, 1])
        self.assertEqual([row["top1_accuracy"] for row in by_carrier], [1, 0])
        self.assertEqual(per_carrier([]), [])

    def test_missing_nonfinite_wrong_dimension_and_zero_embeddings_fail(self):
        for invalid in (None, [float("nan"), 1], [0, 0], [[1, 2]], [1, 2, 3]):
            with self.subTest(invalid=invalid):
                vectors = dict(self.vectors)
                if invalid is None:
                    del vectors["q"]
                else:
                    vectors["q"] = invalid
                with self.assertRaises(ValueError):
                    evaluate(vectors, {"bag1": ["x"], "bag2": ["y"]}, self.queries, "A")

    def test_empty_duplicate_unknown_identity_and_cancelled_prototype_fail(self):
        for gallery, queries in (
            ({"bag1": ["x"]}, self.queries),
            ({"bag1": [], "bag2": ["y"]}, self.queries),
            ({"bag1": ["x", "x"], "bag2": ["y"]}, self.queries),
            ({"bag1": ["x"], "bag2": ["x"]}, self.queries),
            ({"bag1": ["x"], "bag2": ["y"]}, []),
            ({"bag1": ["x"], "bag2": ["y"]}, self.queries * 2),
            ({"bag1": ["x"], "bag2": ["y"]}, [{"image_id": "q", "carrier_id": "missing"}]),
            ({"bag1": ["x", "minus_x"], "bag2": ["y"]}, self.queries),
        ):
            with self.subTest(gallery=gallery, queries=queries):
                with self.assertRaises(ValueError):
                    evaluate(self.vectors, gallery, queries, "A")

    def test_comparison_rejects_unpaired_queries_and_identity_changes(self):
        a, b, _ = self.paired_results()
        for experiments in (
            {"A": a}, {"A": a, "B": []}, {"A": a, "B": b[:1]},
            {"A": a, "B": b + b[:1]}, {"A": a, "B": b, "D": b},
            {"A": a, "B": [{**b[0], "carrier_id": "changed"}, b[1]]},
        ):
            with self.subTest(experiments=list(experiments)):
                with self.assertRaises(ValueError):
                    compare(experiments)


if __name__ == "__main__":
    unittest.main()
