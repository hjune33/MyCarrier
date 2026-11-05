import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


SPEC = importlib.util.spec_from_file_location(
    "extract_hard_negative_candidates", Path(__file__).parents[1] / "extract_hard_negative_candidates.py")
mining = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mining)


def fixture(counts=(2, 2, 2), ids=None):
    ids = ids or [f"proxy:C{i + 1:02d}" for i in range(len(counts))]
    rows = []
    for target, count in zip(ids, counts):
        for i in range(count):
            path = f"{target.removeprefix('proxy:')}/session01/{i}.jpg"
            sha = hashlib.sha256(path.encode()).hexdigest()
            rows.append({"target_id": target, "relative_path": path, "sha256": sha,
                         "source_label": target.removeprefix("proxy:"), "view_pixel_sha256": sha,
                         "duplicate_view_group_id": "view:" + sha[:12], "split": "train", "role": "train"})
    identity = np.eye(len(ids), dtype=bool)
    relations = {"same_target": identity, "negative_allowed": ~identity,
                 "uncertain": np.zeros_like(identity), "hard_negative": np.zeros_like(identity)}
    rng = np.random.default_rng(4)
    baseline = rng.normal(size=(len(rows), 5))
    head = rng.normal(size=(len(rows), 3))
    return rows, baseline, head, ids, relations


class HardNegativeCandidateTests(unittest.TestCase):
    def test_unique_id_pairs_rank_hardest_selected_head_image(self):
        rows, base, head, ids, rel = fixture()
        head = np.array([[1, 0], [0, 1], [.999, .001], [-1, .1], [-.1, 1], [-1, -.5]])
        report = mining.extract_train_candidates(rows, base, head, ids, rel)
        self.assertEqual(report["candidate_pairs_returned"], 3)
        candidates = report["candidates"]
        self.assertEqual((candidates[0]["left_target_id"], candidates[0]["right_target_id"]), (ids[0], ids[1]))
        self.assertEqual(candidates[0]["left_path"], rows[0]["relative_path"])
        self.assertEqual(candidates[0]["right_path"], rows[2]["relative_path"])
        self.assertEqual(len({(x["left_target_id"], x["right_target_id"]) for x in candidates}), 3)
        self.assertTrue(all(x["candidate_status"] == "unverified_candidate" and not x["human_verified"] for x in candidates))
        self.assertFalse(report["label_update_performed"])
        self.assertFalse(report["test_data_used"])

    def test_rejects_validation_test_and_nontrain_roles(self):
        for split, role in [("validation", "query"), ("test", "gallery"), ("train", "query")]:
            with self.subTest(split=split, role=role):
                rows, base, head, ids, rel = fixture()
                rows[0].update(split=split, role=role)
                with self.assertRaisesRegex(ValueError, "restricted"):
                    mining.extract_train_candidates(rows, base, head, ids, rel)

    def test_contract_id_order_controls_masks_not_alphabetical_sort(self):
        rows, base, head, ids, rel = fixture(ids=["proxy:C99", "proxy:C01", "proxy:C20"])
        rel["negative_allowed"][0, 2] = rel["negative_allowed"][2, 0] = False
        rel["uncertain"][0, 2] = rel["uncertain"][2, 0] = True
        report = mining.extract_train_candidates(rows, base, head, {"ids": ids}, rel)
        pairs = {(x["left_target_id"], x["right_target_id"]) for x in report["candidates"]}
        self.assertNotIn(tuple(sorted((ids[0], ids[2]))), pairs)
        self.assertEqual(report["skipped"]["masked_id_pairs"], 1)

    def test_same_target_aliases_cannot_be_mined_as_negatives(self):
        rows, base, head, ids, rel = fixture()
        rel["negative_allowed"][0, 1] = rel["negative_allowed"][1, 0] = False
        rel["same_target"][0, 1] = rel["same_target"][1, 0] = True
        report = mining.extract_train_candidates(rows, base, head, ids, rel)
        self.assertEqual(report["candidate_pairs_returned"], 2)
        self.assertFalse(any(x["left_target_id"] == ids[0] and x["right_target_id"] == ids[1] for x in report["candidates"]))

    def test_contradictory_uncertain_allowed_negative_mask_is_rejected(self):
        rows, base, head, ids, rel = fixture()
        rel["uncertain"][0, 1] = rel["uncertain"][1, 0] = True
        with self.assertRaisesRegex(ValueError, "contradict"):
            mining.extract_train_candidates(rows, base, head, ids, rel)

    def test_duplicate_raw_pixel_and_repeated_view_pairs_are_excluded(self):
        for field in ["sha256", "view_pixel_sha256", "duplicate_view_group_id"]:
            with self.subTest(field=field):
                rows, base, head, ids, rel = fixture(counts=(1, 1))
                rows[1][field] = rows[0][field]
                report = mining.extract_train_candidates(rows, base, head, ids, rel)
                self.assertEqual(report["candidate_pairs_returned"], 0)
                self.assertEqual(report["skipped"]["duplicate_image_pairs"], 1)

    def test_duplicate_best_image_does_not_hide_another_eligible_pair(self):
        rows, base, head, ids, rel = fixture(counts=(2, 2))
        head = np.array([[1, 0], [.2, 1], [1, 0], [-1, .2]])
        rows[2]["sha256"] = rows[0]["sha256"]
        report = mining.extract_train_candidates(rows, base, head, ids, rel)
        self.assertEqual(report["candidate_pairs_returned"], 1)
        candidate = report["candidates"][0]
        self.assertNotEqual((candidate["left_path"], candidate["right_path"]), (rows[0]["relative_path"], rows[2]["relative_path"]))
        self.assertEqual(candidate["eligible_image_pair_count"], 3)

    def test_missing_duplicate_or_extra_contract_targets_are_rejected(self):
        rows, base, head, ids, rel = fixture()
        for bad in [ids + [ids[0]], ids + ["proxy:missing"], ids[:-1]]:
            with self.subTest(order=bad), self.assertRaises(ValueError):
                mining.extract_train_candidates(rows, base, head, bad, rel)

    def test_duplicate_paths_and_invalid_raw_digests_are_rejected(self):
        rows, base, head, ids, rel = fixture()
        rows[1]["relative_path"] = rows[0]["relative_path"]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            mining.extract_train_candidates(rows, base, head, ids, rel)
        rows, base, head, ids, rel = fixture()
        rows[0]["sha256"] = "not-an-authenticated-digest"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            mining.extract_train_candidates(rows, base, head, ids, rel)

    def test_bad_feature_shape_nonfinite_and_zero_vectors_are_rejected(self):
        rows, base, head, ids, rel = fixture()
        for bad in [head[:-1], np.full(head.shape, np.nan), np.zeros(head.shape)]:
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                mining.extract_train_candidates(rows, base, bad, ids, rel)

    def test_normalizes_features_and_never_mutates_inputs(self):
        rows, base, head, ids, rel = fixture()
        old_rows, old_base, old_head, old_rel = copy.deepcopy(rows), base.copy(), head.copy(), copy.deepcopy(rel)
        original = mining.extract_train_candidates(rows, base, head, ids, rel)
        scaled = mining.extract_train_candidates(rows, base * 100, head * .1, ids, rel)
        self.assertEqual([(x["left_path"], x["right_path"]) for x in original["candidates"]],
                         [(x["left_path"], x["right_path"]) for x in scaled["candidates"]])
        self.assertTrue(np.allclose([x["head_hardest_pair_cosine"] for x in original["candidates"]],
                                    [x["head_hardest_pair_cosine"] for x in scaled["candidates"]]))
        self.assertEqual(rows, old_rows)
        np.testing.assert_array_equal(base, old_base)
        np.testing.assert_array_equal(head, old_head)
        for name in rel:
            np.testing.assert_array_equal(rel[name], old_rel[name])

    def test_top_k_is_bounded_and_positive(self):
        rows, base, head, ids, rel = fixture()
        self.assertEqual(mining.extract_train_candidates(rows, base, head, ids, rel, 1)["candidate_pairs_returned"], 1)
        for bad in [0, -1, True, 1.5]:
            with self.subTest(value=bad), self.assertRaises(ValueError):
                mining.extract_train_candidates(rows, base, head, ids, rel, bad)

    def test_writer_preserves_existing_outputs_and_never_updates_labels(self):
        rows, base, head, ids, rel = fixture()
        report = mining.extract_train_candidates(rows, base, head, ids, rel)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            label = root / "id_reviews.csv"
            label.write_bytes(b"original reviewer decisions\r\n")
            out = root / "candidates"
            result = mining.write_candidate_package(report, out, context={"selected_method": "fixture"})
            self.assertEqual(result["candidate_count"], 3)
            with self.assertRaisesRegex(ValueError, "already exists"):
                mining.write_candidate_package(report, out)
            self.assertEqual(label.read_bytes(), b"original reviewer decisions\r\n")
            data = json.loads((out / "candidates.json").read_text())
            self.assertFalse(data["label_update_performed"])
            self.assertEqual(data["context"]["selected_method"], "fixture")
            ledger = json.loads((out / "sha256.json").read_text())
            self.assertEqual(ledger["candidates.csv"], hashlib.sha256((out / "candidates.csv").read_bytes()).hexdigest())

    def test_writer_does_not_overlap_original_image_root(self):
        rows, base, head, ids, rel = fixture()
        report = mining.extract_train_candidates(rows, base, head, ids, rel)
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source"
            source.mkdir()
            with self.assertRaisesRegex(ValueError, "overlap"):
                mining.write_candidate_package(report, source / "results", data_root=source)


if __name__ == "__main__":
    unittest.main()
