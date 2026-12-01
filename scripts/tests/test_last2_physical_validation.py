"""Paired direction overlays and Validation-only passage calibration."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import last2_directional_study as angles
from last2_passage_metrics import Passage, fit_passage_threshold, passage_metrics, rank_passages


def media(label, index, role, scope):
    path = f"{label}:{index:02d}"
    return {"source_label": label, "relative_path": path, "raw_sha256": path, "pixel_sha256": path,
            "view_group": path, "leakage_group": label, "partition": scope, "role": role}


def reviewed_fixture(scope="validation"):
    rows, review = [], []
    for label in ("K1", "K2"):
        for j, angle in enumerate(("front", "rear", "upper_left", "upper_right", None)):
            row = media(label, j, "gallery" if j == 0 else "query_known", scope)
            if angle:
                review.append({"index": len(rows), "angle": angle, "evidence": "reviewed visual surface",
                               "raw_sha256": row["raw_sha256"]})
            rows.append(row)
    return rows + [media("U", 0, "query_unknown", scope)], review


def test_two_by_two_use_identical_queries_and_different_registration_union():
    rows, review = reviewed_fixture()
    c = angles.study_cohort(rows, review, [], "front_rear_vs_opposite_obliques", "validation")
    assert c["matched_ids"] == c["known_queries"] == 2
    assert c["panel"]["query"] == [4, 9, 10]
    assert c["arm_positions"] == [[0, 1], [2, 3]]


def test_three_photo_arm_reuses_front_rear_and_removes_extra_query_from_both():
    rows, review = reviewed_fixture()
    c = angles.study_cohort(rows, review, [], "front_rear_vs_plus_oblique", "validation")
    assert c["arm_positions"] == [[0, 1], [0, 1, 2]]
    assert c["panel"]["query"] == [3, 4, 8, 9, 10]
    assert not {2, 7} & set(c["panel"]["query"])


def test_uncertain_angle_and_related_surviving_view_cannot_enter_pair():
    rows, review = reviewed_fixture()
    review[2]["angle"] = "upper_oblique"
    rows[9]["view_group"] = rows[8]["view_group"]
    c = angles.study_cohort(rows, review, [], "front_rear_vs_opposite_obliques", "validation")
    assert c["panel"] is None and c["matched_ids"] == 0


def test_review_must_bind_to_media_and_protected_test_rejected():
    rows, review = reviewed_fixture()
    review[1]["raw_sha256"] = "wrong"
    with pytest.raises(ValueError, match="unbound"):
        angles.study_cohort(rows, review, [], "front_rear_vs_plus_oblique", "validation")
    rows[0]["partition"] = "test"
    with pytest.raises(ValueError, match="locked development"):
        angles.study_cohort(rows, review, [], "front_rear_vs_plus_oblique", "validation")


def test_proxy_without_validation_policy_has_ranks_without_open_set_metrics():
    rows, review = reviewed_fixture("proxy")
    key = "front_rear_vs_opposite_obliques"
    c = angles.study_cohort(rows, review, [], key, "proxy")
    vectors = np.eye(len(rows), 128)
    policies = {}
    results, pairs = angles.evaluate(rows, "proxy", {key: c}, {"epoch4": vectors}, policies)
    assert len(results) == 2 and not policies
    assert all(r["top1"] is not None and r["fnir"] is None and r["fpir"] is None for r in results)
    assert pairs[0]["decision_transitions"] is None


def test_missing_crops_count_and_both_units_use_the_same_scheduled_frames():
    a, b = np.eye(2, 128)
    passages = [Passage("K1p", "K1", (("f1", a), ("f2", None))),
                Passage("K2p", "K2", (("f1", None), ("f2", None))),
                Passage("U1p", "U1", (("f1", a), ("f2", None))),
                Passage("U2p", "U2", (("f1", None), ("f2", None)))]
    ranked = rank_passages({"K1": a, "K2": b}, passages, split="validation")
    frame = passage_metrics(ranked["frame"], .9)
    event = passage_metrics(ranked["event"], .9)
    assert frame["query_count"] == 8 and event["query_count"] == 4
    assert frame["known_no_usable_crop"] == 3 and event["known_no_usable_crop"] == 1
    assert frame["top1"] == frame["mAP"] == 0.25
    assert event["top1"] == event["mAP"] == event["fnir"] == event["fpir"] == 0.5
    assert fit_passage_threshold(ranked["event"])["score_threshold"] > 1


def test_event_mean_uses_individually_normalized_frames():
    a, b = np.eye(2, 128)
    events = [Passage("case", "K1", (("0", a), ("1", a * 0.1), ("2", b * 200))),
              Passage("other", "U", (("0", None),))]
    ranked = rank_passages({"K1": a, "K2": b}, events, split="evaluation")
    assert passage_metrics(ranked["frame"], .8)["top1"] == 2 / 3
    assert passage_metrics(ranked["event"], .8)["fnir"] == 0
    with pytest.raises(ValueError, match="Validation"):
        fit_passage_threshold(ranked["event"])


def test_duplicate_scheduled_frame_rejected():
    a, b = np.eye(2, 128)
    events = [Passage("case", "K1", (("0", a), ("0", a)))]
    with pytest.raises(ValueError, match="duplicated"):
        rank_passages({"K1": a, "K2": b}, events, split="evaluation")
