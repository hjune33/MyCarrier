"""Regression checks for matching, paired populations, and calibration boundaries."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import last2_multiview_study as study


def row(label, index, role, scope="proxy"):
    binding = f"{label}:{index:02d}"
    return {"source_label": label, "relative_path": binding, "raw_sha256": binding, "pixel_sha256": binding,
            "view_group": binding, "leakage_group": label, "partition": scope, "role": role}


def proxy_rows():
    rows = [row(label, index, "gallery" if index < 2 else "query_known")
            for label in ("K1", "K2") for index in range(5)]
    return rows + [row("K3", 0, "gallery"), row("K3", 1, "gallery"), row("K3", 2, "query_known"),
                   row("U", 0, "query_unknown")]


def test_matchers_use_unit_images_and_id_level_top_two():
    vec = np.zeros((7, 128))
    vec[:, :2] = [[1, 0], [0, 9], [-1, 0], [.6, .8], [.6, .8], [.6, .8], [8, 0]]
    panel = {"counts": [3], "gallery_ids": ["A", "B"], "registered": {"A": [0, 1, 2], "B": [3, 4, 5]},
             "query": [6]}
    inputs = study.arrays(study.unit_rows(vec), panel, 3)
    for method, expected in (("mean", [0., .6]), ("max", [1., .6]), ("top2_mean", [.5, .6]),
                             ("mean_max", [.5, .6])):
        np.testing.assert_allclose(study.score(method, *inputs), [expected], atol=1e-14)


def test_exact_ties_use_sorted_id_order():
    ranked = study.ranking_from_scores([[.8, .8], [.2, .2]], ["B", "A"], ["A", "U"], [0, 1], "max")
    assert ranked["top1_ids"] == ["A", "A"]
    assert ranked["top1_accuracy"] == ranked["mAP"] == 1


def test_all_counts_keep_the_same_ids_query_and_nested_photos():
    rows = proxy_rows()
    panels = study.scope_panels({"proxy_rows": rows}, "proxy")
    paired = panels["paired2to4"]
    assert panels["reference2"]["gallery_ids"] == ["K1", "K2", "K3"]
    assert paired["gallery_ids"] == ["K1", "K2"]
    assert paired["query"] == [4, 9, 13]
    assert paired["counts"] == [2, 3, 4]
    assert paired["registered"] == {"K1": [0, 1, 2, 3], "K2": [5, 6, 7, 8]}
    z = np.eye(len(rows), 128)
    assert all(np.array_equal(study.arrays(z, paired, n)[0], z[paired["query"]]) for n in paired["counts"])


@pytest.mark.parametrize("key", study.MEDIA_KEYS)
def test_gallery_query_media_overlap_fails(key):
    rows = proxy_rows()
    rows[4][key] = rows[3][key]
    with pytest.raises(ValueError, match="Duplicate Gallery/Query media or view"):
        study.build_panel(rows, {"K1": [0, 1, 2, 3], "K2": [5, 6, 7, 8]}, [4, 9, 13], [2, 3, 4], "proxy")


def test_partition_and_source_leakage_are_rejected():
    rows = proxy_rows()
    rows[-1]["leakage_group"] = "K1"
    with pytest.raises(ValueError, match="enrolled source group"):
        study.scope_panels({"proxy_rows": rows}, "proxy")
    rows[-1]["partition"] = "test"
    with pytest.raises(ValueError, match="Only the pinned Validation"):
        study.scope_panels({"proxy_rows": rows}, "proxy")


def test_direction_capacity_requires_union_plus_query():
    bounds = study.capacity(proxy_rows())["directional_upper_bounds_before_angle_review"]
    assert bounds["C"] == {"min_distinct_views_with_one_query": 5, "max_eligible_ids": 2}
    assert bounds["D_vs_E"] == {"min_distinct_views_with_one_query": 6, "max_eligible_ids": 0}
    assert bounds["all_A_to_E"] == {"min_distinct_views_with_one_query": 8, "max_eligible_ids": 0}


def test_calibration_respects_actual_unknown_bound_and_is_validation_only():
    scores = np.r_[.9, .8, .79, .85, .81, np.zeros(18)]
    known = np.arange(len(scores)) < 3
    ranking = {"split": "validation", "top1_scores": scores, "is_known": known, "top1_correct": known.copy()}
    threshold = study.fit(ranking, slice(None))
    assert threshold == .9  # Lowering below .81 can accept both Unknowns together.
    ranking["split"] = "proxy"
    with pytest.raises(ValueError, match="Only Validation"):
        study.fit(ranking, slice(None))


def test_error_accounting_distinguishes_rejection_and_wrong_id():
    ranked = study.ranking_from_scores([[.7, .1], [.2, .6], [.8, .3], [.9, .2]],
                                      ["A", "B"], ["A", "A", "B", "U"], [0, 1, 2, 3], "max")
    result = study.metrics(ranked, ranked["top1_scores"] >= .75)
    assert result["known_rank_correct_reject_count"] == 1
    assert result["known_wrong_id_accept_count"] == result["known_wrong_id_reject_count"] == 1
    assert result["fnir"] == 1 and result["fpir"] == 1
