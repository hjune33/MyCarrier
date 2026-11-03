"""Synthetic evaluator/export tests; none are pretrained DINOv2 inference."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from proxy_baseline import (configure_torch_threads, evaluate_validation, parse_args,
                            save_validation_results)


class SyntheticDataset:
    protocol_sha256 = "a" * 64
    hashes = {"training_contract.json": "b" * 64, "train_id_order.json": "c" * 64,
              "train_manifest.csv": "d" * 64, "protocol.json": "a" * 64}

    def __init__(self):
        self.rows = [self.row("train", "train", "train_A", "ta1"),
                     self.row("train", "train", "train_A", "ta2"),
                     self.row("validation", "gallery", "A", "ga"),
                     self.row("validation", "gallery", "B", "gb"),
                     self.row("validation", "query", "A", "qa"),
                     self.row("validation", "query", "B", "qb"),
                     self.row("validation", "unknown_query", "U", "qu"),
                     self.row("test", "query", "TEST", "never_used")]

    @staticmethod
    def row(split, role, target, path):
        return {"relative_path": path, "sha256": "e" * 64, "view_pixel_sha256": "f" * 64,
                "source_label": target, "target_id": "proxy:" + target, "split": split, "role": role}

    def rows_for(self, *splits):
        return [dict(row) for row in self.rows if row["split"] in splits]


@pytest.fixture
def synthetic():
    dataset = SyntheticDataset()
    vectors = np.array([[0, 0, 1], [0, 0, 1], [1, 0, 0], [0, 1, 0],
                        [1, 0, 0], [0, 1, 0], [.8, .6, 0]], dtype=np.float32)
    cache = SimpleNamespace(rows=dataset.rows_for("train", "validation"), normalized=vectors,
                            metadata={"cache_key": "synthetic-fixture-only",
                                      "binding": {"model": {"origin": "synthetic_fixture_no_inference"}}})
    return dataset, cache


def test_validation_uses_only_fixed_gallery_and_queries(synthetic):
    dataset, cache = synthetic
    result = evaluate_validation(dataset, cache)
    assert result["ranking"]["top1_accuracy"] == result["ranking"]["mAP"] == 1
    assert result["selection"]["selected_threshold"] == 1
    assert result["selection"]["selected_metrics"]["f1"] == 1
    assert len(result["rank_rows"]) == 3 and len(result["similarity_rows"]) == 6
    assert all("TEST" not in str(row) for row in result["similarity_rows"])
    assert result["rank_rows"][-1]["average_precision"] is None
    assert result["rank_rows"][-1]["decision"] == "unknown_rejected"


def test_train_vectors_cannot_change_validation_threshold_or_metrics(synthetic):
    dataset, cache = synthetic
    before = evaluate_validation(dataset, cache)
    cache.normalized[:2] = [[-100, 70, 80], [2, 200, -9]]
    after = evaluate_validation(dataset, cache)
    assert before["selection"] == after["selection"]
    assert np.array_equal(before["ranking"]["scores"], after["ranking"]["scores"])


@pytest.mark.parametrize("change", ["order", "sha", "test_row"])
def test_cache_selection_cannot_be_replaced_or_extended_with_test(synthetic, change):
    dataset, cache = synthetic
    if change == "order":
        cache.rows[0], cache.rows[1] = cache.rows[1], cache.rows[0]
    elif change == "sha":
        cache.rows[0]["sha256"] = "0" * 64
    else:
        cache.rows.append(dataset.rows[-1])
    with pytest.raises(ValueError, match="exact approved"):
        evaluate_validation(dataset, cache)


def test_known_unknown_membership_must_match_manifest_role(synthetic):
    dataset, cache = synthetic
    dataset.rows[6]["role"] = "query"
    cache.rows[6]["role"] = "query"
    with pytest.raises(ValueError, match="Known/Unknown"):
        evaluate_validation(dataset, cache)


def test_complete_result_is_strict_json_and_retains_head_indices(synthetic, tmp_path):
    dataset, cache = synthetic
    output = tmp_path / "run"
    metrics = save_validation_results(output, dataset, cache, evaluate_validation(dataset, cache),
                                      {"cache_directory": "/synthetic/fixture"})
    assert metrics["test_evaluated"] is False and metrics["test_embeddings_extracted"] == 0
    assert json.loads((output / "metrics.json").read_text()) == metrics
    threshold = json.loads((output / "threshold.json").read_text())
    assert threshold["split"] == "validation" and threshold["test_used_for_selection"] is False
    prepared = json.loads((output / "head_preparation.json").read_text())
    assert prepared["train_indices"] == [0, 1] and prepared["validation_indices"] == [2, 3, 4, 5, 6]
    assert prepared["loss_gradient_tests_still_required"] and not prepared["head_training_executed"]
    with (output / "retrieval_errors.csv").open(encoding="utf-8-sig") as stream:
        assert list(csv.DictReader(stream)) == []


def test_existing_output_is_preserved(synthetic, tmp_path):
    dataset, cache = synthetic
    output = tmp_path / "run"; output.mkdir(); marker = output / "old.txt"; marker.write_text("keep")
    with pytest.raises(ValueError, match="Output exists"):
        save_validation_results(output, dataset, cache, evaluate_validation(dataset, cache), {})
    assert marker.read_text() == "keep" and list(output.iterdir()) == [marker]


def test_failed_export_does_not_publish_success_directory(synthetic, tmp_path):
    dataset, cache = synthetic
    output = tmp_path / "run"
    with pytest.raises(ValueError):
        save_validation_results(output, dataset, cache, evaluate_validation(dataset, cache),
                                {"cache_directory": "/fixture", "bad": float("nan")})
    assert not output.exists() and list(tmp_path.iterdir()) == []


def test_cli_has_no_test_split_switch():
    with pytest.raises(SystemExit):
        parse_args(["--phase2-dir", "/phase2", "--data-root", "/data", "--cache-dir", "/cache",
                    "--output-dir", "/out", "--split", "test"])


def test_reusing_an_already_configured_torch_pool_does_not_reset_interop(monkeypatch):
    import torch

    calls = []
    monkeypatch.setattr(torch, "set_num_threads", lambda n: calls.append(n))
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    monkeypatch.setattr(torch, "get_num_interop_threads", lambda: 1)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda n: pytest.fail("pool must not be reset"))
    assert configure_torch_threads(4) == {"intra_op": 4, "inter_op": 1}
    assert configure_torch_threads(4) == {"intra_op": 4, "inter_op": 1}
    assert calls == [4, 4]


def test_existing_used_pool_is_preserved_and_recorded(monkeypatch):
    import torch

    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    monkeypatch.setattr(torch, "get_num_interop_threads", lambda: 3)
    def used(n):
        raise RuntimeError("cannot change an already used interop pool")
    monkeypatch.setattr(torch, "set_num_interop_threads", used)
    assert configure_torch_threads(4) == {"intra_op": 4, "inter_op": 3}


@pytest.mark.parametrize("threads", [0, -1, True])
def test_invalid_thread_budget_is_rejected(threads):
    with pytest.raises(ValueError, match="positive integer"):
        configure_torch_threads(threads)
