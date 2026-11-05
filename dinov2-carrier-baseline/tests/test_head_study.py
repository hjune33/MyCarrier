"""Study safety/selection and persisted Head tests; no dataset training here."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from dinov2_features import FeatureCache
from head_training import ProjectionHead
from head_study import (ARCHITECTURES, LOSSES, SEEDS, aggregate_trials, evaluate_head,
                        evaluation_metrics, load_saved_head, project_features,
                        require_actual_training, selection_score, validate_selection,
                        verify_baseline_reproduction)
from proxy_baseline import evaluate_validation


class ToyDataset:
    def __init__(self):
        self.rows = []
        for split, role, target, name in [
            ("train", "train", "T", "t1"), ("train", "train", "T", "t2"),
            ("validation", "gallery", "A", "ga"), ("validation", "gallery", "B", "gb"),
            ("validation", "query", "A", "qa"), ("validation", "query", "B", "qb"),
            ("validation", "unknown_query", "U", "qu")]:
            self.rows.append({"relative_path": name, "target_id": target, "source_label": target,
                "split": split, "role": role, "sha256": hashlib.sha256(name.encode()).hexdigest(),
                "view_pixel_sha256": "a" * 64, "leakage_group_id": "leak:" + target,
                "duplicate_view_group_id": "view:" + name})

    def rows_for(self, *splits):
        return [dict(row) for row in self.rows if row["split"] in splits]


def toy():
    ds = ToyDataset()
    features = np.zeros((7, 768), dtype=np.float32)
    features[:2, 2] = 1
    features[[2, 4], 0] = 1
    features[[3, 5], 1] = 1
    features[6, :2] = [.8, .6]
    cache = FeatureCache(features.copy(), features.copy(), ds.rows_for("train", "validation"),
                         {"cache_key": "synthetic_only"}, True)
    return ds, cache


def test_partition_attestation_blocks_test_and_train_validation_identity_leakage():
    ds, _ = toy()
    assert validate_selection(ds.rows, 2, 5) == ([0, 1], [2, 3, 4, 5, 6])
    ds.rows[-1]["split"] = "test"
    with pytest.raises(ValueError, match="Test"):
        validate_selection(ds.rows, 2, 5)
    ds, _ = toy()
    ds.rows[2]["target_id"] = "T"
    with pytest.raises(ValueError, match="leakage"):
        validate_selection(ds.rows, 2, 5)


@pytest.mark.parametrize("field", ["sha256", "leakage_group_id", "duplicate_view_group_id"])
def test_shared_hash_or_group_never_crosses_fit_and_validation(field):
    ds, _ = toy()
    ds.rows[4][field] = ds.rows[0][field]
    with pytest.raises(ValueError, match="leakage"):
        validate_selection(ds.rows, 2, 5)


def test_original_baseline_metrics_are_reproduced_and_mismatch_stops_training():
    ds, cache = toy()
    evaluation = evaluate_validation(ds, cache)
    metrics = evaluation_metrics(evaluation)
    proof = verify_baseline_reproduction(evaluation, metrics)
    assert proof["status"] == "reproduced" and not proof["test_used"]
    assert all(error == 0 for error in proof["absolute_errors"].values())
    altered = deepcopy(metrics)
    altered["open_set_identification"]["fpir"] += .01
    with pytest.raises(ValueError, match="Baseline could not"):
        verify_baseline_reproduction(evaluation, altered)


def test_projection_evaluation_keeps_source_cls_and_training_mode_unchanged():
    ds, cache = toy()
    before = cache.normalized.copy()
    head = ProjectionHead("mlp")
    head.train()
    evaluation, vectors = evaluate_head(ds, cache, head, "cpu")
    assert head.training and not any(p.grad is not None for p in head.parameters())
    assert vectors.shape == (7, 128) and np.isfinite(vectors).all()
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert np.array_equal(before, cache.normalized)
    assert evaluation["ranking"]["query_count"] == 3


def test_zero_projection_is_not_treated_as_a_valid_ranked_model():
    head = torch.nn.Linear(768, 128, bias=False)
    with torch.no_grad():
        head.weight.zero_()
    with pytest.raises(ValueError, match="invalid/zero"):
        project_features(head, np.ones((2, 768), dtype=np.float32), "cpu")


def metric(value, fpir=.2):
    return {"mAP_known": value, "top1_accuracy_known": value,
        "threshold": .5, "open_set_identification": {
            "f1": value, "precision": value, "recall": value, "fpir": fpir, "fnir": 1 - value}}


def all_trials():
    result = []
    for arch in ARCHITECTURES:
        for loss in LOSSES:
            for seed in SEEDS:
                result.append({"architecture": arch, "loss": loss, "seed": seed,
                    "best_epoch": 5, "metrics": metric(.6), "directory": f"{arch}-{loss}-{seed}"})
    return result


def test_family_choice_uses_seed_mean_not_one_lucky_seed():
    trials = all_trials()
    for trial in trials:
        if (trial["architecture"], trial["loss"]) == ("linear", "supcon"):
            trial["metrics"] = metric(.7)
        elif (trial["architecture"], trial["loss"]) == ("mlp", "triplet"):
            trial["metrics"] = metric(.95 if trial["seed"] == 42 else .5)
    summary = aggregate_trials(trials)
    assert summary["selected_family"]["architecture"] == "linear"
    assert summary["selected_family"]["loss"] == "supcon"
    assert summary["selected_trial"]["seed"] == 42
    assert summary["validation_selection_is_not_independent_test_evidence"] is True


def test_missing_or_duplicate_seed_is_not_a_complete_comparison():
    trials = all_trials()
    with pytest.raises(ValueError, match="exactly"):
        aggregate_trials(trials[:-1])
    trials[-1]["seed"] = 42
    with pytest.raises(ValueError, match="exactly"):
        aggregate_trials(trials)
    with pytest.raises(ValueError, match="both Heads"):
        aggregate_trials([t for t in all_trials() if t["architecture"] == "linear"])


def test_checkpoint_tie_break_is_declared_and_epoch_tie_prefers_earlier():
    current = metric(.7)
    assert selection_score(current, 5) > selection_score(current, 10)
    lower_fpir = metric(.7, fpir=.1)
    assert selection_score(lower_fpir, 20) > selection_score(current, 5)
    better_map = metric(.71, fpir=.9)
    assert selection_score(better_map, 100) > selection_score(lower_fpir, 5)


def training_counters():
    return {"optimizer_updates": 2, "backward_steps": 2, "positive_gradient_steps": 2,
        "backbone_parameter_count_in_optimizer": 0, "train_features_detached": True,
        "split_attestation": "all_train", "input_cls_sha256_before": "x",
        "input_cls_sha256_after": "x", "head_parameters_changed": True,
        "initial_head_state_sha256": "a", "selected_head_state_sha256": "b"}


@pytest.mark.parametrize("field,value", [("optimizer_updates", 0), ("backward_steps", 0),
    ("positive_gradient_steps", 0), ("backbone_parameter_count_in_optimizer", 1),
    ("train_features_detached", False), ("split_attestation", "not_provided"),
    ("input_cls_sha256_after", "changed"), ("head_parameters_changed", False)])
def test_trained_success_requires_real_head_updates_and_integrity(field, value):
    counters = training_counters()
    require_actual_training(counters)
    counters[field] = value
    with pytest.raises(ValueError):
        require_actual_training(counters)


def test_safetensors_checkpoint_roundtrip_reproduces_actual_projection(tmp_path):
    torch.manual_seed(42)
    head = ProjectionHead("mlp")
    path = tmp_path / "head.safetensors"
    save_file(head.state_dict(), str(path))
    (tmp_path / "config.json").write_text(json.dumps({"architecture": "mlp",
        "training": {"output_dim": 128, "hidden_dim": 256},
        "head_weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
    restored = load_saved_head(tmp_path)
    inputs = np.random.default_rng(3).normal(size=(7, 768)).astype(np.float32)
    assert np.array_equal(project_features(head, inputs, "cpu"),
                          project_features(restored, inputs, "cpu"))
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="digest"):
        load_saved_head(tmp_path)
