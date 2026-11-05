"""Real autograd tests for projection-head losses, masks and data boundaries."""
import copy

import numpy as np
import pytest
import torch

from head_training import (HeadTrainingConfig, PKBatchSampler, ProjectionHead,
                           batch_hard_triplet_loss, sample_masks,
                           supervised_contrastive_loss, train_head, validate_relations)


def relations(n=3, uncertain=(), hard=()):
    same = torch.eye(n, dtype=torch.bool)
    unsure = torch.zeros((n, n), dtype=torch.bool)
    hardness = torch.zeros_like(unsure)
    for a, b in uncertain:
        unsure[a, b] = unsure[b, a] = True
    for a, b in hard:
        hardness[a, b] = hardness[b, a] = True
    return {"same_target": same, "positive_candidate": same.clone(),
            "negative_allowed": ~(same | unsure), "uncertain": unsure, "hard_negative": hardness}


@pytest.mark.parametrize("architecture", ["linear", "mlp"])
def test_projection_is_normalized_and_trainable(architecture):
    torch.manual_seed(1)
    head = ProjectionHead(architecture, input_dim=6, output_dim=3, hidden_dim=8)
    features = torch.randn(4, 6)
    output = head(features)
    assert output.shape == (4, 3)
    torch.testing.assert_close(output.norm(dim=1), torch.ones(4))
    output[:, 0].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())


@pytest.mark.parametrize("loss_fn", [supervised_contrastive_loss, batch_hard_triplet_loss])
def test_uncertain_identity_has_no_denominator_mining_or_gradient_effect(loss_fn):
    torch.manual_seed(7)
    embeddings = torch.randn(6, 5, requires_grad=True)
    labels = [0, 0, 1, 1, 2, 2]
    masks = relations(3, uncertain=[(0, 2), (1, 2)])
    loss, counts = loss_fn(embeddings, labels, masks)
    reference, _ = loss_fn(embeddings[:4], labels[:4], masks)
    torch.testing.assert_close(loss, reference)
    assert counts["valid_anchors"] == 4
    assert counts["without_negative"] == 2
    loss.backward()
    assert torch.equal(embeddings.grad[4:], torch.zeros_like(embeddings.grad[4:]))
    assert embeddings.grad[:4].abs().sum() > 0


def test_supcon_matches_manual_valid_anchor_average():
    embeddings = torch.tensor([[1., 0.], [.8, .2], [0., 1.]], requires_grad=True)
    masks = relations(2)
    loss, counts = supervised_contrastive_loss(embeddings, [0, 0, 1], masks, temperature=.5)
    z = torch.nn.functional.normalize(embeddings, dim=1)
    scores = z @ z.T / .5
    expected = torch.stack([-scores[0, 1] + torch.logsumexp(scores[0, [1, 2]], dim=0),
                            -scores[1, 0] + torch.logsumexp(scores[1, [0, 2]], dim=0)]).mean()
    torch.testing.assert_close(loss, expected)
    assert counts["valid_anchors"] == 2 and counts["invalid_anchors"] == 1
    assert counts["without_positive"] == 1 and counts["without_both"] == 0


def test_confirmed_distinct_hard_negative_remains_in_loss_gradient():
    embeddings = torch.tensor([[1., 0.], [.8, .2], [.99, .01], [.98, .02]], requires_grad=True)
    masks = validate_relations(relations(2, hard=[(0, 1)]))
    positive, negative, denominator = sample_masks([0, 0, 1, 1], masks)
    assert negative[0, 2] and denominator[0, 2] and not positive[0, 2]
    loss, counts = batch_hard_triplet_loss(embeddings, [0, 0, 1, 1], masks, margin=.2)
    assert loss > 0 and counts["active_triplet_anchors"] == 4
    loss.backward()
    assert embeddings.grad[2:].abs().sum() > 0


@pytest.mark.parametrize("loss_fn", [supervised_contrastive_loss, batch_hard_triplet_loss])
def test_same_source_view_is_not_a_positive_even_with_duplicate_rows(loss_fn):
    z = torch.randn(4, 4, requires_grad=True)
    loss, counts = loss_fn(z, [0, 0, 1, 1], relations(2), sample_ids=["a", "a", "b", "b"])
    assert loss is None and counts["valid_anchors"] == 0
    assert counts["without_positive"] == 4


@pytest.mark.parametrize("loss_fn", [supervised_contrastive_loss, batch_hard_triplet_loss])
def test_all_uncertain_batch_returns_no_graph_or_optimizer_signal(loss_fn):
    loss, counts = loss_fn(torch.randn(4, 4, requires_grad=True), [0, 0, 1, 1], relations(2, uncertain=[(0, 1)]))
    assert loss is None and counts["skipped_batch"]
    assert counts["without_negative"] == 4


def test_relation_contract_rejects_silent_casts_and_uncertain_negatives():
    masks = relations(2, uncertain=[(0, 1)])
    masks["negative_allowed"] = ~torch.eye(2, dtype=torch.bool)
    with pytest.raises(ValueError, match="Negative masks"):
        validate_relations(masks)
    masks = relations(2)
    masks["same_target"] = masks["same_target"].float()
    with pytest.raises(ValueError, match="boolean"):
        validate_relations(masks)


def test_pk_sampler_has_distinct_views_targets_and_local_seed():
    labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    sampler = PKBatchSampler(labels, p=2, k=2, steps_per_epoch=8, seed=42)
    first = sampler.batches(1)
    np.random.seed(999)
    torch.manual_seed(999)
    assert sampler.batches(1) == first
    assert sampler.batches(2) != first
    for batch in first:
        assert len(batch) == len(set(batch)) == 4
        counts = np.unique([labels[i] for i in batch], return_counts=True)[1]
        assert counts.tolist() == [2, 2]


def test_pk_sampler_rejects_single_view_duplicates_and_conflicting_source_labels():
    with pytest.raises(ValueError, match="distinct original views"):
        PKBatchSampler([0, 0, 1, 1], p=2, k=2, sample_ids=["a", "a", "b", "c"])
    with pytest.raises(ValueError, match="conflicting"):
        PKBatchSampler([0, 0, 1, 1], p=2, k=2, sample_ids=["a", "b", "a", "c"])


def training_fixture():
    torch.manual_seed(88)
    features = torch.randn(9, 6, requires_grad=True)
    labels = [0] * 3 + [1] * 3 + [2] * 3
    config = HeadTrainingConfig(epochs=3, p=2, k=2, steps_per_epoch=2, evaluation_interval=1,
                                output_dim=3, hidden_dim=8)
    return features, labels, config


@pytest.mark.parametrize("loss_name", ["supcon", "triplet"])
def test_actual_training_detaches_features_and_restores_validation_selected_checkpoint(loss_name):
    features, labels, config = training_fixture()
    before = features.detach().clone()
    checkpoints = {}

    def callback(model, epoch):
        assert not model.training and not torch.is_grad_enabled()
        checkpoints[epoch] = copy.deepcopy(model.state_dict())
        return {"selection_score": (-epoch,), "dummy_validation_metric": epoch}

    result = train_head(features, labels, relations(3), "mlp", loss_name, 42, config, callback,
                        sample_ids=[f"row-{i}" for i in range(9)], sample_splits=["train"] * 9)
    assert result.best_epoch == 1  # Epoch zero is a control, not a learned candidate.
    assert result.counters["optimizer_updates"] == 6
    assert result.counters["backward_steps"] == 6
    assert result.counters["positive_gradient_steps"] > 0
    assert result.counters["backbone_parameter_count_in_optimizer"] == 0
    assert result.counters["head_parameters_changed"]
    assert result.counters["initial_head_state_sha256"] != result.counters["selected_head_state_sha256"]
    assert result.counters["train_features_detached"]
    assert result.counters["split_attestation"] == "all_train"
    assert result.counters["input_cls_sha256_before"] == result.counters["input_cls_sha256_after"]
    assert features.grad is None
    torch.testing.assert_close(features.detach(), before, rtol=0, atol=0)
    for name, value in result.model.state_dict().items():
        torch.testing.assert_close(value, checkpoints[1][name], rtol=0, atol=0)
    assert any(not torch.equal(checkpoints[0][key], checkpoints[1][key]) for key in checkpoints[0])


def test_invalid_batches_skip_backward_optimizer_and_weight_decay_without_stale_gradients():
    features = torch.randn(4, 4)
    states = {}

    def callback(model, epoch):
        states[epoch] = copy.deepcopy(model.state_dict())
        assert all(p.grad is None for p in model.parameters())
        return {"selection_score": (float(epoch),)}

    result = train_head(features, [0, 0, 1, 1], relations(2, uncertain=[(0, 1)]), "linear", "supcon", 12,
                        HeadTrainingConfig(epochs=3, p=2, k=2, steps_per_epoch=2, evaluation_interval=1,
                                           weight_decay=1., output_dim=3), callback,
                        sample_splits=["train"] * 4)
    assert result.counters["skipped_batches"] == 6
    assert result.counters["optimizer_updates"] == result.counters["backward_steps"] == 0
    assert result.counters["scheduler_steps"] == 0
    assert result.counters["max_head_gradient_norm"] is None
    assert not result.counters["head_parameters_changed"]
    assert result.counters["initial_head_state_sha256"] == result.counters["selected_head_state_sha256"] == result.counters["final_head_state_sha256"]
    for epoch in states:
        for name in states[0]:
            torch.testing.assert_close(states[epoch][name], states[0][name], rtol=0, atol=0)


@pytest.mark.parametrize("loss_name", ["supcon", "triplet"])
def test_invalid_batch_after_valid_batch_does_not_reuse_gradients_or_apply_decay(monkeypatch, loss_name):
    features = torch.tensor([[1., 0., .1], [.8, .2, 0.], [.99, .01, 0.], [.9, 0., .1]])

    def batches(sampler, epoch):
        return [[0, 1, 2, 3]] + ([[0, 1]] if sampler.steps_per_epoch == 2 else [])

    monkeypatch.setattr(PKBatchSampler, "batches", batches)
    callback = lambda model, epoch: {"selection_score": float(epoch)}
    runs = []
    for steps in (1, 2):
        runs.append(train_head(features, [0, 0, 1, 1], relations(2), "linear", loss_name, 99,
                               HeadTrainingConfig(epochs=1, p=2, k=2, steps_per_epoch=steps,
                                                  weight_decay=.8, output_dim=2), callback,
                               sample_splits=["train"] * 4))
    assert runs[1].counters["skipped_batches"] == 1
    assert runs[0].counters["optimizer_updates"] == runs[1].counters["optimizer_updates"] == 1
    for name in runs[0].best_state:
        torch.testing.assert_close(runs[0].best_state[name], runs[1].best_state[name], rtol=0, atol=0)


@pytest.mark.parametrize("bad_split", ["validation", "test"])
def test_validation_and_test_rows_are_rejected_before_head_optimization(bad_split):
    features, labels, config = training_fixture()
    splits = ["train"] * 8 + [bad_split]
    with pytest.raises(ValueError, match="Only Train"):
        train_head(features, labels, relations(3), "linear", "supcon", 42, config,
                   lambda model, epoch: {"selection_score": 1.}, sample_splits=splits)


def test_train_is_reproducible_by_seed_and_validation_callbacks_cannot_change_rng_sampling():
    features, labels, config = training_fixture()

    def callback(model, epoch):
        return {"selection_score": (float(epoch),)}

    first = train_head(features, labels, relations(3), "linear", "supcon", 42, config, callback,
                       sample_splits=["train"] * 9)
    second = train_head(features, labels, relations(3), "linear", "supcon", 42, config, callback,
                        sample_splits=["train"] * 9)
    assert first.history == second.history
    for name in first.best_state:
        torch.testing.assert_close(first.best_state[name], second.best_state[name], rtol=0, atol=0)


def test_invalid_feature_or_id_inputs_fail_before_any_callback():
    features, labels, config = training_fixture()
    calls = []
    callback = lambda model, epoch: calls.append(epoch)
    with pytest.raises(ValueError, match="integer vector"):
        train_head(features, torch.tensor(labels).float(), relations(3), "linear", "supcon", 1, config, callback)
    with pytest.raises(ValueError, match="finite"):
        broken = features.detach().clone()
        broken[0, 0] = float("nan")
        train_head(broken, labels, relations(3), "linear", "supcon", 1, config, callback)
    assert calls == []
