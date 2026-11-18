"""CPU image/autograd tests with tiny random DINOv2, never research media."""
import copy
import random

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch
from transformers import Dinov2Config, Dinov2Model

from head_training import supervised_contrastive_loss
from image_training import (ImageTrainingModel, LoRALinear, assert_frozen_unchanged,
                            assert_gradients, frozen_digest, load_checkpoint, save_checkpoint)


def backbone():
    torch.manual_seed(19)
    config = Dinov2Config(hidden_size=24, num_hidden_layers=4, num_attention_heads=3,
                          mlp_ratio=2, image_size=28, patch_size=14,
                          hidden_dropout_prob=0, attention_probs_dropout_prob=0,
                          drop_path_rate=0)
    return Dinov2Model(config)


def model(mode="lora"):
    torch.manual_seed(42)
    return ImageTrainingModel(backbone(), mode=mode, rank=2, alpha=2, output_dim=8)


def pixels():
    generator = torch.Generator().manual_seed(76)
    return torch.randn(4, 3, 28, 28, generator=generator)


def relations():
    same = torch.eye(2, dtype=torch.bool)
    empty = torch.zeros_like(same)
    return {"same_target": same, "positive_candidate": same.clone(),
            "negative_allowed": ~same, "uncertain": empty, "hard_negative": empty.clone()}


def update(net, optimizer, inputs=None):
    net.train()
    optimizer.zero_grad(set_to_none=True)
    embeddings = net(pixels() if inputs is None else inputs)
    loss, counts = supervised_contrastive_loss(embeddings, [0, 0, 1, 1], relations(),
                                              sample_ids=["a", "b", "c", "d"])
    assert counts["valid_anchors"] == 4
    loss.backward()
    stats = assert_gradients(net)
    optimizer.step()
    return float(loss.detach()), stats


@pytest.mark.parametrize("mode", ["head_only", "lora", "last2"])
def test_real_image_graph_gradient_and_frozen_invariants(mode):
    net = model(mode)
    digest = frozen_digest(net)
    before = {name: p.detach().clone() for name, p in net.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=.01)
    loss, stats = update(net, optimizer)
    assert np.isfinite(loss)
    assert stats["frozen_gradient_parameters"] == 0
    assert stats["gradient_l2"] > 0
    assert_frozen_unchanged(net, digest)
    assert any(not torch.equal(before[name], p) for name, p in net.named_parameters() if p.requires_grad)
    inventory = net.trainable_inventory()
    assert inventory["total"] == inventory["backbone"] + inventory["head"]
    assert inventory["head"] == 24 * 8 + 8
    if mode == "head_only":
        assert inventory["backbone"] == 0
    elif mode == "lora":
        assert inventory["backbone"] == 4 * 3 * 2 * (24 + 24)
        assert all(".lora_" in n for n in inventory["names"] if n.startswith("backbone."))
        assert any("lora_B" in n for n in stats["nonzero_gradient_names"])
        # Zero B initialization initially shields A; on the second image step A
        # must receive actual gradients through the complete image backbone.
        _, second = update(net, optimizer)
        assert any("lora_A" in n for n in second["nonzero_gradient_names"])
    else:
        assert all(n.startswith(("backbone.encoder.layer.2.", "backbone.encoder.layer.3.",
                                 "backbone.layernorm.", "head.")) for n in inventory["names"])


@pytest.mark.parametrize("mode", ["head_only", "lora", "last2"])
def test_initial_raw_cls_matches_unmodified_backbone_and_projection_input(mode):
    original = backbone().eval()
    net = ImageTrainingModel(copy.deepcopy(original), mode=mode, rank=2, alpha=2, output_dim=8)
    x = pixels()
    with torch.no_grad():
        expected = original(pixel_values=x).last_hidden_state[:, 0]
        torch.testing.assert_close(net.cls_features(x), expected, rtol=0, atol=0)
        torch.testing.assert_close(net(x), net.head(torch.nn.functional.normalize(expected, dim=1)))
        torch.testing.assert_close(net(x).norm(dim=1), torch.ones(4))


@pytest.mark.parametrize("mode,has_input_gradient", [("head_only", False), ("lora", True), ("last2", False)])
def test_frozen_prefix_has_no_input_graph_but_lora_does(mode, has_input_gradient):
    net = model(mode).train()
    x = pixels().requires_grad_()
    net(x)[:, 0].sum().backward()
    assert (x.grad is not None) == has_input_gradient
    if x.grad is not None:
        assert torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad) > 0


@pytest.mark.parametrize("mode", ["head_only", "lora", "last2"])
def test_checkpoint_prediction_and_exact_optimizer_rng_resume(tmp_path, mode):
    net = model(mode)
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=.01)
    update(net, optimizer)
    path = tmp_path / "resume.pt"
    pins = {"dataset_lock_sha256": "a" * 64, "base_weight_sha256": "b" * 64,
            "preprocessing": "short256-center224"}
    random.seed(3)
    np.random.seed(4)
    torch.manual_seed(5)
    save_checkpoint(path, net, optimizer, epoch=1, pins=pins, extra={"optimizer_updates": 1})
    net.eval()
    with torch.no_grad():
        predicted = net(pixels())
    draws = random.random(), np.random.random(), torch.rand(2)
    update(net, optimizer)
    expected = copy.deepcopy(net.state_dict())
    restored = model(mode)
    opt2 = torch.optim.AdamW([p for p in restored.parameters() if p.requires_grad], lr=.9)
    payload = load_checkpoint(path, restored, opt2, expected_pins=pins, restore_rng=True)
    assert payload["epoch"] == 1 and payload["extra"]["optimizer_updates"] == 1
    assert set(payload["trainable"]) == set(restored.trainable_inventory()["names"])
    assert all(value.device.type == "cpu" for value in payload["trainable"].values())
    assert random.random() == draws[0] and np.random.random() == draws[1]
    torch.testing.assert_close(torch.rand(2), draws[2], rtol=0, atol=0)
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(pixels()), predicted, rtol=0, atol=0)
    update(restored, opt2)
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)


def test_checkpoint_rejects_other_base_configuration_pins_and_overwrite(tmp_path):
    net = model()
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad])
    path = tmp_path / "state.pt"
    pins = {"base": "a" * 64, "dataset": "b" * 64}
    save_checkpoint(path, net, optimizer, 0, pins)
    with pytest.raises(FileExistsError):
        save_checkpoint(path, net, optimizer, 0, pins)
    with pytest.raises(ValueError, match="pins differ"):
        load_checkpoint(path, model(), expected_pins={**pins, "dataset": "c" * 64})
    modified = model()
    with torch.no_grad():
        next(p for p in modified.parameters() if not p.requires_grad).add_(1)
    with pytest.raises(ValueError, match="Frozen"):
        load_checkpoint(path, modified, expected_pins=pins)
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(path, model("last2"), expected_pins=pins)


def test_checkpoint_rejects_missing_and_nonfinite_trainable_tensor(tmp_path):
    net = model()
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad])
    path = tmp_path / "state.pt"
    save_checkpoint(path, net, optimizer, 0, {"base": "a" * 64})
    payload = torch.load(path, weights_only=True)
    name = next(iter(payload["trainable"]))
    payload["trainable"][name].fill_(float("nan"))
    bad = tmp_path / "nonfinite.pt"
    torch.save(payload, bad)
    with pytest.raises(ValueError, match="Invalid checkpoint tensor"):
        load_checkpoint(bad, model(), expected_pins={"base": "a" * 64})
    del payload["trainable"][name]
    bad2 = tmp_path / "missing.pt"
    torch.save(payload, bad2)
    with pytest.raises(ValueError, match="parameter set"):
        load_checkpoint(bad2, model(), expected_pins={"base": "a" * 64})


def test_checkpoint_rejects_frozen_optimizer_and_reordered_resume(tmp_path):
    net = model("head_only")
    path = tmp_path / "state.pt"
    with pytest.raises(ValueError, match="frozen or foreign"):
        save_checkpoint(path, net, torch.optim.AdamW(net.parameters()), 0, {"base": "a" * 64})
    parameters = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters)
    save_checkpoint(path, net, optimizer, 0, {"base": "a" * 64})
    reversed_optimizer = torch.optim.AdamW(list(reversed(parameters)))
    with pytest.raises(ValueError, match="parameter order"):
        load_checkpoint(path, net, reversed_optimizer, expected_pins={"base": "a" * 64})


def test_gradient_guard_rejects_frozen_missing_zero_and_nonfinite():
    net = model("head_only")
    with pytest.raises(ValueError, match="no gradient"):
        assert_gradients(net)
    for p in net.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
    with pytest.raises(ValueError, match="nonzero"):
        assert_gradients(net)
    first = next(p for p in net.parameters() if p.requires_grad)
    first.grad.fill_(float("nan"))
    with pytest.raises(ValueError, match="Non-finite"):
        assert_gradients(net)
    frozen = next(p for p in net.parameters() if not p.requires_grad)
    frozen.grad = torch.zeros_like(frozen)
    with pytest.raises(ValueError, match="Frozen parameter received"):
        assert_gradients(net)


@pytest.mark.parametrize("rank,alpha", [(0, 1), (True, 1), (2, 0), (2, float("nan"))])
def test_lora_rejects_invalid_configuration(rank, alpha):
    with pytest.raises(ValueError, match="LoRA requires"):
        LoRALinear(torch.nn.Linear(3, 3), rank=rank, alpha=alpha)


def test_model_rejects_cached_cls_and_invalid_mode():
    with pytest.raises(ValueError, match="Mode must"):
        ImageTrainingModel(backbone(), "full")
    with pytest.raises(ValueError, match="pixels"):
        model()(torch.randn(4, 24))
