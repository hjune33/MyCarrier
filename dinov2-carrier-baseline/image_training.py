"""Image-graph DINOv2 adaptation, separate from historical CLS-only training.

This module accepts tensors, never searches for media or selects data partitions.
Callers must use the pinned v2 loader and Train-only relationship contract.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from head_training import ProjectionHead


class LoRALinear(nn.Module):
    """Frozen linear map plus alpha/r * B(A(x)); no dropout or merged weights."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 4.0):
        super().__init__()
        if (isinstance(rank, bool) or not isinstance(rank, int) or rank < 1
                or not math.isfinite(alpha) or alpha <= 0):
            raise ValueError("LoRA requires positive integer rank and finite positive alpha")
        self.base = base.requires_grad_(False)
        self.rank, self.alpha = rank, float(alpha)
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.base(inputs) + F.linear(F.linear(inputs, self.lora_A), self.lora_B) * (self.alpha / self.rank)


def _layer_output(layer, hidden):
    # Transformers' older DINOv2 versions returned a tuple; current versions
    # return the tensor itself. No hidden-state cache is detached here.
    result = layer(hidden)
    return result[0] if isinstance(result, tuple) else result


class ImageTrainingModel(nn.Module):
    """Linear Head with frozen, Q/K/V LoRA, or final-two-block DINOv2.

    The Head receives normalized raw CLS, matching the historical Phase 4 input.
    Last-two-block adaptation computes the frozen prefix under no_grad rather
    than caching final CLS vectors or retaining an unnecessary prefix graph.
    """

    def __init__(self, backbone: nn.Module, mode: str = "head_only", *, rank: int = 4,
                 alpha: float = 4.0, output_dim: int = 128):
        super().__init__()
        if mode not in {"head_only", "lora", "last2"}:
            raise ValueError("Mode must be head_only, lora, or last2")
        if len(backbone.encoder.layer) < 2:
            raise ValueError("DINOv2 must contain at least two encoder blocks")
        self.backbone = backbone.requires_grad_(False)
        self.mode, self.rank, self.alpha = mode, rank, float(alpha)
        self.head = ProjectionHead("linear", input_dim=backbone.config.hidden_size, output_dim=output_dim)
        if mode == "lora":
            for block in self.backbone.encoder.layer:
                attention = block.attention.attention
                for name in ("query", "key", "value"):
                    layer = getattr(attention, name)
                    if not isinstance(layer, nn.Linear):
                        raise ValueError("Expected separate, unmodified Q/K/V linear layers")
                    setattr(attention, name, LoRALinear(layer, rank=rank, alpha=alpha))
        elif mode == "last2":
            for block in self.backbone.encoder.layer[-2:]:
                block.requires_grad_(True)
            self.backbone.layernorm.requires_grad_(True)
        self.train(False)

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen dropout/drop-path behavior must not change with Head training.
        self.backbone.eval()
        if self.mode == "last2":
            for block in self.backbone.encoder.layer[-2:]:
                block.train(mode)
            self.backbone.layernorm.train(mode)
        self.head.train(mode)
        return self

    def cls_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if (pixel_values.ndim != 4 or pixel_values.shape[1] != 3
                or not pixel_values.is_floating_point()):
            raise ValueError("Image training requires floating [batch, 3, height, width] pixels")
        if self.mode == "head_only":
            with torch.no_grad():
                return self.backbone(pixel_values=pixel_values).last_hidden_state[:, 0]
        if self.mode == "lora":
            return self.backbone(pixel_values=pixel_values).last_hidden_state[:, 0]
        with torch.no_grad():
            hidden = self.backbone.embeddings(pixel_values)
            for block in self.backbone.encoder.layer[:-2]:
                hidden = _layer_output(block, hidden)
        for block in self.backbone.encoder.layer[-2:]:
            hidden = _layer_output(block, hidden)
        return self.backbone.layernorm(hidden)[:, 0]

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.head(F.normalize(self.cls_features(pixel_values), p=2, dim=1))

    def trainable_inventory(self) -> dict:
        names = {name: parameter.numel() for name, parameter in self.named_parameters() if parameter.requires_grad}
        return {"names": names, "total": sum(names.values()),
                "backbone": sum(n for name, n in names.items() if name.startswith("backbone.")),
                "head": sum(n for name, n in names.items() if name.startswith("head."))}

    def training_configuration(self) -> dict:
        return {"mode": self.mode, "rank": self.rank if self.mode == "lora" else None,
                "alpha": self.alpha if self.mode == "lora" else None,
                "output_dim": self.head.output_dim,
                "head_input": "normalized_cls", "backbone": self.backbone.config.to_dict()}


def frozen_digest(model: nn.Module) -> str:
    """Byte fingerprint of all frozen parameters and buffers, including names."""
    frozen = {name: p for name, p in model.named_parameters() if not p.requires_grad}
    frozen.update(dict(model.named_buffers()))
    digest = hashlib.sha256()
    for name, value in sorted(frozen.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def assert_frozen_unchanged(model: nn.Module, expected_digest: str) -> None:
    if frozen_digest(model) != expected_digest:
        raise ValueError("Frozen model parameters or buffers changed")


def assert_gradients(model: nn.Module, *, require_nonzero: bool = True) -> dict:
    """Reject frozen gradients, missing trainable gradients and non-finite grads.

    A zero A gradient at LoRA initialization is valid because B starts at zero.
    Nonzero gradient is required for the trainable group overall, not every leaf.
    """
    nonzero, count, squared_norm = [], 0, 0.0
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        if not parameter.requires_grad:
            if grad is not None:
                raise ValueError(f"Frozen parameter received gradient: {name}")
            continue
        if grad is None:
            raise ValueError(f"Trainable parameter has no gradient: {name}")
        if not torch.isfinite(grad).all():
            raise ValueError(f"Non-finite gradient: {name}")
        count += 1
        squared_norm += float(grad.detach().float().square().sum().item())
        if bool(torch.count_nonzero(grad).item()):
            nonzero.append(name)
    if require_nonzero and not nonzero:
        raise ValueError("No trainable parameter received a nonzero gradient")
    return {"gradient_parameters": count, "nonzero_gradient_names": nonzero,
            "gradient_l2": math.sqrt(squared_norm), "frozen_gradient_parameters": 0}


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return copy.deepcopy(value)


def _optimizer_names(model: nn.Module, optimizer: torch.optim.Optimizer) -> list[list[str]]:
    names = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
    grouped, seen = [], []
    for group in optimizer.param_groups:
        identifiers = [id(p) for p in group["params"]]
        if any(identifier not in names for identifier in identifiers):
            raise ValueError("Optimizer contains a frozen or foreign parameter")
        seen.extend(identifiers)
        grouped.append([names[identifier] for identifier in identifiers])
    if len(seen) != len(set(seen)) or set(seen) != set(names):
        raise ValueError("Optimizer must contain every trainable parameter exactly once")
    return grouped


def _rng_state(*, include_mps: bool = False) -> dict:
    numpy_state = np.random.get_state()
    result = {"torch": torch.get_rng_state(), "python": random.getstate(),
              "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:])}
    if include_mps:
        result["mps"] = torch.mps.get_rng_state().cpu()
    return result


def _restore_rng(state: Mapping) -> None:
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    if "mps" in state:
        if not torch.backends.mps.is_available():
            raise ValueError("Exact RNG resume requires the original MPS device")
        torch.mps.set_rng_state(state["mps"])


def _configuration(model: nn.Module) -> dict:
    if isinstance(model, ImageTrainingModel):
        return model.training_configuration()
    if isinstance(model, ProjectionHead):
        return {"mode": "cached_head_only", "architecture": model.architecture,
                "input_dim": model.input_dim, "output_dim": model.output_dim,
                "hidden_dim": model.hidden_dim, "head_input": "normalized_cls"}
    raise ValueError("Unsupported checkpoint model type")


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer,
                    epoch: int, pins: Mapping, extra: Mapping | None = None) -> None:
    """Save trainable leaves and optimizer, never duplicate frozen base weights.

    A checkpoint cannot replace an existing file. Pins identify the separately
    SHA-verified base, dataset lock, preprocessing and runner configuration.
    """
    if not isinstance(pins, Mapping) or not pins:
        raise ValueError("Checkpoint requires independent input pins")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("Checkpoint epoch must be a nonnegative integer")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "mycarrier-image-training-v1", "epoch": epoch,
               "pins": dict(pins), "configuration": _configuration(model),
               "frozen_sha256": frozen_digest(model),
               "trainable": {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad},
               "optimizer_parameter_names": _optimizer_names(model, optimizer),
               "optimizer": _cpu_tree(optimizer.state_dict()),
               "rng": _rng_state(include_mps=any(p.device.type == "mps" for p in model.parameters())),
               "extra": dict(extra or {})}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Exclusive publication; never overwrite a run.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer | None = None,
                    *, expected_pins: Mapping, restore_rng: bool = False) -> dict:
    """Restore only into the exact verified frozen base/configuration and pins."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("schema") != "mycarrier-image-training-v1":
        raise ValueError("Unsupported image checkpoint schema")
    if payload.get("pins") != dict(expected_pins):
        raise ValueError("Checkpoint input pins differ")
    # JSON makes tuple/list and config dtype serialization comparisons stable.
    if json.dumps(payload.get("configuration"), sort_keys=True) != json.dumps(_configuration(model), sort_keys=True):
        raise ValueError("Checkpoint model configuration differs")
    assert_frozen_unchanged(model, payload["frozen_sha256"])
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(parameters) != set(payload["trainable"]):
        raise ValueError("Checkpoint trainable parameter set differs")
    if optimizer is not None and _optimizer_names(model, optimizer) != payload["optimizer_parameter_names"]:
        raise ValueError("Checkpoint optimizer parameter order differs")
    for name, value in payload["trainable"].items():
        if value.shape != parameters[name].shape or value.dtype != parameters[name].dtype or not torch.isfinite(value).all():
            raise ValueError(f"Invalid checkpoint tensor: {name}")
    with torch.no_grad():
        for name, value in payload["trainable"].items():
            parameters[name].copy_(value)
    if optimizer is not None:
        # Optimizer.load_state_dict casts moments to the destination parameter's
        # device. Keep scalar step on CPU as required by non-capturable AdamW.
        optimizer.load_state_dict(payload["optimizer"])
    if restore_rng:
        _restore_rng(payload["rng"])
    return payload
