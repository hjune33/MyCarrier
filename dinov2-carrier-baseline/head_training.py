"""Projection-head training on detached CLS vectors under the Phase 2 masks.

No image loader or Backbone is accepted here. Validation enters only through an
evaluation callback; its tensors never enter either loss or the optimizer.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import random
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


RELATION_NAMES = {"same_target", "positive_candidate", "negative_allowed", "uncertain", "hard_negative"}


@dataclass(frozen=True)
class HeadTrainingConfig:
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    p: int = 16
    k: int = 2
    steps_per_epoch: int | None = 12
    temperature: float = 0.07
    margin: float = 0.2
    evaluation_interval: int = 5
    device: str = "cpu"
    output_dim: int = 128
    hidden_dim: int = 256


class ProjectionHead(nn.Module):
    """A linear or two-layer MLP projection followed by exact L2 normalization."""

    def __init__(self, architecture: str = "linear", input_dim: int = 768,
                 output_dim: int = 128, hidden_dim: int = 256):
        super().__init__()
        if architecture not in {"linear", "mlp"}:
            raise ValueError("Architecture must be linear or mlp")
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 1
               for x in (input_dim, output_dim, hidden_dim)):
            raise ValueError("Projection dimensions must be positive integers")
        self.architecture = architecture
        self.input_dim, self.output_dim, self.hidden_dim = input_dim, output_dim, hidden_dim
        self.layers = (nn.Linear(input_dim, output_dim) if architecture == "linear" else
                       nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, output_dim)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError("CLS feature dimension does not match projection head")
        return F.normalize(self.layers(features), p=2, dim=1)


def _indices(values, description: str) -> torch.Tensor:
    tensor = torch.as_tensor(values)
    if tensor.ndim != 1 or tensor.dtype not in {
        torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
    }:
        raise ValueError(description + " must be an integer vector")
    return tensor.detach().to(device="cpu", dtype=torch.long).clone()


def validate_relations(relations: Mapping, num_targets: int | None = None) -> dict[str, torch.Tensor]:
    """Validate static masks again before actual differentiable losses use them."""
    if set(relations) != RELATION_NAMES:
        raise ValueError("Unexpected or missing relation arrays")
    copied = {}
    for name in sorted(RELATION_NAMES):
        array = torch.as_tensor(relations[name])
        if array.dtype != torch.bool or array.ndim != 2 or array.shape[0] != array.shape[1]:
            raise ValueError("Relation arrays must be square boolean matrices")
        if num_targets is None:
            num_targets = array.shape[0]
        if num_targets < 2 or tuple(array.shape) != (num_targets, num_targets):
            raise ValueError("Relation matrix shape differs from canonical ID order")
        array = array.detach().to(device="cpu").clone()
        if not torch.equal(array, array.T):
            raise ValueError("Relation matrices must be symmetric")
        copied[name] = array
    eye = torch.eye(num_targets, dtype=torch.bool)
    if not torch.equal(copied["same_target"], eye) or not torch.equal(copied["positive_candidate"], eye):
        raise ValueError("Canonical target and positive-candidate semantics differ from contract")
    if copied["uncertain"].diagonal().any():
        raise ValueError("An identity cannot be uncertain with itself")
    if not torch.equal(copied["negative_allowed"], ~(eye | copied["uncertain"])):
        raise ValueError("Negative masks must exclude same-target and uncertain relations")
    if (copied["hard_negative"] & ~copied["negative_allowed"]).any():
        raise ValueError("Hard Negatives must remain valid negatives")
    return copied


def sample_masks(target_indices, relations: Mapping, sample_ids: Sequence | None = None,
                 *, device=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand ID masks to distinct source views, excluding self and uncertainty."""
    indices = _indices(target_indices, "Sample target indices")
    if len(indices) < 1:
        raise ValueError("A loss batch must be nonempty")
    n_targets = torch.as_tensor(relations["same_target"]).shape[0]
    if indices.min() < 0 or indices.max() >= n_targets:
        raise ValueError("Batch target index is outside the canonical ID order")
    if sample_ids is None:
        distinct_view = ~torch.eye(len(indices), dtype=torch.bool)
    else:
        if len(sample_ids) != len(indices):
            raise ValueError("Sample identifiers differ from batch size")
        distinct_view = torch.tensor([[a != b for b in sample_ids] for a in sample_ids], dtype=torch.bool)
    expanded = {name: torch.as_tensor(relations[name], device="cpu")[indices[:, None], indices[None, :]]
                for name in RELATION_NAMES}
    positive = expanded["positive_candidate"] & expanded["same_target"] & distinct_view & ~expanded["uncertain"]
    negative = expanded["negative_allowed"] & ~expanded["same_target"] & ~expanded["uncertain"] & distinct_view
    allowed = positive | negative
    return tuple(mask.to(device=device) for mask in (positive, negative, allowed))


def _batch_counters(positive: torch.Tensor, negative: torch.Tensor) -> tuple[torch.Tensor, dict]:
    has_positive, has_negative = positive.any(dim=1), negative.any(dim=1)
    valid = has_positive & has_negative
    counters = {
        "batch_samples": len(valid),
        "valid_anchors": int(valid.sum().item()),
        "invalid_anchors": int((~valid).sum().item()),
        "without_positive": int((~has_positive).sum().item()),
        "without_negative": int((~has_negative).sum().item()),
        "without_both": int((~has_positive & ~has_negative).sum().item()),
        "skipped_batch": not bool(valid.any().item()),
    }
    return valid, counters


def _loss_inputs(embeddings, target_indices, relations, sample_ids):
    if embeddings.ndim != 2 or embeddings.shape[0] != len(target_indices) or not embeddings.is_floating_point():
        raise ValueError("Loss requires a floating [batch, dimension] projection")
    if not torch.isfinite(embeddings).all():
        raise ValueError("Non-finite projection cannot enter a metric loss")
    z = F.normalize(embeddings, p=2, dim=1)
    positive, negative, allowed = sample_masks(target_indices, relations, sample_ids, device=z.device)
    valid, counters = _batch_counters(positive, negative)
    return z, positive, negative, allowed, valid, counters


def supervised_contrastive_loss(embeddings: torch.Tensor, target_indices, relations: Mapping,
                                sample_ids: Sequence | None = None, temperature: float = 0.07):
    """Supervised contrastive mean over valid anchors; uncertainty never enters Z."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("SupCon temperature must be finite and positive")
    z, positive, _, allowed, valid, counters = _loss_inputs(embeddings, target_indices, relations, sample_ids)
    if counters["skipped_batch"]:
        return None, counters
    logits = (z @ z.T) / temperature
    selected = logits[valid]
    selected_positive = positive[valid]
    log_denominator = torch.logsumexp(selected.masked_fill(~allowed[valid], -torch.inf), dim=1)
    per_positive_mean = ((selected - log_denominator[:, None]) * selected_positive).sum(dim=1) / selected_positive.sum(dim=1)
    loss = -per_positive_mean.mean()
    if not torch.isfinite(loss):
        raise ValueError("SupCon loss is not finite")
    return loss, counters


def batch_hard_triplet_loss(embeddings: torch.Tensor, target_indices, relations: Mapping,
                           sample_ids: Sequence | None = None, margin: float = 0.2):
    """Batch-hard hinge using cosine distance on unit vectors and legal masks."""
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Triplet margin must be finite and nonnegative")
    z, positive, negative, _, valid, counters = _loss_inputs(embeddings, target_indices, relations, sample_ids)
    if counters["skipped_batch"]:
        return None, counters
    distance = (1 - z @ z.T).clamp(min=0)
    hardest_positive = distance[valid].masked_fill(~positive[valid], -torch.inf).max(dim=1).values
    hardest_negative = distance[valid].masked_fill(~negative[valid], torch.inf).min(dim=1).values
    terms = F.relu(hardest_positive - hardest_negative + margin)
    counters["active_triplet_anchors"] = int((terms > 0).sum().item())
    loss = terms.mean()
    if not torch.isfinite(loss):
        raise ValueError("Triplet loss is not finite")
    return loss, counters


class PKBatchSampler:
    """Deterministic P distinct targets, K distinct original views per target."""

    def __init__(self, target_indices, p: int = 16, k: int = 2,
                 steps_per_epoch: int | None = None, seed: int = 42, sample_ids: Sequence | None = None):
        indices = _indices(target_indices, "Training target indices")
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 2 for x in (p, k)):
            raise ValueError("PK sampling requires P and K at least two")
        self.groups = {}
        if sample_ids is not None and len(sample_ids) != len(indices):
            raise ValueError("Sample identifier count differs from training rows")
        seen = {}
        for row, label in enumerate(indices.tolist()):
            identity = row if sample_ids is None else sample_ids[row]
            if identity in seen:
                if seen[identity][0] != label:
                    raise ValueError("The same original source view has conflicting target labels")
                continue
            seen[identity] = (label, row)
            self.groups.setdefault(label, []).append(row)
        if not self.groups or any(len(rows) < k for rows in self.groups.values()):
            raise ValueError("Every selected training target needs K distinct original views")
        if len(self.groups) < 2:
            raise ValueError("PK sampling requires multiple training targets")
        self.p = min(p, len(self.groups))
        self.k, self.seed = k, int(seed)
        self.steps_per_epoch = (math.ceil(len(indices) / (self.p * k))
                                if steps_per_epoch is None else steps_per_epoch)
        if isinstance(self.steps_per_epoch, bool) or not isinstance(self.steps_per_epoch, int) or self.steps_per_epoch < 1:
            raise ValueError("PK steps per epoch must be a positive integer")

    def batches(self, epoch: int) -> list[list[int]]:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Epoch must be a nonnegative integer")
        # Local RNG keeps a sampler call independent of callback/global RNG use.
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
        targets = np.array(sorted(self.groups))
        batches = []
        for _ in range(self.steps_per_epoch):
            labels = rng.choice(targets, size=self.p, replace=False)
            batch = [int(row) for label in labels for row in rng.choice(self.groups[int(label)], size=self.k, replace=False)]
            batches.append(batch)
        return batches


@dataclass
class TrainingResult:
    model: ProjectionHead
    best_state: dict[str, torch.Tensor]
    best_epoch: int
    best_validation: dict
    history: list[dict]
    counters: dict
    untrained_validation: dict


def _state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def _tensor_sha(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(str((tuple(value.shape), str(value.dtype))).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _state_sha(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode())
        digest.update(_tensor_sha(state[name]).encode())
    return digest.hexdigest()


def _selection_score(validation: dict) -> tuple[float, ...]:
    raw = validation.get("selection_score")
    score = (raw,) if isinstance(raw, (int, float)) else raw
    if not isinstance(score, (tuple, list)) or not score or any(not math.isfinite(float(x)) for x in score):
        raise ValueError("Validation callback must return a finite selection_score")
    return tuple(float(x) for x in score)


def train_head(train_features, sample_target_indices, relations: Mapping, architecture: str,
               loss_name: str, seed: int, config: HeadTrainingConfig | Mapping,
               validation_callback: Callable[[ProjectionHead, int], dict], *,
               sample_ids: Sequence | None = None, sample_splits: Sequence[str] | None = None) -> TrainingResult:
    """Fit only a projection head; choose trained checkpoints using Validation.

    Epoch zero is an untrained projection control and is not eligible as a
    learned checkpoint. Callbacks run in inference_mode and eval mode. They must
    return an explicit maximizing selection_score, including any tie-breaks.
    """
    config = config if isinstance(config, HeadTrainingConfig) else HeadTrainingConfig(**config)
    if loss_name not in {"supcon", "triplet"}:
        raise ValueError("Loss must be supcon or triplet")
    for value in (config.epochs, config.evaluation_interval):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("Epoch/evaluation counts must be positive integers")
    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0 or not math.isfinite(config.weight_decay) or config.weight_decay < 0:
        raise ValueError("Invalid optimizer hyperparameters")
    if not callable(validation_callback):
        raise ValueError("A Validation-only checkpoint selection callback is required")
    original_features = torch.as_tensor(train_features)
    if original_features.ndim != 2 or len(original_features) < 1 or original_features.shape[1] < 1:
        raise ValueError("Training CLS input must be a nonempty [samples, dimension] matrix")
    if not original_features.is_floating_point() or not torch.isfinite(original_features).all():
        raise ValueError("Training CLS must be finite floating point values")
    original_sha = _tensor_sha(original_features)
    features = original_features.detach().to(device=config.device, dtype=torch.float32).clone()
    labels = _indices(sample_target_indices, "Training target indices")
    if len(labels) != len(features):
        raise ValueError("Training features and target indices differ in length")
    if sample_splits is not None and (len(sample_splits) != len(features) or any(x != "train" for x in sample_splits)):
        raise ValueError("Only Train rows may enter Head optimization; Validation and Test are forbidden")
    matrices = validate_relations(relations)
    if labels.min() < 0 or labels.max() >= matrices["same_target"].shape[0]:
        raise ValueError("Training target is outside canonical ID order")
    if set(labels.tolist()) != set(range(matrices["same_target"].shape[0])):
        raise ValueError("Training samples do not cover the complete canonical Train ID order")
    source_ids = list(range(len(labels))) if sample_ids is None else list(sample_ids)
    sampler = PKBatchSampler(labels, config.p, config.k, config.steps_per_epoch, seed, source_ids)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    model = ProjectionHead(architecture, features.shape[1], config.output_dim, config.hidden_dim).to(config.device)
    initial_head_state_sha256 = _state_sha(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    counters = Counter(optimizer_updates=0, skipped_batches=0, backward_steps=0, gradient_steps_finite=0,
                       valid_anchors=0, invalid_anchors=0, without_positive=0, without_negative=0,
                       without_both=0, batches_seen=0, evaluated_trained_checkpoints=0)
    gradient_norms = []
    history = []

    def evaluate(epoch: int):
        model.eval()
        with torch.inference_mode():
            value = validation_callback(model, epoch)
        if not isinstance(value, dict):
            raise ValueError("Validation callback must return a dictionary")
        score = _selection_score(value)
        # An evaluation callback cannot leave trainable parameter gradients.
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise ValueError("Validation callback left parameter gradients")
        return value, score

    optimizer.zero_grad(set_to_none=True)
    untrained_validation, _ = evaluate(0)
    history.append({"epoch": 0, "phase": "untrained_control", "eligible_for_checkpoint": False,
                    "validation": untrained_validation})
    best_score, best_state, best_validation, best_epoch = None, None, None, None
    for epoch in range(1, config.epochs + 1):
        model.train()
        weighted_losses, valid_count, epoch_updates, epoch_skips = 0.0, 0, 0, 0
        for batch in sampler.batches(epoch):
            optimizer.zero_grad(set_to_none=True)  # Includes the no-valid-anchor branch.
            output = model(features[batch])
            function = supervised_contrastive_loss if loss_name == "supcon" else batch_hard_triplet_loss
            keyword = {"temperature": config.temperature} if loss_name == "supcon" else {"margin": config.margin}
            loss, stats = function(output, labels[batch], matrices, [source_ids[i] for i in batch], **keyword)
            counters["batches_seen"] += 1
            for key in ("valid_anchors", "invalid_anchors", "without_positive", "without_negative", "without_both"):
                counters[key] += stats[key]
            if loss is None:
                counters["skipped_batches"] += 1
                epoch_skips += 1
                continue
            loss.backward()
            counters["backward_steps"] += 1
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            if not gradients or any(not torch.isfinite(g).all() for g in gradients):
                raise ValueError("Head gradients are absent or non-finite")
            gradient_norm = math.sqrt(sum(float(g.detach().double().square().sum()) for g in gradients))
            gradient_norms.append(gradient_norm)
            counters["gradient_steps_finite"] += 1
            optimizer.step()
            counters["optimizer_updates"] += 1
            epoch_updates += 1
            weighted_losses += float(loss.detach()) * stats["valid_anchors"]
            valid_count += stats["valid_anchors"]
        optimizer.zero_grad(set_to_none=True)
        entry = {"epoch": epoch, "phase": "trained", "loss": weighted_losses / valid_count if valid_count else None,
                 "valid_anchors": valid_count, "optimizer_updates": epoch_updates, "skipped_batches": epoch_skips}
        if epoch % config.evaluation_interval == 0 or epoch == config.epochs:
            validation, score = evaluate(epoch)
            entry["validation"] = validation
            entry["eligible_for_checkpoint"] = True
            counters["evaluated_trained_checkpoints"] += 1
            if best_score is None or score > best_score:
                best_score, best_state, best_validation, best_epoch = score, _state(model), validation, epoch
        history.append(entry)
    if best_state is None:
        raise ValueError("No trained checkpoint was evaluated")
    final_head_state_sha256 = _state_sha(model.state_dict())
    model.load_state_dict(best_state, strict=True)
    model.eval()
    if _tensor_sha(original_features) != original_sha:
        raise ValueError("Original CLS cache tensor changed during Head optimization")
    result_counters = dict(counters)
    result_counters.update({"train_features_detached": not features.requires_grad,
        "input_cls_sha256_before": original_sha, "input_cls_sha256_after": _tensor_sha(original_features),
        "split_attestation": "all_train" if sample_splits is not None else "not_provided",
        "optimizer_parameter_count": sum(p.numel() for p in model.parameters()),
        "backbone_parameter_count_in_optimizer": 0, "scheduler_steps": 0,
        "min_head_gradient_norm": min(gradient_norms) if gradient_norms else None,
        "max_head_gradient_norm": max(gradient_norms) if gradient_norms else None,
        "positive_gradient_steps": sum(x > 0 for x in gradient_norms),
        "training_samples": len(features), "training_target_count": len(set(labels.tolist())),
        "backbone_object_accepted": False, "image_augmentation_used": False,
        "initial_head_state_sha256": initial_head_state_sha256,
        "selected_head_state_sha256": _state_sha(best_state),
        "final_head_state_sha256": final_head_state_sha256,
        "head_parameters_changed": initial_head_state_sha256 != _state_sha(best_state),
        "triplet_distance": "cosine_distance_on_L2_normalized_projection"})
    return TrainingResult(model, best_state, best_epoch, best_validation, history, result_counters, untrained_validation)
