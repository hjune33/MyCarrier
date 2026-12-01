"""Warm-start fixed Last2 on a sealed Train allowlist; evaluate a held-out Proxy once."""
from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.metadata
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
import last2_continuation_split

from last2_continuation_split import (
    ROOT, V2, LOCK_SHA, OLD_SOURCE, read_media, load_v2_dataset, read_json, sha256_file,
    protected_labels, check_partition, evidence,
)
from dinov2_features import Dinov2ImageProcessor, load_frozen_model
from head_training import supervised_contrastive_loss
from image_training import (
    ImageTrainingModel, assert_frozen_unchanged, assert_gradients, frozen_digest, load_checkpoint, save_checkpoint,
)
from local_finetuning import REVISION, cover_batches, memory, relation_inputs, swap_bytes, write_json
from phase8_open_set import constrained_policy, decision_grid, gallery_protocol, load_validation_vectors, rank_protocol
from retrieval_metrics import open_set_metrics, rank_embeddings
from verify_phase7_checkpoint import relocate_base_provenance
from services.carrier_service.model import CHECKPOINT_SHA256, verify_artifacts

ORIGINAL = ROOT / "carrier-runs/phase7-local-2026-11-18/last2-v1"
BASE = ROOT / "datasets/phase7-model-base"
BASELINE_VECTORS = "18df68cf87a8d57f8aa8348588568fe6f752eb4baf5e096f93756f56eafdfeac"
SEED, EPOCHS, LR, TEMPERATURE = 42, 5, 1e-5, .07
DEVICE = "mps"


def configure():
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise RuntimeError("Run on local Mac MPS without CPU fallback")
    watermark = float(os.getenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.7"))
    if not math.isfinite(watermark) or watermark <= 0:
        raise RuntimeError("Do not disable the MPS memory watermark")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)


def require_digest(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"SHA-256 differs: {path.name}")


def load_split(path, digest):
    require_digest(path, digest)
    split = read_json(path)
    require_digest(Path(last2_continuation_split.__file__), split["split_code_sha256"])
    v2 = load_v2_dataset(V2, OLD_SOURCE, expected_lock_sha256=LOCK_SHA, repository_root=ROOT, verify_images=False)
    if split["v2_lock_sha256"] != v2.lock_sha256 or split["version"] != "mycarrier-last2-continuation-proxy-v1":
        raise ValueError("Unexpected split version")
    train, val, proxy = (split[k + "_rows"] for k in ("train", "validation", "proxy"))
    if val != v2.rows_for("validation") or split["val_gallery"] != gallery_protocol(val, "reduced_mean2"):
        raise ValueError("Validation or Gallery no longer matches the pinned cohort")
    approved, _, blocked, banned, _, inputs = evidence(v2)
    if {p.name: sha256_file(p) for p in inputs} != split["review_evidence_sha256"]:
        raise ValueError("Review evidence differs")
    check_partition(train, val, proxy, blocked, banned)
    held = protected_labels(v2)
    if any(r["source_label"] not in approved or r["source_label"] in held
           for r in train + proxy if r.get("origin") == "added"):
        raise ValueError("Image is outside the reviewed upload cohort")
    return split, v2


def restore(path, config, checkpoint_sha):
    require_digest(path, checkpoint_sha)
    source_config = verify_artifacts()
    if config["model"] != source_config["model"] or config["preprocessing"] != source_config["preprocessing"]:
        raise ValueError("Restore model/processor configuration differs")
    base = load_frozen_model(BASE, "cpu", revision=REVISION, local_files_only=True)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    relocate_base_provenance(base, payload["configuration"])
    model = ImageTrainingModel(base, mode="last2")
    # Fresh optimizer and RNG for continuation; restore all 40 adapted tensors.
    load_checkpoint(path, model, expected_pins=config)
    names = [name for name, param in model.named_parameters() if param.requires_grad]
    if len(names) != 40 or not all(name.startswith(("backbone.encoder.layer.10.", "backbone.encoder.layer.11.",
                                                    "backbone.layernorm.", "head.")) for name in names):
        raise ValueError("Unexpected Last2 trainable state")
    return model.to(DEVICE).eval()


def host_pixels(rows, frames, expected_partition):
    if any(r["partition"] != expected_partition for r in rows):
        raise ValueError("Unexpected media read scope")
    processor = Dinov2ImageProcessor()
    pixels = torch.empty((len(rows), 3, 224, 224), dtype=torch.float32)
    for start in range(0, len(rows), 16):
        images = []
        try:
            for row in rows[start:start + 16]:
                images.append(read_media(row, frames))
            pixels[start:start + len(images)] = processor(images, return_tensors="pt")["pixel_values"]
        finally:
            for image in images:
                image.close()
    return pixels


def sample_memory(initial_swap):
    stats = memory(DEVICE)
    current = swap_bytes()
    growth = current - initial_swap if current is not None else None
    if growth is None or growth > 1024**3 or stats["mps_driver_bytes"] > 10 * 1024**3:
        raise RuntimeError("MPS driver/swap resource guard exceeded")
    return dict(stats, swap_growth_bytes=growth)


def embed(model, pixels, initial_swap):
    model.eval()
    with torch.inference_mode():
        chunks = []
        for start in range(0, len(pixels), 8):
            value = model(pixels[start:start + 8].to(DEVICE))
            chunks.append(F.normalize(value, dim=1).cpu().numpy())
            if start % 128 == 0:
                sample_memory(initial_swap)
    vectors = np.concatenate(chunks)
    if vectors.shape != (len(pixels), 128) or not np.isfinite(vectors).all():
        raise RuntimeError("Invalid embeddings")
    return vectors


def val_metrics(rows, vectors, gallery):
    ranking = rank_protocol(rows, vectors, gallery)
    policy = constrained_policy(decision_grid(ranking), .05, score_only=True)
    return {"top1": ranking["top1_accuracy"], "mAP": ranking["mAP"], **policy}


def selection_key(m, epoch):
    return m["fnir"], -m["mAP"], -m["top1"], epoch


def train_run(split, v2, split_sha, output):
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    train, val = split["train_rows"], split["validation_rows"]
    gallery = split["val_gallery"]
    frames = v2.protocol["approved_frame0_raw_sha256"]
    source_config = verify_artifacts()
    baseline, _ = load_validation_vectors(ORIGINAL / "restored-validation.npz", val, BASELINE_VECTORS, CHECKPOINT_SHA256)
    baseline_metrics = val_metrics(val, baseline, gallery)
    write_json(output / "baseline-validation.json", baseline_metrics)
    initial_swap = swap_bytes()
    if initial_swap is None:
        raise RuntimeError("Cannot establish local swap baseline")
    train_pixels = host_pixels(train, frames, "train")
    val_pixels = host_pixels(val, frames, "validation")
    model = restore(ORIGINAL / "epoch-003.pt", source_config, CHECKPOINT_SHA256)
    frozen = frozen_digest(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    pins = {"parent_checkpoint_sha256": CHECKPOINT_SHA256, "split_sha256": split_sha,
            "lock_sha256": LOCK_SHA, "mode": "last2", "model": source_config["model"],
            "preprocessing": source_config["preprocessing"], "seed": SEED,
            "epochs": EPOCHS, "learning_rate": LR, "weight_decay": 1e-4,
            "loss": "supcon", "temperature": TEMPERATURE, "p": 4, "k": 2,
            "trainer_sha256": sha256_file(Path(__file__)),
            "versions": {n: importlib.metadata.version(n) for n in source_config["versions"]}}
    write_json(output / "config.json", pins)
    target, relations, _ = relation_inputs(v2, train)
    history, best, best_vectors, updates, peak = [], None, None, 0, 0
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.monotonic()
        model.train()
        batches = cover_batches(train, epoch, SEED)
        losses, covered = [], set()
        for step, batch in enumerate(batches):
            optimizer.zero_grad(set_to_none=True)
            embeddings = model(train_pixels[batch].to(DEVICE))
            loss, _ = supervised_contrastive_loss(embeddings, [target[i] for i in batch], relations,
                                                  temperature=TEMPERATURE, sample_ids=[train[i]["view_group"] for i in batch])
            if loss is None:
                continue
            loss.backward()
            if step == 0:
                gradient = assert_gradients(model)
                grad_names = gradient["nonzero_gradient_names"]
                if not all(any(n.startswith(prefix) for n in grad_names) for prefix in (
                        "backbone.encoder.layer.10.", "backbone.encoder.layer.11.", "backbone.layernorm.", "head.")):
                    raise RuntimeError("Trainable group received no gradient")
                write_json(output / f"gradient-{epoch:03}.json", gradient)
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            losses.append(float(loss.detach().cpu()))
            covered.update(batch)
            if step % 20 == 0 or step == len(batches) - 1:
                stats = sample_memory(initial_swap)
                peak = max(peak, stats["mps_driver_bytes"])
                print({"epoch": epoch, "step": step + 1, "steps": len(batches), "loss": losses[-1]}, flush=True)
        if len(covered) != len(train):
            raise RuntimeError("Incomplete Train coverage")
        optimizer.zero_grad(set_to_none=True)
        assert_frozen_unchanged(model, frozen)
        vectors = embed(model, val_pixels, initial_swap)
        metrics = val_metrics(val, vectors, gallery)
        name = f"epoch-{epoch:03}.pt"
        save_checkpoint(output / name, model, optimizer, epoch, pins, extra={"validation": metrics})
        row = {"epoch": epoch, "checkpoint": name, "sha256": sha256_file(output / name),
               "coverage": len(covered), "loss": float(np.mean(losses)), "seconds": time.monotonic() - epoch_start,
               "validation": metrics}
        write_json(output / f"epoch-{epoch:03}.json", row)
        history.append(row)
        if best is None or selection_key(metrics, epoch) < selection_key(best["validation"], best["epoch"]):
            best, best_vectors = row, vectors
        print({"epoch_complete": epoch, "top1": metrics["top1"], "mAP": metrics["mAP"],
               "fnir": metrics["fnir"], "fpir": metrics["fpir"]}, flush=True)
    del optimizer, params, model, train_pixels
    torch.mps.empty_cache()
    fresh = restore(output / best["checkpoint"], pins, best["sha256"])
    if not np.array_equal(embed(fresh, val_pixels, initial_swap), best_vectors):
        raise RuntimeError("Fresh checkpoint did not reproduce Validation embeddings")
    fresh.requires_grad_(False)
    state_sha = frozen_digest(fresh)
    lock = {"split_sha256": split_sha, "checkpoint_sha256": best["sha256"], "checkpoint": best["checkpoint"],
            "model_state_sha256": state_sha, "config_sha256": sha256_file(output / "config.json"),
            "baseline_checkpoint_sha256": CHECKPOINT_SHA256, "threshold_source": "validation",
            "baseline_threshold": baseline_metrics["score_threshold"],
            "candidate_threshold": best["validation"]["score_threshold"]}
    write_json(output / "proxy-operating-lock.json", lock)
    write_json(output / "completed.json", {"selected": best, "baseline_validation": baseline_metrics, "epochs": history,
               "total_seconds": time.monotonic() - start, "optimizer_updates": updates,
               "sampled_peak_mps_driver_bytes": peak, "final_memory": sample_memory(initial_swap),
               "fresh_val_vector_equality": True, "frozen_prefix_unchanged": True,
               "independent_test_executed": False, "status": "development_candidate"})


def proxy_ranking(rows, vectors):
    gallery = defaultdict(list)
    query = []
    for i, row in enumerate(rows):
        if row["role"] == "gallery":
            gallery[row["source_label"]].append(vectors[i])
        else:
            query.append(i)
    ids = sorted(gallery)
    protos = [np.stack(gallery[label]).astype(np.float64).mean(axis=0) for label in ids]
    return rank_embeddings(protos, ids, vectors[query], [rows[i]["source_label"] for i in query])


def proxy_run(split, v2, split_sha, output):
    lock = read_json(output / "proxy-operating-lock.json")
    if lock["threshold_source"] != "validation" or lock["split_sha256"] != split_sha:
        raise ValueError("Proxy operating point is not sealed")
    require_digest(output / "config.json", lock["config_sha256"])
    picked = read_json(output / "completed.json")["selected"]
    if (picked["checkpoint"], picked["sha256"]) != (lock["checkpoint"], lock["checkpoint_sha256"]):
        raise ValueError("Selected checkpoint differs from seal")
    initial_swap = swap_bytes()
    if initial_swap is None:
        raise RuntimeError("Cannot establish local swap baseline")
    rows = split["proxy_rows"]
    pixels = host_pixels(rows, v2.protocol["approved_frame0_raw_sha256"], "proxy")
    require_digest(output / lock["checkpoint"], lock["checkpoint_sha256"])
    write_json(output / "proxy-started.json", {"split_sha256": split_sha,
               "operating_lock_sha256": sha256_file(output / "proxy-operating-lock.json")})
    reports = {}
    event = {}
    for name, ckpt, config, pin in (
            ("baseline", ORIGINAL / "epoch-003.pt", verify_artifacts(), CHECKPOINT_SHA256),
            ("candidate", output / lock["checkpoint"], read_json(output / "config.json"), lock["checkpoint_sha256"])):
        model = restore(ckpt, config, pin)
        model.requires_grad_(False)
        before = frozen_digest(model)
        if name == "candidate" and before != lock["model_state_sha256"]:
            raise ValueError("Restored selected model differs")
        ranking = proxy_ranking(rows, embed(model, pixels, initial_swap))
        threshold = lock[name + "_threshold"]
        measures = open_set_metrics(ranking["top1_scores"], ranking["top1_correct"], ranking["is_known"], threshold)
        reports[name] = {"top1": ranking["top1_accuracy"], "mAP": ranking["mAP"],
                         "score_threshold": threshold, **measures}
        event[name] = (ranking["top1_scores"] >= threshold) & ranking["top1_correct"] & ranking["is_known"]
        assert_frozen_unchanged(model, before)
        del model
        torch.mps.empty_cache()
    reports["paired_known"] = {"rescued": int(np.count_nonzero(event["candidate"] & ~event["baseline"])),
                               "lost": int(np.count_nonzero(event["baseline"] & ~event["candidate"]))}
    write_json(output / "proxy-results.json", reports)
    print(reports, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "proxy"))
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--split-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure()
    split, v2 = load_split(args.split, args.split_sha256)
    run = train_run if args.command == "train" else proxy_run
    run(split, v2, args.split_sha256, args.output)
