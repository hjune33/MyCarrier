"""Seal, preflight, one-shot infer, then analyze the approved v2 Proxy Test.

No learning or Test calibration. Historical runners/locks remain untouched.
Only the `infer` subcommand presents Test images to the model, once per row.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'dinov2-carrier-baseline'))
from phase10_protocol import (build_evaluation_protocol, json_digest,
                              validate_evaluation_protocol)
from phase10_ledger import (append_event, claim_once, complete_once,
                            read_events, verify_claims, verify_completion,
                            verify_shards, write_embedding_shard_once)
from phase9_multigallery import (CHECKPOINT_SHA, CONFIG_SHA, COMPLETED_SHA,
                                 verify_model_files)
from v2_data import load_v2_dataset, sha256_file

LOCK = '519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3'
EXP = ROOT / 'experiments/phase10-v2-test-2026-11-18'
SOURCE = ROOT / 'datasets/phase7-v2-source'
BASE = ROOT / 'datasets/phase7-model-base'
MODEL_RUN = ROOT / 'carrier-runs/phase7-local-2026-11-18/last2-v1'
TEST_RUN = ROOT / 'carrier-runs/phase10-v2-test-2026-11-18/test-once-v1'
GUARDS = [EXP / 'one-shot-guard.json', ROOT / 'datasets/.locked-v2-test-519976768737ef8fd27e0e9c2.json']
CODE = ['scripts/phase10_evaluate.py', 'scripts/phase10_protocol.py', 'scripts/phase10_ledger.py',
        'scripts/phase10_results.py', 'scripts/phase9_multigallery.py', 'scripts/phase8_open_set.py',
        'scripts/verify_phase7_checkpoint.py', 'dinov2-carrier-baseline/dinov2_features.py',
        'dinov2-carrier-baseline/v2_data.py', 'dinov2-carrier-baseline/local_finetuning.py',
        'dinov2-carrier-baseline/image_training.py', 'dinov2-carrier-baseline/head_training.py',
        'dinov2-carrier-baseline/retrieval_metrics.py']
INFERENCE = {'device': 'mps', 'batch_size': 8, 'dtype': 'float32',
             'normalization': 'torch F.normalize output then NumPy float64 ranking',
             'max_driver_gib': 10, 'max_swap_growth_gib': 1, 'automatic_fallback': False}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def dataset():
    return load_v2_dataset(ROOT / 'audits/2026-11-18/v2-finalization', SOURCE,
                           expected_lock_sha256=LOCK, repository_root=ROOT, verify_images=False)


def model_pins():
    from dinov2_features import Dinov2ImageProcessor, model_artifact_metadata
    from local_finetuning import REVISION, WEIGHTS
    from verify_phase7_checkpoint import verify_code_and_environment
    verify_model_files(MODEL_RUN)
    config = json.loads((MODEL_RUN / 'config.json').read_text())
    verify_code_and_environment(config)
    artifact = model_artifact_metadata(BASE, REVISION)
    if artifact != config['model'] or artifact['weights_sha256'] != WEIGHTS:
        raise ValueError('Pinned official base model identity differs')
    if (config['mode'] != 'last2' or config['seed'] != 42
            or config['preprocessing'] != Dinov2ImageProcessor().configuration):
        raise ValueError('Fixed Last2 preprocessing/model differs')
    return {'checkpoint_sha256': CHECKPOINT_SHA, 'config_sha256': CONFIG_SHA,
            'completed_sha256': COMPLETED_SHA, 'base_artifact': artifact,
            'preprocessing': config['preprocessing'], 'versions': config['versions'],
            'inference': dict(INFERENCE)}


def code_pins():
    return {name: sha256_file(ROOT / name) for name in CODE}


def require_seal(path, expected_sha):
    path = Path(path)
    if path.is_symlink() or sha256_file(path) != expected_sha:
        raise ValueError('Frozen pre-Test protocol SHA differs')
    value = json.loads(path.read_text())
    data = dataset()
    if value.get('model', {}).get('artifacts') != model_pins() or value.get('code_sha256') != code_pins():
        raise ValueError('Current model/runtime/code differs from sealed artifacts')
    validate_evaluation_protocol(value, data)
    if sha256_file(path) != expected_sha:
        raise ValueError('Protocol changed while validating')
    return value, data


def prepare(output):
    output = Path(output).resolve()
    if output.exists() or output.parent != EXP:
        raise ValueError('Use a fresh immediate Phase10 preparation directory')
    if any(p.exists() or p.is_symlink() for p in GUARDS) or TEST_RUN.exists():
        raise ValueError('v2 Test already claimed or output exists; do not create a new protocol')
    data = dataset()
    protocol = build_evaluation_protocol(data, model_pins(), code_pins())
    # No scores are computed: representative raw/pixel integrity only.
    for row in data.rows_for('test'):
        with data.read(row):
            pass
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'evaluation-protocol.json', protocol)
    report = {'schema': 'phase10-pre-Test-preparation-v1',
              'user_authorization': 'Phase10 current user request authorizes one fixed v2 Test inference; old Phase5 protected',
              'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
              'protocol_file_sha256': sha256_file(output / 'evaluation-protocol.json'),
              'test_integrity_raw_and_pixel_verified': 289, 'test_model_inference_calls': 0,
              'source_root': str(SOURCE), 'model_checkpoint_sha256': CHECKPOINT_SHA,
              'original_dataset_lock_modified': False, 'paid_gpu_used': False}
    write_json(output / 'preparation.json', report)
    return report


def configure_mps():
    import torch
    if (not torch.backends.mps.is_available()
            or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '0'):
        raise RuntimeError('Requires local MPS without silent CPU fallback')
    watermark = os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO')
    if watermark is not None and float(watermark) <= 0:
        raise RuntimeError('MPS watermark must not be disabled')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)


def restore_model():
    import torch
    from dinov2_features import load_frozen_model
    from image_training import ImageTrainingModel, frozen_digest, load_checkpoint
    from local_finetuning import REVISION
    from verify_phase7_checkpoint import relocate_base_provenance
    model_pins()
    checkpoint = MODEL_RUN / 'epoch-003.pt'
    config = json.loads((MODEL_RUN / 'config.json').read_text())
    base = load_frozen_model(BASE, 'cpu', revision=REVISION, local_files_only=True)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if payload['epoch'] != 3:
        raise ValueError('Checkpoint epoch differs')
    relocate_base_provenance(base, payload['configuration'])
    model = ImageTrainingModel(base, mode='last2')
    load_checkpoint(checkpoint, model, expected_pins=config)
    model.requires_grad_(False).to('mps').eval()
    if any(p.requires_grad or p.grad is not None for p in model.parameters()) or any(m.training for m in model.modules()):
        raise ValueError('Evaluation model must be fully frozen and in eval mode')
    return model, frozen_digest(model)


def resource_check(start_swap):
    from local_finetuning import memory, swap_bytes
    snapshot = memory('mps')
    current_swap = swap_bytes()
    if start_swap is None or current_swap is None:
        raise RuntimeError('Cannot measure swap; no resource-blind inference')
    if (snapshot['mps_driver_bytes'] > INFERENCE['max_driver_gib'] * 1024**3
            or current_swap - start_swap > INFERENCE['max_swap_growth_gib'] * 1024**3):
        raise RuntimeError('Measured local inference resource limit exceeded')
    return {**snapshot, 'swap_bytes': current_swap, 'swap_growth_bytes': current_swap - start_swap}


def preflight(protocol_path, protocol_sha, output):
    import torch
    from image_training import frozen_digest
    from local_finetuning import extract, swap_bytes
    from phase8_open_set import gallery_protocol, load_validation_vectors, rank_protocol
    from phase9_multigallery import VECTORS_SHA
    protocol, data = require_seal(protocol_path, protocol_sha)
    output = Path(output).resolve()
    if output.exists() or output.parent != EXP:
        raise ValueError('Use a fresh Phase10 preflight directory')
    configure_mps()
    model, state_digest = restore_model()
    rows = data.rows_for('validation')
    old, _ = load_validation_vectors(MODEL_RUN / 'restored-validation.npz', rows, VECTORS_SHA, CHECKPOINT_SHA)
    started = time.monotonic(); start_swap = swap_bytes()
    import local_finetuning
    local_finetuning.RESOURCE_LIMITS = (10 * 1024**3, 1024**3, start_swap)
    new = extract(data, rows, model, 'mps', batch=8)
    if not np.allclose(old, new, atol=2e-5, rtol=0):
        raise ValueError('Fresh restoration Validation vectors differ beyond fixed tolerance')
    replay = []
    for mode in ('reduced_single', 'reduced_mean2'):
        overlay = gallery_protocol(rows, mode)
        left, right = rank_protocol(rows, old, overlay), rank_protocol(rows, new, overlay)
        if left['top1_ids'] != right['top1_ids']:
            raise ValueError('Fresh restoration changed Validation predictions')
        for op in protocol['thresholds'][mode]:
            t = op['score_threshold']
            if not np.array_equal(left['top1_scores'] >= t, right['top1_scores'] >= t):
                raise ValueError('Restoration changed decisions at frozen Validation threshold')
        replay.append({'mode': mode, 'predicted_ids_and_fixed_threshold_decisions_equal': True,
                       'maximum_score_absolute_error': float(np.max(np.abs(left['top1_scores'] - right['top1_scores'])))})
    if frozen_digest(model) != state_digest:
        raise ValueError('Restoration replay changed model state')
    output.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'phase10-model-restoration-preflight-v1', 'protocol_sha256': protocol_sha,
              'model_checkpoint_sha256': CHECKPOINT_SHA, 'full_model_state_sha256': state_digest,
              'fresh_model_restoration_verified': True, 'validation_images': len(rows),
              'validation_vectors_exact': bool(np.array_equal(old, new)),
              'maximum_vector_absolute_error': float(np.max(np.abs(old - new))),
              'fixed_threshold_decision_checks': replay, 'test_images_inferred': 0,
              'optimizer_steps': 0, 'threshold_calibration_calls': 0, 'device': 'mps',
              'elapsed_seconds': time.monotonic() - started, 'resources': resource_check(start_swap),
              'versions': model_pins()['versions']}
    write_json(output / 'model-restoration.json', report)
    return report


def infer_batches(data, rows, model, binding, output, start_swap):
    """Each Test row is presented once; shard writes follow each successful batch."""
    import torch
    from torch.nn import functional as F
    from dinov2_features import Dinov2ImageProcessor
    if rows != data.rows_for('test') or len(rows) != binding['expected_images']:
        raise ValueError('One-shot inference requires exact ordered canonical Test rows')
    if any(row['partition'] != 'test' for row in rows):
        raise ValueError('Only v2 Test may enter this inference loop')
    shards, resources = [], []
    with torch.inference_mode():
        for offset in range(0, len(rows), INFERENCE['batch_size']):
            subset = rows[offset:offset + INFERENCE['batch_size']]
            images = []
            try:
                for row in subset:
                    images.append(data.read(row))
                x = Dinov2ImageProcessor()(images, return_tensors='pt')['pixel_values'].to('mps')
            finally:
                for img in images:
                    img.close()
            vectors = F.normalize(model(x), dim=1).cpu().numpy()
            indices = np.arange(offset, offset + len(subset), dtype=np.int64)
            record = write_embedding_shard_once(output / f'batch-{offset:03d}.npz', vectors, indices, binding)
            shards.append(record)
            append_event(EXP / 'one-shot-events.jsonl', binding, 'batch_saved',
                         {'row_offset': offset, 'row_count': len(subset), 'shard': record})
            snapshot = resource_check(start_swap); resources.append(snapshot)
            print(json.dumps({'event': 'test_batch_saved', 'images_completed': offset + len(subset), 'total': len(rows)}), flush=True)
    return shards, resources


def infer(protocol_path, protocol_sha, preflight_path):
    from image_training import frozen_digest
    from local_finetuning import swap_bytes
    protocol, data = require_seal(protocol_path, protocol_sha)
    preflight_path = Path(preflight_path)
    if preflight_path.is_symlink():
        raise ValueError('Restoration preflight must be a regular immutable receipt')
    replay_bytes = preflight_path.read_bytes()
    import hashlib
    replay_sha = hashlib.sha256(replay_bytes).hexdigest()
    replay = json.loads(replay_bytes)
    if (replay.get('protocol_sha256') != protocol_sha or replay.get('fresh_model_restoration_verified') is not True
            or replay.get('model_checkpoint_sha256') != CHECKPOINT_SHA or replay.get('test_images_inferred') != 0
            or replay.get('threshold_calibration_calls') != 0):
        raise ValueError('Missing frozen-protocol Validation restoration preflight')
    if any(p.exists() or p.is_symlink() for p in GUARDS) or TEST_RUN.exists():
        raise ValueError('v2 Test was already claimed; saved artifacts only, no repeat inference')
    configure_mps()
    model, state_digest = restore_model()
    if state_digest != replay['full_model_state_sha256']:
        raise ValueError('Fresh model state differs from restoration preflight')
    start_swap = swap_bytes(); resource_check(start_swap)
    rows = data.rows_for('test')
    binding = {'dataset_lock_sha256': LOCK, 'checkpoint_sha256': CHECKPOINT_SHA,
               'protocol_sha256': protocol_sha, 'test_rows_sha256': json_digest(rows),
               'code_sha256': code_pins(), 'source_root': str(SOURCE.resolve()),
               'output_dir': str(TEST_RUN.resolve()), 'expected_images': 289,
               'guard_paths': [str(p.resolve()) for p in GUARDS],
               'preflight_file_sha256': replay_sha}
    if preflight_path.read_bytes() != replay_bytes or binding['code_sha256'] != protocol['code_sha256']:
        raise ValueError('Preflight or sealed code changed before one-shot claim')
    claim_once(GUARDS, binding)
    started = time.monotonic()
    append_event(EXP / 'one-shot-events.jsonl', binding, 'inference_started', {'images': 289})
    try:
        TEST_RUN.mkdir(parents=True, exist_ok=False)
        write_json(TEST_RUN / 'inference-binding.json', binding)
        shards, resources = infer_batches(data, rows, model, binding, TEST_RUN, start_swap)
        verify_shards(binding, shards)
        if frozen_digest(model) != state_digest:
            raise ValueError('Test inference changed frozen model state')
        # No model re-execution: concatenate saved shards only.
        arrays = []
        for record in shards:
            with np.load(record['path'], allow_pickle=False) as f:
                arrays.append(np.array(f['embeddings'], copy=True))
        combined = np.concatenate(arrays)
        merged = write_embedding_shard_once(TEST_RUN / 'test-embeddings.npz', combined, np.arange(289, dtype=np.int64), binding)
        write_json(TEST_RUN / 'embedding-manifest.json', {'binding': binding, 'shards': shards, 'merged': merged})
        report = {'test_inference_passes': 1, 'model_presentations_per_image': 1,
                  'unique_test_images_inferred': 289, 'batch_size': 8, 'device': 'mps',
                  'model_state_unchanged': True, 'full_model_state_sha256': state_digest,
                  'model_checkpoint_sha256': CHECKPOINT_SHA, 'protocol_sha256': protocol_sha,
                  'elapsed_seconds': time.monotonic() - started, 'resources': resources,
                  'maximum_sampled_mps_driver_bytes': max(x['mps_driver_bytes'] for x in resources),
                  'maximum_observed_swap_growth_bytes': max(x['swap_growth_bytes'] for x in resources),
                  'model_training_steps': 0, 'test_threshold_adjustments': 0,
                  'old_phase5_test_used': False, 'physical_evaluation_used': False, 'paid_gpu_used': False}
        write_json(TEST_RUN / 'inference-completed.json', report)
        require_seal(protocol_path, protocol_sha)
        complete_once(EXP / 'test-inference-completed.json', binding,
            {'binding': TEST_RUN / 'inference-binding.json', 'vectors': TEST_RUN / 'test-embeddings.npz',
             'embedding_manifest': TEST_RUN / 'embedding-manifest.json', 'inference': TEST_RUN / 'inference-completed.json'}, shards)
        append_event(EXP / 'one-shot-events.jsonl', binding, 'inference_completed', {'images': 289})
        return {k: v for k, v in report.items() if k != 'resources'}
    except BaseException as exc:
        append_event(EXP / 'one-shot-events.jsonl', binding, 'inference_failed_no_retry',
                     {'exception_type': type(exc).__name__, 'message': str(exc)})
        raise


def recover_saved_vectors(binding):
    """Recover only complete, hash-chained saved batches; never rerun missing rows."""
    verify_claims(binding)
    events = read_events(EXP / 'one-shot-events.jsonl', binding)
    shards = [event['details']['shard'] for event in events if event['event'] == 'batch_saved']
    verify_shards(binding, shards)
    arrays = []
    for record in shards:
        with np.load(record['path'], allow_pickle=False) as f:
            arrays.append(np.array(f['embeddings'], copy=True))
    return np.concatenate(arrays)


def analyze(protocol_path, protocol_sha, output, *, recover_saved=False):
    from phase10_results import evaluate
    protocol, data = require_seal(protocol_path, protocol_sha)
    binding = json.loads((TEST_RUN / 'inference-binding.json').read_text())
    marker = EXP / 'test-inference-completed.json'
    if recover_saved:
        vectors = recover_saved_vectors(binding)
    else:
        verify_completion(marker, binding)
    if binding['protocol_sha256'] != protocol_sha or binding['test_rows_sha256'] != json_digest(data.rows_for('test')):
        raise ValueError('Saved inference does not match frozen Test membership')
    output = Path(output).resolve()
    if output.exists() or output.parent != EXP:
        raise ValueError('Analysis must use a new Phase10 directory')
    if not recover_saved:
        with np.load(TEST_RUN / 'test-embeddings.npz', allow_pickle=False) as f:
            vectors = np.array(f['embeddings'], copy=True)
            if str(f['binding_sha256']) != json_digest(binding) or not np.array_equal(f['row_indices'], np.arange(289)):
                raise ValueError('Saved full Test vectors binding differs')
    result = evaluate(data.rows_for('test'), vectors, protocol)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'all-results.json', result)
    for key in ('metrics', 'rankings', 'predictions', 'errors'):
        write_csv(output / f'{key}.csv', result[key])
    for key in ('unknown_analysis', 'paired_comparisons', 'verification', 'similarities'):
        write_json(output / f'{key}.json', result[key])
    write_json(output / 'result-integrity.json', {'protocol_sha256': protocol_sha,
        'test_inference_completion_sha256': sha256_file(marker) if marker.exists() else None,
        'input_test_vectors_sha256': sha256_file(TEST_RUN / 'test-embeddings.npz') if not recover_saved else None,
        'saved_shard_recovery_used': recover_saved,
        'inference_post_state_receipt_verified': not recover_saved,
        'model_checkpoint_sha256': CHECKPOINT_SHA, 'dataset_lock_sha256': LOCK,
        'analysis_only_no_inference': True, 'thresholds_retuned': False,
        'outputs_sha256': {p.name: sha256_file(p) for p in output.iterdir() if p.is_file()}})
    return {'results_directory': str(output), 'fixed_threshold_metrics': result['metrics']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--output', type=Path, required=True)
    for name in ('preflight', 'infer', 'analyze', 'recover-analysis'):
        p = sub.add_parser(name)
        p.add_argument('--protocol', type=Path, required=True)
        p.add_argument('--protocol-sha256', required=True)
        if name in ('preflight', 'analyze', 'recover-analysis'):
            p.add_argument('--output', type=Path, required=True)
        else:
            p.add_argument('--preflight', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare': result = prepare(args.output)
    elif args.command == 'preflight': result = preflight(args.protocol, args.protocol_sha256, args.output)
    elif args.command == 'infer': result = infer(args.protocol, args.protocol_sha256, args.preflight)
    else: result = analyze(args.protocol, args.protocol_sha256, args.output,
                           recover_saved=args.command == 'recover-analysis')
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
