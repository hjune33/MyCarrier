#!/usr/bin/env python3
"""Audit saved Phase 8 seed/epoch results. No model or source-image inference.

The three-seed statistics describe Validation-selected checkpoints and are not
independent Test estimates or evidence of significance from three replicates.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dinov2-carrier-baseline'))
sys.path.insert(0, str(ROOT / 'scripts'))
from local_finetuning import LOCK, cover_batches, write_json
from summarize_phase7 import verify_validation_vectors
from verify_phase7_checkpoint import selected_checkpoint, verify_code_and_environment
from v2_data import load_v2_dataset, sha256_file

FAMILIES = ('head_only', 'lora', 'last2')
METRICS = ('top1', 'mAP', 'f1', 'fpir', 'fnir')
BUDGETS = {'head_only': (100, 1e-3), 'lora': (5, 1e-4), 'last2': (5, 1e-5)}
SELECTION = 'validation_mAP_then_top1_then_f1_then_lower_fpir_then_earlier_epoch'


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def selection_key(entry: dict) -> tuple:
    values = entry['metrics']
    return values['mAP'], values['top1'], values['f1'], -values['fpir'], -entry['epoch']


def describe(values) -> dict:
    values = [float(value) for value in values]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError('Statistics require nonempty finite values')
    return {'n': len(values), 'mean': statistics.mean(values),
            'sample_sd': statistics.stdev(values) if len(values) >= 2 else None,
            'min': min(values), 'max': max(values), 'range': max(values) - min(values)}


def validate_metrics(metrics: dict) -> None:
    """Check stored query-level counts with independent identification formulas."""
    for name in (*METRICS, 'threshold', 'precision', 'recall', 'accuracy'):
        value = metrics[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'Invalid Validation metric: {name}')
        if name != 'threshold' and not 0 <= value <= 1:
            raise ValueError(f'Out-of-range Validation metric: {name}')
    if not -1 <= metrics['threshold'] <= np.nextafter(1.0, np.inf):
        raise ValueError('Out-of-range cosine threshold')
    if (metrics['query_count'], metrics['known_query_count'], metrics['unknown_query_count']) != (218, 158, 60):
        raise ValueError('Wrong locked Validation query population')
    names = ('known_correct_accepted', 'known_misidentified', 'known_rejected',
             'unknown_accepted', 'unknown_rejected', 'tp', 'fp', 'fn', 'tn')
    if any(isinstance(metrics[name], bool) or not isinstance(metrics[name], int) or metrics[name] < 0
           for name in names):
        raise ValueError('Invalid identification event count')
    correct, wrong, rejected = (metrics[name] for name in names[:3])
    unknown_accepted, unknown_rejected = (metrics[name] for name in names[3:5])
    if correct + wrong + rejected != 158 or unknown_accepted + unknown_rejected != 60:
        raise ValueError('Identification counts differ from Validation population')
    tp, fp, fn, tn = correct, wrong + unknown_accepted, rejected + wrong, unknown_rejected
    expected = {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                'fpir': unknown_accepted / 60, 'fnir': fn / 158,
                'precision': tp / (tp + fp) if tp + fp else 0.,
                'recall': tp / 158, 'accuracy': (tp + tn) / 218}
    if any(abs(metrics[name] - value) > 1e-12 for name, value in expected.items()):
        raise ValueError('Independent identification count/metric mismatch')
    if abs(metrics['top1'] * 158 - round(metrics['top1'] * 158)) > 1e-9:
        raise ValueError('Top1 is not a Known-query fraction')
    if metrics['top1'] + 1e-12 < tp / 158 or metrics['mAP'] + 1e-12 < metrics['top1']:
        raise ValueError('Inconsistent ranking and identification metrics')


def validate_config(config: dict, reference: dict, family: str, seed: int, head_sha: str | None) -> None:
    if family not in BUDGETS or seed not in (42, 43, 44):
        raise ValueError('Unexpected family or seed')
    epochs, rate = BUDGETS[family]
    expected = {'lock_sha256': LOCK, 'mode': family, 'seed': seed, 'epochs': epochs,
                'learning_rate': rate, 'p': 4, 'k': 2, 'loss': 'supcon', 'temperature': .07,
                'weight_decay': 1e-4, 'augmentation': False, 'test_inference': False,
                'physical_evaluation_inference': False, 'train_images': 1254, 'train_ids': 254,
                'validation_images': 282, 'validation_known_queries': 158,
                'validation_unknown_queries': 60, 'selection': SELECTION,
                'initial_head_sha256': None if family == 'head_only' else head_sha}
    if any(config.get(name) is not False for name in ('augmentation', 'test_inference', 'physical_evaluation_inference')):
        raise ValueError('Protection and augmentation flags must be JSON false')
    if any(config.get(name) != value for name, value in expected.items()):
        raise ValueError('Run differs from the fixed Phase 7 seed-repetition protocol')
    for name in ('model', 'preprocessing', 'versions', 'code_sha256'):
        if config.get(name) != reference.get(name):
            raise ValueError(f'Run input provenance differs: {name}')


def audit_history(history: list[dict], completed: dict, epochs: int, train_rows: list[dict], seed: int) -> dict:
    if (len(history) != epochs or any(type(entry['epoch']) is not int for entry in history)
            or [entry['epoch'] for entry in history] != list(range(1, epochs + 1))):
        raise ValueError('History does not contain the complete ordered epoch budget')
    expected_steps = 0
    for entry in history:
        if (not math.isfinite(entry['loss']) or not math.isfinite(entry['training_seconds'])
                or entry['training_seconds'] < 0 or entry['unique_train_images'] != len(train_rows)):
            raise ValueError('Incomplete coverage or non-finite epoch training measurement')
        validate_metrics(entry['metrics'])
        expected_steps += len(cover_batches(train_rows, entry['epoch'], seed, 4))
    best = max(history, key=selection_key)
    if completed['best_checkpoint'] != f"epoch-{best['epoch']:03d}.pt" or completed['metrics'] != best['metrics']:
        raise ValueError('Selected checkpoint differs from the predeclared Validation selection rule')
    if (completed['epochs'] != epochs or completed['optimizer_updates'] != expected_steps
            or completed['unique_train_images_seen'] != len(train_rows)):
        raise ValueError('Run update/coverage counters differ from the deterministic Train sampler')
    for name in ('frozen_unchanged', 'checkpoint_output_equal'):
        if completed.get(name) is not True:
            raise ValueError(f'Actual training validation did not pass: {name}')
    if completed.get('test_inference') is not False or completed.get('physical_evaluation_inference') is not False:
        raise ValueError('Run used protected evaluation data')
    final = history[-1]
    result = {'selected_epoch': best['epoch'], 'final_epoch': final['epoch'],
              'optimizer_steps_verified': expected_steps,
              'all_epochs_full_train_coverage': True,
              'finite_epoch_losses_and_times': True,
              'training_seconds': sum(entry['training_seconds'] for entry in history),
              'loss_first': history[0]['loss'], 'loss_final': final['loss'],
              'best_mAP_minus_final_mAP': best['metrics']['mAP'] - final['metrics']['mAP']}
    result.update({f'final_minus_selected_{name}': final['metrics'][name] - best['metrics'][name]
                   for name in METRICS})
    return result


def audit_manifest(manifest_path: Path) -> dict:
    """Read-only SHA verification of previously preserved Phase 7 artifacts."""
    source = json.loads(manifest_path.read_text())
    total_bytes = 0
    for name, expected in source.items():
        relative = Path(name)
        if (relative.is_absolute() or '..' in relative.parts or '\\' in name
                or not (name.startswith('carrier-runs/phase7-local-2026-11-18/')
                        or name.startswith('datasets/phase7-model-base/'))):
            raise ValueError('Unexpected Phase 7 preservation manifest path')
        path = ROOT / relative
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError('Missing or unsafe preserved artifact')
        if path.stat().st_size != expected['bytes'] or sha256_file(path) != expected['sha256']:
            raise ValueError(f'Preserved Phase 7 artifact changed: {name}')
        total_bytes += expected['bytes']
    if not source:
        raise ValueError('Empty Phase 7 preservation manifest')
    return {'manifest_sha256': sha256_file(manifest_path), 'verified_files': len(source),
            'verified_bytes': total_bytes, 'all_preserved_sha256_unchanged': True,
            'source_image_reads': 0, 'model_inference': False}


def run_path(phase7: Path, phase8: Path, family: str, seed: int) -> Path:
    prefix = 'head' if family == 'head_only' else family
    return phase7 / f'{prefix}-v1' if seed == 42 else phase8 / f'{prefix}-seed{seed}-v1'


def audit_run(run: Path, family: str, seed: int, train: list[dict], canonical: list[dict],
              reference: dict, head_sha: str | None) -> tuple[dict, list[dict], dict]:
    config = json.loads((run / 'config.json').read_text())
    completed = json.loads((run / 'completed.json').read_text())
    history = json.loads((run / 'history.json').read_text())
    validate_config(config, reference, family, seed, head_sha)
    verify_code_and_environment(config)
    selected = selected_checkpoint(run, config, completed)
    history_audit = audit_history(history, completed, BUDGETS[family][0], train, seed)
    checksums = {}
    epochs = []
    for entry in history:
        epoch = entry['epoch']
        metrics_path = run / f'epoch-{epoch:03d}-validation/metrics.json'
        if json.loads(metrics_path.read_text()) != entry['metrics']:
            raise ValueError('Epoch metric artifact differs from history')
        checkpoint = run / f'epoch-{epoch:03d}.pt'
        if checkpoint.is_symlink() or not checkpoint.is_file():
            raise ValueError('Missing or unsafe epoch checkpoint')
        checksums[checkpoint.name] = sha256_file(checkpoint)
        epochs.append({'family': family, 'seed': seed, 'epoch': epoch, 'loss': entry['loss'],
                       'training_seconds': entry['training_seconds'],
                       'unique_train_images': entry['unique_train_images'], **{name: entry['metrics'][name] for name in (*METRICS, 'threshold')}})
    if checksums[selected.name] != completed['best_checkpoint_sha256']:
        raise ValueError('Selected checkpoint digest differs from epoch audit')
    with np.load(run / 'restored-validation.npz', allow_pickle=False) as archive:
        vectors = archive['validation']
        rows = json.loads(str(archive['rows_json']))
        if (str(archive['dataset_lock_sha256']) != LOCK
                or str(archive['checkpoint_sha256']) != completed['best_checkpoint_sha256']
                or vectors.shape != (282, 128) or vectors.dtype != np.float32):
            raise ValueError('Restored Validation vector provenance differs')
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=1e-5, rtol=0):
        raise ValueError('Restored Validation vectors are not finite normalized vectors')
    with (run / 'selected-validation/predictions.csv').open(newline='') as stream:
        predictions = list(csv.DictReader(stream))
    selected_metrics = json.loads((run / 'selected-validation/metrics.json').read_text())
    if selected_metrics != completed['metrics']:
        raise ValueError('Selected metric artifact differs from completion record')
    verify_validation_vectors(canonical, rows, vectors, predictions, selected_metrics)
    row = {'family': family, 'seed': seed, 'selected_epoch': history_audit['selected_epoch'],
           'best_checkpoint': selected.name, 'checkpoint_sha256': completed['best_checkpoint_sha256'],
           'initial_head_sha256': head_sha, **{name: selected_metrics[name] for name in (*METRICS, 'threshold')},
           'training_seconds': history_audit['training_seconds'],
           'run_seconds': completed['elapsed_seconds'],
           'process_peak_rss_bytes': completed['memory']['process_peak_rss_bytes'],
           'sampled_peak_mps_driver_bytes': completed['sampled_peak_mps_driver_bytes'],
           'swap_growth_bytes': completed['swap_end_bytes'] - completed['swap_start_bytes']}
    audit = {'family': family, 'seed': seed, 'run_dir': str(run.resolve()),
             'config_sha256': sha256_file(run / 'config.json'),
             'history_sha256': sha256_file(run / 'history.json'),
             'completion_sha256': sha256_file(run / 'completed.json'),
             'restored_validation_sha256': sha256_file(run / 'restored-validation.npz'),
             'selected_predictions_from_full_vectors_verified': True,
             'validation_metadata_matches_locked_282': True, 'epoch_checkpoint_sha256': checksums,
             **history_audit}
    return row, epochs, audit


def aggregate(selected: list[dict]) -> tuple[list[dict], list[dict]]:
    stats, paired = [], []
    for family in FAMILIES:
        entries = [row for row in selected if row['family'] == family]
        if not entries:
            continue
        for name in METRICS:
            stats.append({'family': family, 'metric': name, **describe(row[name] for row in entries)})
    for seed in sorted({row['seed'] for row in selected}):
        rows = {row['family']: row for row in selected if row['seed'] == seed}
        if len(rows) != len([row for row in selected if row['seed'] == seed]):
            raise ValueError('Duplicate family/seed result')
        if 'last2' not in rows:
            continue
        for baseline in ('head_only', 'lora'):
            if baseline not in rows:
                continue
            for name in METRICS:
                paired.append({'seed': seed, 'comparison': f'last2_minus_{baseline}', 'metric': name,
                               'delta': rows['last2'][name] - rows[baseline][name],
                               'beneficial_direction': 'negative' if name in {'fpir', 'fnir'} else 'positive'})
    return stats, paired


def plot_epochs(rows: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Separate family axes keep 5-epoch image runs readable beside 100-epoch
    # cached Head runs; the optimizer budgets are intentionally not normalized.
    colors = {42: '#1f77b4', 43: '#ff7f0e', 44: '#2ca02c'}
    for family in FAMILIES:
        family_rows = [row for row in rows if row['family'] == family]
        if not family_rows:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.5), constrained_layout=True)
        fig.suptitle(f'{family}: Validation epoch stability')
        for axis, metric in zip(axes.flat, (*METRICS, 'loss')):
            for seed in sorted({row['seed'] for row in family_rows}):
                entries = [row for row in family_rows if row['seed'] == seed]
                axis.plot([row['epoch'] for row in entries], [row[metric] for row in entries],
                          label=f'seed{seed}', color=colors[seed],
                          marker='o' if len(entries) <= 10 else None, markersize=3)
            axis.set(xlabel='Epoch', ylabel=metric, title=metric)
            axis.grid(alpha=.25)
            if metric != 'loss':
                values = [row[metric] for row in family_rows]
                axis.set_ylim(max(0., min(values) - .03), min(1., max(values) + .03))
        axes.flat[0].legend(fontsize=8, ncol=3)
        stem = f'{family}-epoch-stability'
        fig.savefig(output / f'{stem}.svg')
        svg = output / f'{stem}.svg'
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
        fig.savefig(output / f'{stem}.png', dpi=160)
        plt.close(fig)


def summarize(phase7: Path, phase8: Path, source: Path, output: Path, *, seeds=(42, 43, 44), allow_partial=False) -> dict:
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in (42, 43, 44) for seed in seeds):
        raise ValueError('Expected distinct authorized seeds42/43/44')
    dataset = load_v2_dataset(ROOT / 'audits/2026-11-18/v2-finalization', source,
                              expected_lock_sha256=LOCK, repository_root=ROOT, verify_images=False)
    train, canonical = dataset.rows_for('train'), dataset.rows_for('validation')
    if (len(train), len(canonical), sum(row['role'] == 'gallery' for row in canonical)) != (1254, 282, 64):
        raise ValueError('Unexpected locked Train/Validation membership')
    reference = json.loads((phase7 / 'head-v1/config.json').read_text())
    preservation = audit_manifest(ROOT / 'experiments/phase7-local-2026-11-18/preservation-v2/model-artifact-manifest.json')
    selected, epochs, audits, missing = [], [], [], []
    for seed in seeds:
        head = run_path(phase7, phase8, 'head_only', seed)
        parent = json.loads((head / 'completed.json').read_text()) if (head / 'completed.json').is_file() else None
        for family in FAMILIES:
            run = run_path(phase7, phase8, family, seed)
            if not (run / 'completed.json').is_file() or not (run / 'restored-validation.npz').is_file():
                if not allow_partial:
                    raise ValueError(f'Incomplete required seed run/fresh restoration: {family} seed{seed}')
                missing.append({'family': family, 'seed': seed})
                continue
            head_sha = None if family == 'head_only' else parent['best_checkpoint_sha256'] if parent else None
            result, history, audit = audit_run(run, family, seed, train, canonical, reference, head_sha)
            selected.append(result); epochs.extend(history); audits.append(audit)
    if not selected:
        raise ValueError('No completed audited results')
    stats, paired = aggregate(selected)
    pairs_summary = []
    for comparison in sorted({row['comparison'] for row in paired}):
        for name in METRICS:
            entries = [row['delta'] for row in paired if row['comparison'] == comparison and row['metric'] == name]
            pairs_summary.append({'comparison': comparison, 'metric': name, **describe(entries)})
    distribution = {family: {str(epoch): sum(row['selected_epoch'] == epoch for row in selected if row['family'] == family)
                             for epoch in sorted({row['selected_epoch'] for row in selected if row['family'] == family})}
                    for family in FAMILIES}
    result = {'schema': 'mycarrier-phase8-seed-stability-v1', 'dataset_lock_sha256': LOCK,
              'complete_three_seed_comparison': not missing and set(seeds) == {42, 43, 44},
              'selected_runs': len(selected), 'seeds_requested': list(seeds), 'missing': missing,
              'validation_images': 282, 'gallery_images': 64, 'known_queries': 158, 'unknown_queries': 60,
              'selection': SELECTION, 'sample_sd_definition': 'sqrt(sum((x-mean)^2)/(n-1)); null for n=1',
              'best_epoch_distribution': distribution, 'phase7_preservation': preservation,
              'all_epochs_finite_full_train_coverage': True, 'all_epoch_checkpoints_present_sha_recorded': True,
              'selected_checkpoint_sha_verified_against_completion': True,
              'restored_full_validation_vectors_reproduce_saved_selected_predictions': True,
              'source_image_reads': 0, 'test_inference': False, 'physical_evaluation_inference': False,
              'interpretation': 'Validation-selected, coupled Head warm-start repeats; three seeds do not establish statistical significance or physical/airport generalization'}
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'selected-by-seed.csv', selected)
    write_csv(output / 'epoch-metrics.csv', epochs)
    write_csv(output / 'family-statistics.csv', stats)
    write_csv(output / 'paired-seed-deltas.csv', paired)
    write_csv(output / 'paired-delta-statistics.csv', pairs_summary)
    write_json(output / 'run-audits.json', audits)
    write_json(output / 'summary.json', result)
    plot_epochs(epochs, output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase7-runs', type=Path, required=True)
    parser.add_argument('--phase8-runs', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--allow-partial', action='store_true', help='Diagnostic output only; never a complete seed comparison')
    args = parser.parse_args(argv)
    result = summarize(args.phase7_runs.resolve(), args.phase8_runs.resolve(), args.source_root.resolve(),
                       args.output.resolve(), seeds=tuple(args.seeds), allow_partial=args.allow_partial)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
