"""Synthetic seed/epoch audit tests; never source media or pretrained models."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'phase8_stability.py'
spec = importlib.util.spec_from_file_location('phase8_stability', SCRIPT)
stability = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = stability
spec.loader.exec_module(stability)


def metrics(top1=128 / 158, map_value=.87, threshold=.5):
    # Known: 110 correct accepts, 10 wrong accepts, 38 rejections.
    # Unknown: 12 accepts, 48 rejections. Wrong known is both FP and FN.
    return dict(top1=top1, mAP=map_value, f1=220 / (220 + 22 + 48), fpir=.2,
                fnir=48 / 158, threshold=threshold, precision=110 / 132,
                recall=110 / 158, accuracy=158 / 218, query_count=218,
                known_query_count=158, unknown_query_count=60,
                known_correct_accepted=110, known_misidentified=10,
                known_rejected=38, unknown_accepted=12, unknown_rejected=48,
                tp=110, fp=22, fn=48, tn=48)


def reference():
    return dict(model={'weights_sha256': 'a' * 64}, preprocessing={'fixed': True},
                versions={'torch': 'fixed'}, code_sha256={'runner': 'b' * 64})


def config(family='last2', seed=43, head_sha='c' * 64):
    epochs, rate = stability.BUDGETS[family]
    return dict(lock_sha256=stability.LOCK, mode=family, seed=seed, epochs=epochs,
                learning_rate=rate, p=4, k=2, loss='supcon', temperature=.07,
                weight_decay=1e-4, augmentation=False, test_inference=False,
                physical_evaluation_inference=False, train_images=1254, train_ids=254,
                validation_images=282, validation_known_queries=158,
                validation_unknown_queries=60, selection=stability.SELECTION,
                initial_head_sha256=None if family == 'head_only' else head_sha,
                **reference())


def test_sample_sd_uses_n_minus_one_and_one_seed_stays_unknown():
    result = stability.describe([1, 2, 3])
    assert result == dict(n=3, mean=2., sample_sd=1., min=1., max=3., range=2.)
    assert stability.describe([2])['sample_sd'] is None
    for values in ([], [np.nan], [np.inf]):
        with pytest.raises(ValueError):
            stability.describe(values)


def test_metrics_wrong_known_counts_as_both_fp_and_fn():
    stability.validate_metrics(metrics())
    bad = metrics(); bad['fp'] = 12
    with pytest.raises(ValueError, match='Independent'):
        stability.validate_metrics(bad)


@pytest.mark.parametrize('field,value', [('fpir', .3), ('top1', .81),
                                         ('query_count', 219), ('fn', -1),
                                         ('threshold', np.nan), ('mAP', .5)])
def test_metrics_rejects_population_nan_or_inconsistent_values(field, value):
    bad = metrics(); bad[field] = value
    with pytest.raises(ValueError):
        stability.validate_metrics(bad)


def test_selection_uses_predeclared_map_then_accuracy_then_epoch():
    a = dict(epoch=1, metrics=metrics())
    b = dict(epoch=2, metrics=metrics())
    c = dict(epoch=3, metrics=metrics(top1=130 / 158))
    assert max([a, b], key=stability.selection_key)['epoch'] == 1
    assert max([a, b, c], key=stability.selection_key)['epoch'] == 3
    c['metrics']['mAP'] = .86
    assert max([a, b, c], key=stability.selection_key)['epoch'] == 1


def test_config_binds_seed_budget_parent_and_protected_flags():
    original = config()
    stability.validate_config(original, reference(), 'last2', 43, 'c' * 64)
    for field, value in [('seed', 44), ('learning_rate', 1e-4),
                         ('initial_head_sha256', 'd' * 64), ('test_inference', True),
                         ('physical_evaluation_inference', 0), ('augmentation', True),
                         ('preprocessing', {'fixed': False})]:
        bad = copy.deepcopy(original); bad[field] = value
        with pytest.raises(ValueError):
            stability.validate_config(bad, reference(), 'last2', 43, 'c' * 64)


def history_fixture(monkeypatch):
    monkeypatch.setattr(stability, 'cover_batches', lambda rows, epoch, seed, p: [[0, 1], [2, 3]])
    rows = [{'partition': 'train'}] * 4
    history = [dict(epoch=epoch, loss=.1 / epoch, training_seconds=.5,
                    unique_train_images=4, metrics=metrics(map_value=value))
               for epoch, value in enumerate([.84, .88, .87], 1)]
    completion = dict(best_checkpoint='epoch-002.pt', metrics=copy.deepcopy(history[1]['metrics']),
                      epochs=3, optimizer_updates=6, unique_train_images_seen=4,
                      frozen_unchanged=True, checkpoint_output_equal=True,
                      test_inference=False, physical_evaluation_inference=False)
    return rows, history, completion


def test_complete_epoch_history_quantifies_final_regression(monkeypatch):
    rows, history, completion = history_fixture(monkeypatch)
    audit = stability.audit_history(history, completion, 3, rows, 43)
    assert audit['selected_epoch'] == 2
    assert audit['optimizer_steps_verified'] == 6
    assert audit['training_seconds'] == 1.5
    assert audit['best_mAP_minus_final_mAP'] == pytest.approx(.01)
    assert audit['final_minus_selected_mAP'] == pytest.approx(-.01)


@pytest.mark.parametrize('change', ['order', 'coverage', 'loss_nan', 'wrong_selected',
                                   'updates', 'frozen_change', 'test_used'])
def test_history_rejects_incomplete_or_unsafe_actual_training(monkeypatch, change):
    rows, history, completion = history_fixture(monkeypatch)
    if change == 'order': history.reverse()
    elif change == 'coverage': history[0]['unique_train_images'] = 3
    elif change == 'loss_nan': history[0]['loss'] = float('nan')
    elif change == 'wrong_selected': completion['best_checkpoint'] = 'epoch-003.pt'
    elif change == 'updates': completion['optimizer_updates'] = 5
    elif change == 'frozen_change': completion['frozen_unchanged'] = False
    else: completion['test_inference'] = True
    with pytest.raises(ValueError):
        stability.audit_history(history, completion, 3, rows, 43)


def test_family_stats_and_paired_seed_deltas_do_not_conflate_metric_directions():
    selected = []
    for seed, offset in [(42, 0.), (43, .01), (44, -.01)]:
        for family, shift in [('head_only', 0.), ('lora', .01), ('last2', .05)]:
            selected.append(dict(family=family, seed=seed,
                                 top1=.8 + offset + shift, mAP=.85 + offset + shift,
                                 f1=.7 + offset + shift, fpir=.4 - shift, fnir=.3 - shift))
    stats, paired = stability.aggregate(selected)
    row = next(r for r in stats if r['family'] == 'last2' and r['metric'] == 'top1')
    assert row['n'] == 3 and row['mean'] == pytest.approx(.85)
    assert row['sample_sd'] == pytest.approx(.01)
    gains = [r for r in paired if r['metric'] == 'top1' and r['comparison'] == 'last2_minus_head_only']
    assert len(gains) == 3 and all(r['delta'] == pytest.approx(.05) for r in gains)
    assert all(r['beneficial_direction'] == 'negative' for r in paired if r['metric'] == 'fpir')
    with pytest.raises(ValueError, match='Duplicate'):
        stability.aggregate(selected + [selected[0]])


def test_manifest_integrity_is_read_only_and_rejects_mutation(tmp_path, monkeypatch):
    monkeypatch.setattr(stability, 'ROOT', tmp_path)
    path = tmp_path / 'carrier-runs/phase7-local-2026-11-18/head-v1/config.json'
    path.parent.mkdir(parents=True); path.write_text('original')
    manifest = tmp_path / 'manifest.json'
    name = str(path.relative_to(tmp_path))
    manifest.write_text(json.dumps({name: dict(bytes=path.stat().st_size, sha256=stability.sha256_file(path))}))
    result = stability.audit_manifest(manifest)
    assert result['verified_files'] == 1 and result['source_image_reads'] == 0
    assert path.read_text() == 'original'
    path.write_text('tampered')
    with pytest.raises(ValueError, match='changed'):
        stability.audit_manifest(manifest)
    manifest.write_text(json.dumps({'../escape': dict(bytes=0, sha256='a' * 64)}))
    with pytest.raises(ValueError, match='path'):
        stability.audit_manifest(manifest)
