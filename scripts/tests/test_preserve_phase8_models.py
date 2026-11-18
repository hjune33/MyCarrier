"""Synthetic model-package tests: real ZIP, SHA/CRC, no research model inference."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / 'preserve_phase8_models.py'
spec = importlib.util.spec_from_file_location('preserve_phase8_models', SCRIPT)
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def canonical_rows():
    rows = []
    for i in range(282):
        if i < 64:
            role, label = 'gallery', f'C{i:03}'
        elif i < 222:
            role, label = 'query_known', f'C{(i - 64) % 64:03}'
        else:
            role, label = 'query_unknown', f'U{i:03}'
        rows.append(dict(partition='validation', role=role, source_label=label,
                         relative_path=f'{label}/session01/{i}.png', raw_sha256=f'{i:064x}',
                         pixel_sha256=f'{i + 1000:064x}', view_group=f'view-{i}'))
    return rows


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(package, 'ROOT', tmp_path)
    rows = canonical_rows()
    calls = []
    def dataset(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(rows_for=lambda partition: rows if partition == 'validation' else pytest.fail('only Validation metadata'))
    monkeypatch.setattr(package, 'load_v2_dataset', dataset)
    for name in package.MODEL_SOURCE:
        path = tmp_path / 'dinov2-carrier-baseline' / name
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text('# synthetic source\n')
    for name in package.SCRIPT_SOURCE:
        path = tmp_path / 'scripts' / name
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text('# synthetic helper\n')
    code = {name: package.sha256_file(tmp_path / 'dinov2-carrier-baseline' / name) for name in package.CORE}
    meta = tmp_path / 'experiments/phase8-local-2026-11-18'; meta.mkdir(parents=True)
    base = tmp_path / 'checkpoints' / package.BASE_ARCHIVE; base.parent.mkdir()
    with zipfile.ZipFile(base, 'w') as z: z.writestr('synthetic-dependency.txt', 'not a research model')
    monkeypatch.setattr(package, 'BASE_ARCHIVE_SHA', package.sha256_file(base))
    runs = tmp_path / 'carrier-runs/phase8-local-2026-11-18'
    entries = []; parents = {}; runs_by_pair = {}
    for family, mode in [('head', 'head_only'), ('last2', 'last2'), ('lora', 'lora')]:
        for seed in (42, 43, 44):
            run = (tmp_path / 'carrier-runs/phase7-local-2026-11-18' / f'{family}-v1'
                   if seed == 42 else runs / f'{family}-seed{seed}-v1')
            run.mkdir(parents=True)
            config = dict(mode=mode, seed=seed, lock_sha256=package.LOCK,
                          test_inference=False, physical_evaluation_inference=False, augmentation=False,
                          initial_head_sha256=None if family == 'head' else parents[seed],
                          code_sha256=code,
                          model=dict(revision=package.REVISION, weights_sha256=package.WEIGHTS,
                                     config_sha256=package.BASE_CONFIG_SHA))
            checkpoint = run / 'epoch-001.pt'
            payload = dict(schema='mycarrier-image-training-v1', pins=config, epoch=1,
                           configuration={'mode': 'cached_head_only' if family == 'head' else mode},
                           trainable={'synthetic.weight': torch.ones(2)},
                           optimizer={'state': {0: {'step': torch.tensor(1.), 'exp_avg': torch.zeros(2),
                                                    'exp_avg_sq': torch.ones(2)}},
                                      'param_groups': [{'params': [0]}]},
                           rng={'torch': torch.get_rng_state(), 'python': ('synthetic',),
                                'numpy': ('synthetic',), **({'mps': torch.zeros(8, dtype=torch.uint8)} if family != 'head' else {})})
            torch.save(payload, checkpoint)
            digest = package.sha256_file(checkpoint)
            if family == 'head': parents[seed] = digest
            done = dict(best_checkpoint=checkpoint.name, best_checkpoint_sha256=digest,
                        test_inference=False, physical_evaluation_inference=False,
                        frozen_unchanged=True, checkpoint_output_equal=True, unique_train_images_seen=1254)
            write_json(run / 'config.json', config); write_json(run / 'completed.json', done)
            write_json(run / 'history.json', {'synthetic': 'history'})
            write_json(run / 'trainable.json', {'parameters': 2})
            (run / 'restored-validation.npz').write_bytes(f'synthetic vectors {mode}{seed}'.encode())
            for name, content in [('metrics.json', '{}'), ('predictions.csv', 'synthetic\n'), ('threshold_sweep.csv', 'synthetic\n')]:
                path = run / 'selected-validation' / name; path.parent.mkdir(exist_ok=True); path.write_text(content)
            # Unrequested source-image extensions must never enter the package.
            (run / 'selected-validation/unrequested.jpg').write_bytes(b'not included')
            vector_sha = package.sha256_file(run / 'restored-validation.npz')
            replay = dict(fresh_model_restoration_verified=True, fixed_threshold_metrics_equal=True,
                          checkpoint_sha256=digest, dataset_lock_sha256=package.LOCK,
                          base_artifact=config['model'], validation_images=282, optimizer_steps=0,
                          test_inference=False, physical_evaluation_inference=False,
                          comparison=dict(query_count=218, metadata_exact=True,
                                          score_absolute_tolerance=2e-5, maximum_absolute_score_error=0.),
                          validation_vectors=dict(sha256=vector_sha, images=282))
            write_json(meta / f'{family}-seed{seed}-fresh-restoration.json', replay)
            entries.append(dict(name=f'{mode}-seed{seed}', family=mode, seed=seed,
                                run_dir=str(run), vectors_path=str(run / 'restored-validation.npz'),
                                vectors_sha256=vector_sha, checkpoint_sha256=digest))
            runs_by_pair[(mode, seed)] = run
    # Valid small dependency ZIP with the exact seed42 model/vector records.
    base_files = []
    for (mode, seed), run in runs_by_pair.items():
        if seed == 42:
            base_files += [run / name for name in ('epoch-001.pt', 'restored-validation.npz', 'config.json', 'completed.json')]
    base_inventory = {str(path.relative_to(tmp_path)): dict(bytes=path.stat().st_size, sha256=package.sha256_file(path)) for path in base_files}
    with zipfile.ZipFile(base, 'w') as z:
        for path in base_files: z.write(path, str(path.relative_to(tmp_path)))
        z.writestr('MODEL_ARTIFACT_MANIFEST.json', json.dumps(base_inventory))
    monkeypatch.setattr(package, 'BASE_ARCHIVE_SHA', package.sha256_file(base))
    from phase8_select_candidate import FAMILY_RULE, REPRESENTATIVE_RULE
    prereg = dict(registered_before_new_seed_training=True, lock_sha256=package.LOCK,
                  main_validation=dict(images=282, gallery_identities=64, gallery_photos=64,
                                       known_queries=158, unknown_queries=60), repeat_seeds=[43, 44],
                  operating_points=[.05, .10], family_selection=FAMILY_RULE,
                  representative_seed=REPRESENTATIVE_RULE,
                  protected=dict(physical_carriers=5, unmapped_physical_slots=3,
                                 Phase5_Test='no inference or selection',
                                 v2_Test='no image reads, inference or selection in Phase8'),
                  resource_limits={'paid_GPU': False})
    write_json(meta / 'pre-registered-protocol.json', prereg)
    prereg_sha = package.sha256_file(meta / 'pre-registered-protocol.json')
    write_json(meta / 'preregistration-sha256.json', dict(sha256=prereg_sha, not_changed_after_training_started=True))
    manifest = {'schema': 'phase8-open-set-input-v1', 'models': entries}
    write_json(meta / 'input-manifest-all9.json', manifest)
    manifest_sha = package.sha256_file(meta / 'input-manifest-all9.json')
    analysis = meta / 'open-set-all9-v1'
    overlays = {mode: package.gallery_protocol(rows, mode) for mode in ('locked_single', 'reduced_single', 'reduced_mean2')}
    write_json(analysis / 'gallery-overlays.json', overlays)
    analysis_names = ['scripts/phase8_open_set.py', 'dinov2-carrier-baseline/retrieval_metrics.py', 'dinov2-carrier-baseline/v2_data.py']
    analysis_pins = {name: package.sha256_file(tmp_path / name) for name in analysis_names}
    write_json(analysis / 'analysis-context.json', dict(dataset_lock_sha256=package.LOCK, test_used=False,
                                                      original_media_reads=0, model_inference_calls=0, code_sha256=analysis_pins))
    write_json(analysis / 'analysis-input-manifest.json', dict(manifest=manifest, manifest_sha256=manifest_sha,
                                                             dataset_lock_sha256=package.LOCK))
    write_json(analysis / 'analysis-policy.json', {'synthetic': True})
    points = [dict(fpir_limit=limit, method='score_and_margin', score_threshold=.6, margin_threshold=.1,
                   known_query_count=158, unknown_query_count=60, fnir=.5, fpir=limit) for limit in (.05, .10)]
    records = []
    for entry in entries:
        for mode, overlay in overlays.items():
            for point in points:
                records.append(dict(model=entry['name'], family=entry['family'], seed=entry['seed'],
                                    gallery_protocol=mode, cohort_id=overlay['cohort_id'], **point))
    for name in ('model-comparison.csv', 'constrained-operating-points.csv', 'oof-operating-points.csv'):
        write_csv(analysis / name, records)
    selected = entries[0]
    run = Path(selected['run_dir'])
    selection_names = analysis_names + ['scripts/phase8_select_candidate.py', 'scripts/phase8_stability.py',
        'dinov2-carrier-baseline/local_finetuning.py', 'dinov2-carrier-baseline/image_training.py', 'dinov2-carrier-baseline/head_training.py']
    selection_pins = {name: package.sha256_file(tmp_path / name) for name in selection_names}
    candidate = dict(schema='mycarrier-phase8-development-candidate-lock-v1', status='DEVELOPMENT_ONLY',
                     production_recommended=False, test_used=False, physical_evaluation_used=False,
                     all_nine_runs_completed_and_audited=True, dataset_lock_sha256=package.LOCK,
                     preregistered_protocol_sha256=prereg_sha, input_manifest_sha256=manifest_sha,
                     validation_rows=rows, gallery_overlay=overlays['locked_single'], code_sha256=selection_pins,
                     selected_model=dict(family=selected['family'], seed=selected['seed'], name=selected['name'],
                                         checkpoint_sha256=selected['checkpoint_sha256'], checkpoint_name='epoch-001.pt',
                                         checkpoint_path=str(run / 'epoch-001.pt'), training_pins=json.loads((run / 'config.json').read_text()),
                                         operating_points=points), locked_rejection_parameters=points)
    write_json(meta / 'development-candidate-lock.json', candidate)
    stability = meta / 'stability-v1'
    write_json(stability / 'summary.json', dict(dataset_lock_sha256=package.LOCK,
                    complete_three_seed_comparison=True, selected_runs=9, test_inference=False))
    for name in ('selected-by-seed.csv', 'family-statistics.csv', 'epoch-metrics.csv',
                 'paired-seed-deltas.csv', 'paired-delta-statistics.csv'):
        write_csv(stability / name, [{'synthetic': 'analysis'}])
    write_json(stability / 'run-audits.json', {'synthetic': 'audits'})
    return SimpleNamespace(root=tmp_path, runs=runs, meta=meta, by_pair=runs_by_pair,
                           calls=calls, archive=tmp_path / 'archives/models.zip', receipt=meta / 'model-preservation.json')


def test_relative_package_six_models_optimizer_rng_metadata_and_actual_zip_readback(synthetic):
    s = synthetic
    package.package_models(s.runs.relative_to(s.root), s.archive.relative_to(s.root), s.receipt.relative_to(s.root))
    receipt = json.loads(s.receipt.read_text())
    assert len(receipt['selected_repeat_models']) == 6
    assert receipt['full_optimizer_and_rng_payloads_verified'] is True
    assert receipt['development_metadata_required_and_included'] is True
    assert receipt['external_backup_verified'] is False and receipt['raw_images_included'] is False
    assert receipt['sha256'] == package.sha256_file(s.archive)
    with zipfile.ZipFile(s.archive) as z:
        assert z.testzip() is None
        inventory = json.loads(z.read('MODEL_ARTIFACT_MANIFEST.json'))
        assert not any(name.endswith('.jpg') for name in z.namelist())
        for name, entry in inventory.items():
            value = z.read(name)
            assert len(value) == entry['bytes']
            import hashlib
            assert hashlib.sha256(value).hexdigest() == entry['sha256']
        for mode in ('head', 'last2', 'lora'):
            for seed in (43, 44):
                assert f'carrier-runs/phase8-local-2026-11-18/{mode}-seed{seed}-v1/epoch-001.pt' in inventory
        for name in ('development-candidate-lock.json', 'pre-registered-protocol.json', 'input-manifest-all9.json'):
            assert f'experiments/phase8-local-2026-11-18/{name}' in inventory
        assert 'dinov2-carrier-baseline/requirements-phase8.txt' in inventory
        assert 'scripts/summarize_phase7.py' in inventory
    assert s.calls[0]['verify_images'] is False  # No Test/source-image reads.
    dependency = s.meta / 'model-package-dependencies.json'
    original = dependency.read_bytes()
    package.package_models(s.runs, s.archive.with_name('second.zip'), s.receipt.with_name('second-receipt.json'))
    assert dependency.read_bytes() == original


@pytest.mark.parametrize('change', ['checkpoint_sha', 'config_protected', 'done_protected',
                                    'replay_sha', 'replay_lock', 'optimizer_missing'])
def test_rejects_wrong_sha_protected_flags_or_incomplete_payload_before_archive(synthetic, change):
    s = synthetic; run = s.by_pair[('head_only', 43)]
    if change == 'checkpoint_sha':
        path = run / 'completed.json'; value = json.loads(path.read_text()); value['best_checkpoint_sha256'] = '0' * 64
    elif change == 'config_protected':
        path = run / 'config.json'; value = json.loads(path.read_text()); value['physical_evaluation_inference'] = True
    elif change == 'done_protected':
        path = run / 'completed.json'; value = json.loads(path.read_text()); value['physical_evaluation_inference'] = True
    elif change in {'replay_sha', 'replay_lock'}:
        path = s.meta / 'head-seed43-fresh-restoration.json'; value = json.loads(path.read_text())
        value['checkpoint_sha256' if change == 'replay_sha' else 'dataset_lock_sha256'] = '0' * 64
    else:
        checkpoint = run / 'epoch-001.pt'; payload = torch.load(checkpoint, weights_only=True)
        payload['optimizer']['state'] = {}; torch.save(payload, checkpoint)
        path = run / 'completed.json'; value = json.loads(path.read_text()); value['best_checkpoint_sha256'] = package.sha256_file(checkpoint)
    write_json(path, value)
    with pytest.raises(ValueError):
        package.package_models(s.runs, s.archive, s.receipt)
    assert not s.archive.exists() and not s.receipt.exists() and not (s.meta / 'model-package-dependencies.json').exists()


def test_rejects_missing_policy_and_mismatched_locked_rejection_threshold(synthetic):
    s = synthetic
    path = s.meta / 'open-set-all9-v1/analysis-context.json'; original = path.read_bytes(); path.unlink()
    with pytest.raises(ValueError, match='Missing'):
        package.package_models(s.runs, s.archive, s.receipt)
    path.write_bytes(original)
    lock = s.meta / 'development-candidate-lock.json'; value = json.loads(lock.read_text())
    # Both locked copies are consistently wrong, so the analysis CSV must catch it.
    value['locked_rejection_parameters'][0]['margin_threshold'] = .2
    value['selected_model']['operating_points'][0]['margin_threshold'] = .2
    write_json(lock, value)
    with pytest.raises(ValueError, match='analysis CSV'):
        package.package_models(s.runs, s.archive, s.receipt)
    assert not s.archive.exists()


def test_rejects_root_escape_and_symlink_input_without_copying(synthetic, tmp_path):
    s = synthetic
    with pytest.raises(ValueError, match='repository-local'):
        package.package_models(s.root.parent / 'not-root', s.archive, s.receipt)
    checkpoint = s.by_pair[('head_only', 43)] / 'epoch-001.pt'
    original = checkpoint.read_bytes(); other = s.root / 'duplicate.pt'; other.write_bytes(original)
    checkpoint.unlink(); checkpoint.symlink_to(other)
    with pytest.raises(ValueError, match='Symlink'):
        package.package_models(s.runs, s.archive, s.receipt)
    assert other.read_bytes() == original and not s.archive.exists()


def test_existing_archive_never_overwritten(synthetic):
    s = synthetic; s.archive.parent.mkdir(); s.archive.write_bytes(b'prior artifact')
    with pytest.raises(FileExistsError):
        package.package_models(s.runs, s.archive, s.receipt)
    assert s.archive.read_bytes() == b'prior artifact' and not s.receipt.exists()


def test_seed42_input_must_be_available_in_the_pinned_base_archive(synthetic):
    s = synthetic
    vector = s.by_pair[('head_only', 42)] / 'restored-validation.npz'
    vector.write_bytes(b'new vector not in the base bundle')
    manifest_path = s.meta / 'input-manifest-all9.json'
    manifest = json.loads(manifest_path.read_text())
    entry = next(e for e in manifest['models'] if e['family'] == 'head_only' and e['seed'] == 42)
    entry['vectors_sha256'] = package.sha256_file(vector)
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match='Phase7 archive dependency'):
        package.package_models(s.runs, s.archive, s.receipt)
    assert not s.archive.exists()
