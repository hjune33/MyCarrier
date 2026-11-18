"""Preserve six repeat models and the locked development rejection protocol.

The verified Phase 7 bundle supplies the base/cache and seed42 models. Restoring
v2 loader evidence also requires the matching Git checkout. No source media or
credentials are added, and a local package is never called an external backup.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import zipfile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dinov2-carrier-baseline'))
sys.path.insert(0, str(ROOT / 'scripts'))
from local_finetuning import LOCK, REVISION, WEIGHTS, write_json
from v2_data import load_v2_dataset, sha256_file
from phase8_backup import inspect_archive
from phase8_open_set import gallery_protocol
from phase8_select_candidate import validate_manifest, validate_prereg

BASE_ARCHIVE = 'mycarrier-phase7-local-20261118-selected-v1.zip'
BASE_ARCHIVE_SHA = '014d1d00cb71a4af6e97bc8343ad4227a63d97037df72b8446036349afeb3360'
BASE_CONFIG_SHA = 'f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70'
CORE = ('image_training.py', 'local_finetuning.py', 'head_training.py', 'retrieval_metrics.py')
MODEL_SOURCE = (*CORE, 'v2_data.py', 'dinov2_features.py', 'requirements-phase7.txt', 'requirements-phase8.txt')
SCRIPT_SOURCE = ('verify_phase7_checkpoint.py', 'phase8_backup.py', 'phase8_open_set.py',
                 'phase8_stability.py', 'phase8_select_candidate.py', 'run_phase8_training.py',
                 'summarize_phase7.py', 'preserve_phase8_models.py')


def safe_file(path: Path) -> Path:
    """Keep inventory members below ROOT and reject symlinks at every level."""
    path = Path(path).absolute()
    root = ROOT.resolve()
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError('Package inventory must stay inside repository ROOT') from exc
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError('Symlink cannot be a model package input')
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError(f'Missing or unsafe package input: {relative}')
    return path.resolve()


def read_json(path: Path) -> dict:
    path = safe_file(path)
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError('Package JSON input must be an object')
    return value


def validate_payload(checkpoint: Path, config: dict, epoch: int) -> None:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (payload.get('schema') != 'mycarrier-image-training-v1' or payload.get('pins') != config
            or type(payload.get('epoch')) is not int or payload['epoch'] != epoch):
        raise ValueError('Selected checkpoint payload identity differs')
    expected_mode = 'cached_head_only' if config['mode'] == 'head_only' else config['mode']
    if payload.get('configuration', {}).get('mode') != expected_mode:
        raise ValueError('Selected checkpoint configuration mode differs')
    trainable = payload.get('trainable')
    optimizer = payload.get('optimizer', {})
    rng = payload.get('rng', {})
    if (not isinstance(trainable, dict) or not trainable
            or not isinstance(optimizer, dict) or not optimizer.get('state')
            or not optimizer.get('param_groups')
            or not {'torch', 'python', 'numpy'} <= set(rng)
            or (config['mode'] != 'head_only' and 'mps' not in rng)):
        raise ValueError('Full trainable/optimizer/RNG state is required')
    if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all()
           for value in trainable.values()):
        raise ValueError('Invalid selected trainable tensor')
    for state in optimizer['state'].values():
        if not isinstance(state, dict):
            raise ValueError('Invalid optimizer state')
        if any(isinstance(value, torch.Tensor) and value.is_floating_point()
               and not torch.isfinite(value).all() for value in state.values()):
            raise ValueError('Non-finite optimizer state')


def validate_run(run: Path, family: str, mode: str, seed: int, head_sha: str | None, meta: Path):
    config = read_json(run / 'config.json')
    done = read_json(run / 'completed.json')
    if (config.get('mode') != mode or type(config.get('seed')) is not int or config['seed'] != seed
            or config.get('lock_sha256') != LOCK
            or any(config.get(key) is not False for key in ('test_inference', 'physical_evaluation_inference', 'augmentation'))
            or any(done.get(key) is not False for key in ('test_inference', 'physical_evaluation_inference'))
            or done.get('frozen_unchanged') is not True or done.get('checkpoint_output_equal') is not True
            or done.get('unique_train_images_seen') != 1254):
        raise ValueError('Repeat model identity or evaluation protection differs')
    model = config.get('model', {})
    if (model.get('revision') != REVISION or model.get('weights_sha256') != WEIGHTS
            or model.get('config_sha256') != BASE_CONFIG_SHA):
        raise ValueError('Official base identity differs')
    if config.get('initial_head_sha256') != head_sha:
        raise ValueError('Repeat model does not use its corresponding seed Head')
    code = config.get('code_sha256', {})
    if set(code) != set(CORE) or any(sha256_file(safe_file(ROOT / 'dinov2-carrier-baseline' / name)) != code[name]
                                    for name in CORE):
        raise ValueError('Exact training code SHA differs')
    name = done.get('best_checkpoint')
    if not isinstance(name, str) or Path(name).name != name or not name.startswith('epoch-') or not name.endswith('.pt'):
        raise ValueError('Unsafe selected checkpoint name')
    try:
        epoch = int(name.removeprefix('epoch-').removesuffix('.pt'))
    except ValueError as exc:
        raise ValueError('Invalid selected checkpoint epoch') from exc
    checkpoint = safe_file(run / name)
    if sha256_file(checkpoint) != done.get('best_checkpoint_sha256'):
        raise ValueError('Selected model SHA differs')
    validate_payload(checkpoint, config, epoch)
    replay = safe_file(meta / f'{family}-seed{seed}-fresh-restoration.json')
    verified = read_json(replay)
    comparison = verified.get('comparison', {})
    tolerance = comparison.get('score_absolute_tolerance')
    error = comparison.get('maximum_absolute_score_error')
    if (verified.get('fresh_model_restoration_verified') is not True
            or verified.get('fixed_threshold_metrics_equal') is not True
            or verified.get('checkpoint_sha256') != done['best_checkpoint_sha256']
            or verified.get('dataset_lock_sha256') != LOCK or verified.get('base_artifact') != model
            or verified.get('validation_images') != 282 or verified.get('optimizer_steps') != 0
            or verified.get('test_inference') is not False or verified.get('physical_evaluation_inference') is not False
            or comparison.get('query_count') != 218 or comparison.get('metadata_exact') is not True
            or not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or not 0 <= tolerance <= 2e-5
            or not isinstance(error, (int, float)) or not math.isfinite(error) or not 0 <= error <= tolerance):
        raise ValueError('Selected model fresh restoration is unverified or unbound')
    vector_path = safe_file(run / 'restored-validation.npz')
    vector_report = verified.get('validation_vectors', {})
    if vector_report.get('sha256') != sha256_file(vector_path) or vector_report.get('images') != 282:
        raise ValueError('Restored Validation vector SHA differs from fresh replay')
    files = [checkpoint, safe_file(run / 'config.json'), safe_file(run / 'completed.json'),
             safe_file(run / 'history.json'), safe_file(run / 'trainable.json'), vector_path, replay]
    files += [safe_file(run / 'selected-validation' / name)
              for name in ('metrics.json', 'predictions.csv', 'threshold_sweep.csv')]
    summary = {'family': mode, 'seed': seed, 'checkpoint': str(checkpoint.relative_to(ROOT.resolve())),
               'sha256': done['best_checkpoint_sha256']}
    return files, summary


def development_metadata(meta: Path, runs: Path, summaries: list[dict], base_inventory: dict):
    """Bind the rejection rules, Gallery overlays, and all nine input models."""
    prereg_path = safe_file(meta / 'pre-registered-protocol.json')
    prereg = read_json(prereg_path); validate_prereg(prereg)
    prereg_pin = read_json(meta / 'preregistration-sha256.json')
    if prereg_pin.get('sha256') != sha256_file(prereg_path) or prereg_pin.get('not_changed_after_training_started') is not True:
        raise ValueError('Pre-training registration SHA differs')
    manifest_path = safe_file(meta / 'input-manifest-all9.json')
    manifest = read_json(manifest_path)
    entries = validate_manifest(manifest)
    summary_sha = {(row['family'], row['seed']): row['sha256'] for row in summaries}
    known = {}
    for entry in entries:
        family, seed = entry['family'], entry['seed']
        prefix = 'head' if family == 'head_only' else family
        expected_run = (ROOT / 'carrier-runs/phase7-local-2026-11-18' / f'{prefix}-v1'
                        if seed == 42 else runs / f'{prefix}-seed{seed}-v1')
        if Path(entry['run_dir']).resolve() != expected_run.resolve():
            raise ValueError('All-nine manifest run identity differs')
        done = read_json(expected_run / 'completed.json')
        vector = safe_file(expected_run / 'restored-validation.npz')
        if (entry['checkpoint_sha256'] != done['best_checkpoint_sha256']
                or entry['vectors_sha256'] != sha256_file(vector)
                or ((family, seed) in summary_sha and entry['checkpoint_sha256'] != summary_sha[(family, seed)])):
            raise ValueError('All-nine manifest model/vector SHA differs')
        if seed == 42:
            for source in (expected_run / done['best_checkpoint'], vector,
                           expected_run / 'config.json', expected_run / 'completed.json'):
                source = safe_file(source)
                key = str(source.relative_to(ROOT.resolve()))
                previous = base_inventory.get(key, {})
                if previous.get('sha256') != sha256_file(source) or previous.get('bytes') != source.stat().st_size:
                    raise ValueError('Seed42 model/vector metadata differs from the Phase7 archive dependency')
        known[(family, seed)] = (entry, expected_run, done)
    analysis = meta / 'open-set-all9-v1'
    input_copy = read_json(analysis / 'analysis-input-manifest.json')
    context = read_json(analysis / 'analysis-context.json')
    if (input_copy.get('manifest_sha256') != sha256_file(manifest_path) or input_copy.get('manifest') != manifest
            or input_copy.get('dataset_lock_sha256') != LOCK or context.get('dataset_lock_sha256') != LOCK
            or context.get('test_used') is not False or context.get('original_media_reads') != 0
            or context.get('model_inference_calls') != 0):
        raise ValueError('Open-set analysis is not bound to the nine protected Validation inputs')
    dataset = load_v2_dataset(ROOT / 'audits/2026-11-18/v2-finalization', ROOT / 'datasets/phase7-v2-source',
                              expected_lock_sha256=LOCK, repository_root=ROOT, verify_images=False)
    rows = dataset.rows_for('validation')
    if len(rows) != 282:
        raise ValueError('Wrong locked Validation population')
    overlays = read_json(analysis / 'gallery-overlays.json')
    expected_overlays = {mode: gallery_protocol(rows, mode) for mode in ('locked_single', 'reduced_single', 'reduced_mean2')}
    if overlays != expected_overlays:
        raise ValueError('Gallery overlay differs from the fixed metadata-derived protocol')
    candidate = read_json(meta / 'development-candidate-lock.json')
    selected = candidate.get('selected_model', {})
    pair = (selected.get('family'), selected.get('seed'))
    if pair not in known:
        raise ValueError('Development candidate is not one of the nine models')
    entry, expected_run, done = known[pair]
    if (candidate.get('schema') != 'mycarrier-phase8-development-candidate-lock-v1'
            or candidate.get('status') != 'DEVELOPMENT_ONLY' or candidate.get('production_recommended') is not False
            or candidate.get('test_used') is not False or candidate.get('physical_evaluation_used') is not False
            or candidate.get('all_nine_runs_completed_and_audited') is not True
            or candidate.get('dataset_lock_sha256') != LOCK
            or candidate.get('preregistered_protocol_sha256') != sha256_file(prereg_path)
            or candidate.get('input_manifest_sha256') != sha256_file(manifest_path)
            or candidate.get('validation_rows') != rows
            or candidate.get('gallery_overlay') != expected_overlays['locked_single']
            or selected.get('checkpoint_sha256') != entry['checkpoint_sha256']
            or selected.get('checkpoint_name') != done['best_checkpoint']
            or Path(selected.get('checkpoint_path', '')).resolve() != (expected_run / done['best_checkpoint']).resolve()
            or selected.get('training_pins') != read_json(expected_run / 'config.json')
            or selected.get('operating_points') != candidate.get('locked_rejection_parameters')):
        raise ValueError('Development candidate lock identity or rejection protocol differs')
    points = candidate['locked_rejection_parameters']
    if (not isinstance(points, list) or len(points) != 2 or {point.get('fpir_limit') for point in points} != {.05, .10}
            or any(point.get('method') != 'score_and_margin' for point in points)):
        raise ValueError('Candidate requires both protected score-and-margin operating points')
    files = [prereg_path, safe_file(meta / 'preregistration-sha256.json'), manifest_path,
             safe_file(meta / 'development-candidate-lock.json')]
    files += [safe_file(analysis / name) for name in ('gallery-overlays.json', 'analysis-context.json',
              'analysis-input-manifest.json', 'analysis-policy.json', 'model-comparison.csv',
              'constrained-operating-points.csv', 'oof-operating-points.csv')]
    expected_names = {entry['name'] for entry in entries}
    names_to_entries = {entry['name']: entry for entry in entries}
    for name in ('model-comparison.csv', 'constrained-operating-points.csv', 'oof-operating-points.csv'):
        with (analysis / name).open(newline='') as stream:
            records = list(csv.DictReader(stream))
        if {row.get('model') for row in records} != expected_names:
            raise ValueError('Analysis summary CSV does not cover all nine models')
        for row in records:
            source = names_to_entries[row['model']]
            protocol = expected_overlays.get(row.get('gallery_protocol'))
            if (row.get('family') != source['family'] or int(row.get('seed', '-1')) != source['seed']
                    or protocol is None or row.get('cohort_id') != protocol['cohort_id']):
                raise ValueError('Analysis summary CSV model/cohort identity differs')
        if name == 'constrained-operating-points.csv':
            for point in points:
                matching = [row for row in records if row['model'] == entry['name']
                            and row['gallery_protocol'] == 'locked_single'
                            and row['method'] == 'score_and_margin'
                            and float(row['fpir_limit']) == point['fpir_limit']]
                if len(matching) != 1:
                    raise ValueError('Candidate rejection point missing/repeated in analysis CSV')
                for key, value in point.items():
                    actual = matching[0].get(key)
                    if (actual is None or (isinstance(value, str) and actual != value)
                            or (isinstance(value, (int, float)) and
                                (isinstance(value, bool) or not math.isfinite(value) or float(actual) != value))
                            or not isinstance(value, (str, int, float))):
                        raise ValueError('Locked rejection point differs from the analysis CSV')
    stability = meta / 'stability-v1'
    stable = read_json(stability / 'summary.json')
    if (stable.get('dataset_lock_sha256') != LOCK or stable.get('complete_three_seed_comparison') is not True
            or stable.get('selected_runs') != 9 or stable.get('test_inference') is not False):
        raise ValueError('Complete protected seed stability analysis is required')
    files += [safe_file(stability / name) for name in ('summary.json', 'selected-by-seed.csv',
              'family-statistics.csv', 'epoch-metrics.csv', 'paired-seed-deltas.csv',
              'paired-delta-statistics.csv', 'run-audits.json')]
    analysis_code = {'scripts/phase8_open_set.py', 'dinov2-carrier-baseline/retrieval_metrics.py',
                     'dinov2-carrier-baseline/v2_data.py'}
    selection_code = analysis_code | {'scripts/phase8_select_candidate.py', 'scripts/phase8_stability.py',
        'dinov2-carrier-baseline/local_finetuning.py', 'dinov2-carrier-baseline/image_training.py',
        'dinov2-carrier-baseline/head_training.py'}
    if (not analysis_code <= set(context.get('code_sha256', {}))
            or not selection_code <= set(candidate.get('code_sha256', {}))):
        raise ValueError('Development analysis/selection source code pins are missing')
    for document in (context, candidate):
        for name, digest in document.get('code_sha256', {}).items():
            if sha256_file(safe_file(ROOT / name)) != digest:
                raise ValueError('Development analysis/selection code SHA differs')
    return files, {'candidate_lock_sha256': sha256_file(meta / 'development-candidate-lock.json'),
                   'input_manifest_sha256': sha256_file(manifest_path),
                   'preregistered_protocol_sha256': sha256_file(prereg_path)}


def package_models(runs, archive, receipt):
    root = ROOT.resolve()
    original_runs = Path(runs).absolute()
    runs = original_runs.resolve(); archive = Path(archive).resolve(); receipt = Path(receipt).resolve()
    if not runs.is_relative_to(root) or original_runs.is_symlink():
        raise ValueError('Repeat runs must be regular repository-local directories')
    if archive == receipt:
        raise ValueError('Archive and receipt must be distinct')
    if archive.exists() or receipt.exists():
        raise FileExistsError('Use a new archive and receipt')
    meta = root / 'experiments/phase8-local-2026-11-18'
    base = safe_file(root / 'checkpoints' / BASE_ARCHIVE)
    if sha256_file(base) != BASE_ARCHIVE_SHA:
        raise ValueError('Phase 7 base/seed42 archive dependency SHA differs')
    with zipfile.ZipFile(base) as dependency_archive:
        base_inventory = json.loads(dependency_archive.read('MODEL_ARTIFACT_MANIFEST.json'))
    if not isinstance(base_inventory, dict) or not base_inventory:
        raise ValueError('Phase7 archive dependency manifest is missing')
    selected, summaries, parents = [], [], {}
    for family, mode in [('head', 'head_only'), ('last2', 'last2'), ('lora', 'lora')]:
        for seed in (43, 44):
            run = runs / f'{family}-seed{seed}-v1'
            files, summary = validate_run(run, family, mode, seed, None if family == 'head' else parents[seed], meta)
            selected.extend(files); summaries.append(summary)
            if family == 'head':
                parents[seed] = summary['sha256']
    metadata_files, metadata_pins = development_metadata(meta, runs, summaries, base_inventory)
    selected.extend(metadata_files)
    for name in MODEL_SOURCE:
        selected.append(safe_file(root / 'dinov2-carrier-baseline' / name))
    for name in SCRIPT_SOURCE:
        selected.append(safe_file(root / 'scripts' / name))
    dependency = meta / 'model-package-dependencies.json'
    description = {'base_archive': BASE_ARCHIVE, 'base_archive_sha256': BASE_ARCHIVE_SHA,
                   'base_archive_bytes': base.stat().st_size, 'base_local_sha_verified': True,
                   'required_for': 'official DINOv2 base, frozen CLS cache, seed42 selected models',
                   'required_git_checkout': 'matching immutable v2 audits and external loader evidence, plus the recorded source version',
                   'new_models': summaries, 'dataset_lock_sha256': LOCK,
                   'raw_images_included': False, **metadata_pins}
    # The dependency record is written only after all prerequisite checks. An
    # identical pre-existing record may be reused after an archive I/O failure.
    if dependency.exists():
        if read_json(dependency) != description:
            raise ValueError('Existing dependency record differs; use a new package version')
    else:
        write_json(dependency, description)
    selected.append(safe_file(dependency))
    selected = [safe_file(path) for path in selected]
    if len(set(selected)) != len(selected):
        raise ValueError('Duplicate source member in model package')
    inventory = {str(path.relative_to(root)): {'bytes': path.stat().st_size, 'sha256': sha256_file(path)} for path in selected}
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as target:
        for path in selected:
            target.write(path, str(path.relative_to(root)))
        target.writestr('MODEL_ARTIFACT_MANIFEST.json', json.dumps(inventory, indent=2) + '\n')
    verified = inspect_archive(archive)
    write_json(receipt, {'archive': str(archive), 'bytes': archive.stat().st_size,
               'sha256': verified['archive_sha256'], 'selected_repeat_models': summaries,
               'base_dependency_sha256': BASE_ARCHIVE_SHA, 'members': len(inventory),
               'crc_and_member_sha_verified': True, 'external_backup_verified': False,
               'raw_images_included': False, 'full_optimizer_and_rng_payloads_verified': True,
               'development_metadata_required_and_included': True,
               'payload_validation_scope': 'Trainable tensor finiteness, optimizer state/groups and RNG keys present; SHA/CRC and fresh model predictions bound; no resume optimizer step performed by this packer',
               **metadata_pins})
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runs', 'archive', 'receipt'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(package_models(args.runs, args.archive, args.receipt))
