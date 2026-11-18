"""Archive preservation with synthetic bytes, without research media/models."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

SCRIPT=Path(__file__).resolve().parents[1]/'preserve_phase7.py'
spec=importlib.util.spec_from_file_location('preserve_phase7',SCRIPT)
preservation=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=preservation
spec.loader.exec_module(preservation)


def test_relative_arguments_archive_selected_base_cache_and_sha_readback(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(preservation,'ROOT',tmp_path)
    loader_calls=[]
    def fake_loader(*args,**kwargs):
        loader_calls.append((args,kwargs))
        return SimpleNamespace(rows=[{'synthetic':'integrity-only'}])
    monkeypatch.setattr(preservation,'load_v2_dataset',fake_loader)
    base=tmp_path/'datasets/phase7-model-base';base.mkdir(parents=True)
    (base/'config.json').write_text('{"synthetic":true}\n')
    (base/'model.safetensors').write_bytes(b'synthetic base weight bytes')
    runs=tmp_path/'carrier-runs/synthetic';runs.mkdir(parents=True)
    frozen=runs/'cache-v1';frozen.mkdir()
    (frozen/'embeddings.npz').write_bytes(b'synthetic cache bytes')
    (frozen/'completed.json').write_text('{}')
    (frozen/'frozen-validation').mkdir()
    (frozen/'frozen-validation/metrics.json').write_text('{"synthetic":true}')
    head=runs/'head-v1';head.mkdir()
    checkpoint=head/'epoch-001.pt';checkpoint.write_bytes(b'synthetic selected checkpoint')
    (head/'restored-validation.npz').write_bytes(b'synthetic restored validation')
    (head/'completed.json').write_text(json.dumps({'best_checkpoint':checkpoint.name,
        'best_checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}))
    (head/'selected-validation').mkdir()
    (head/'selected-validation/metrics.json').write_text('{"synthetic":true}')
    preservation.preserve(Path('carrier-runs/synthetic'),Path('metadata/preservation'),Path('archives/models.zip'))
    receipt=json.loads((tmp_path/'metadata/preservation/model-preservation.json').read_text())
    assert receipt['crc_and_all_member_sha_readback_verified'] is True
    assert receipt['independent_external_model_backup_verified'] is False
    assert receipt['raw_images_included'] is False
    archive=tmp_path/'archives/models.zip'
    assert receipt['sha256']==hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        inventory=json.loads(bundle.read('MODEL_ARTIFACT_MANIFEST.json'))
        names=set(bundle.namelist())
        for wanted in ['carrier-runs/synthetic/cache-v1/embeddings.npz',
                       'carrier-runs/synthetic/head-v1/epoch-001.pt',
                       'carrier-runs/synthetic/head-v1/restored-validation.npz',
                       'datasets/phase7-model-base/model.safetensors']:
            assert wanted in names
        for name,entry in inventory.items():
            value=bundle.read(name)
            assert len(value)==entry['bytes']
            assert hashlib.sha256(value).hexdigest()==entry['sha256']
    assert len(loader_calls)==1
    assert loader_calls[0][1]['verify_images'] is True
    assert loader_calls[0][1]['expected_lock_sha256']==preservation.LOCK
