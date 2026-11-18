"""Phase10 orchestration safeguards. Synthetic metadata only, never real Test."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'phase10_evaluate.py'
spec=importlib.util.spec_from_file_location('phase10_evaluate',SCRIPT)
mod=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=mod
spec.loader.exec_module(mod)


def test_seal_requires_exact_file_sha_before_loading_anything(tmp_path,monkeypatch):
    path=tmp_path/'protocol.json';path.write_text('{}')
    monkeypatch.setattr(mod,'dataset',lambda:pytest.fail('must not load dataset'))
    with pytest.raises(ValueError,match='SHA'):
        mod.require_seal(path,'0'*64)


@pytest.mark.parametrize('tamper',['model','code'])
def test_seal_requires_current_model_runtime_and_code(tmp_path,monkeypatch,tamper):
    pins={'checkpoint':'a'*64};code={'script':'b'*64}
    value={'model':{'artifacts':dict(pins)},'code_sha256':dict(code)}
    if tamper=='model':value['model']['artifacts']['checkpoint']='c'*64
    else:value['code_sha256']['script']='d'*64
    path=tmp_path/'protocol.json';path.write_text(json.dumps(value))
    monkeypatch.setattr(mod,'dataset',lambda:object())
    monkeypatch.setattr(mod,'model_pins',lambda:pins)
    monkeypatch.setattr(mod,'code_pins',lambda:code)
    with pytest.raises(ValueError,match='Current model/runtime/code'):
        mod.require_seal(path,mod.sha256_file(path))


def test_normative_protocol_validation_and_change_during_read(tmp_path,monkeypatch):
    value={'model':{'artifacts':{'x':'pin'}},'code_sha256':{'x':'pin'}}
    path=tmp_path/'protocol.json';path.write_text(json.dumps(value))
    monkeypatch.setattr(mod,'dataset',lambda:'dataset')
    monkeypatch.setattr(mod,'model_pins',lambda:value['model']['artifacts'])
    monkeypatch.setattr(mod,'code_pins',lambda:value['code_sha256'])
    seen=[]
    monkeypatch.setattr(mod,'validate_evaluation_protocol',lambda v,d:seen.append((v,d)))
    assert mod.require_seal(path,mod.sha256_file(path))==(value,'dataset')
    assert seen==[(value,'dataset')]
    def mutate(v,d):path.write_text('changed')
    monkeypatch.setattr(mod,'validate_evaluation_protocol',mutate)
    with pytest.raises(ValueError,match='changed while'):
        mod.require_seal(path,mod.sha256_file(path))


def test_existing_guard_blocks_new_protocol_before_model_or_data(tmp_path,monkeypatch):
    exp=tmp_path/'experiment';exp.mkdir();guard=tmp_path/'guard.json';guard.write_text('partial')
    monkeypatch.setattr(mod,'EXP',exp)
    monkeypatch.setattr(mod,'GUARDS',[guard])
    monkeypatch.setattr(mod,'TEST_RUN',tmp_path/'missing-run')
    monkeypatch.setattr(mod,'dataset',lambda:pytest.fail('guard must block first'))
    with pytest.raises(ValueError,match='already claimed'):
        mod.prepare(exp/'new-seal')
    assert guard.read_text()=='partial'


def test_existing_test_output_also_blocks_new_protocol(tmp_path,monkeypatch):
    exp=tmp_path/'exp';exp.mkdir();run=tmp_path/'run';run.mkdir()
    monkeypatch.setattr(mod,'EXP',exp);monkeypatch.setattr(mod,'GUARDS',[])
    monkeypatch.setattr(mod,'TEST_RUN',run)
    with pytest.raises(ValueError,match='output exists'):mod.prepare(exp/'seal')


def test_prepare_requires_approved_namespace(tmp_path):
    with pytest.raises(ValueError,match='fresh immediate'):mod.prepare(tmp_path/'anywhere')


@pytest.mark.parametrize('kind',['driver','swap','missing_swap'])
def test_resource_limits_fail_closed(monkeypatch,kind):
    driver=11*1024**3 if kind=='driver' else 1024**3
    swap=(2*1024**3 if kind=='swap' else None) if kind!='driver' else 0
    fake=SimpleNamespace(memory=lambda d:{'mps_driver_bytes':driver},swap_bytes=lambda:swap)
    monkeypatch.setitem(sys.modules,'local_finetuning',fake)
    with pytest.raises(RuntimeError):mod.resource_check(0)


def test_infer_rejects_existing_guard_before_mps_model_or_any_test(tmp_path,monkeypatch):
    replay={'protocol_sha256':'a'*64,'fresh_model_restoration_verified':True,
            'model_checkpoint_sha256':mod.CHECKPOINT_SHA,'test_images_inferred':0,
            'threshold_calibration_calls':0}
    path=tmp_path/'preflight.json';path.write_text(json.dumps(replay))
    guard=tmp_path/'guard';guard.write_text('existing claim')
    monkeypatch.setattr(mod,'require_seal',lambda *a:({},None))
    monkeypatch.setattr(mod,'GUARDS',[guard]);monkeypatch.setattr(mod,'TEST_RUN',tmp_path/'run')
    monkeypatch.setattr(mod,'configure_mps',lambda:pytest.fail('must block before MPS'))
    with pytest.raises(ValueError,match='already claimed'):
        mod.infer(tmp_path/'seal','a'*64,path)


def test_bad_restore_preflight_never_claims_test(tmp_path,monkeypatch):
    path=tmp_path/'preflight.json';path.write_text('{}')
    monkeypatch.setattr(mod,'require_seal',lambda *a:({},None))
    monkeypatch.setattr(mod,'claim_once',lambda *a:pytest.fail('must not claim'))
    with pytest.raises(ValueError,match='restoration preflight'):
        mod.infer(tmp_path/'seal','a'*64,path)


def test_inference_settings_fixed_and_no_learning_cli():
    assert mod.INFERENCE=={'device':'mps','batch_size':8,'dtype':'float32',
        'normalization':'torch F.normalize output then NumPy float64 ranking',
        'max_driver_gib':10,'max_swap_growth_gib':1,'automatic_fallback':False}
    assert mod.TEST_RUN not in mod.GUARDS
    assert len(mod.GUARDS)==2 and mod.GUARDS[0].parent==mod.EXP
    assert 'phase5' not in str(mod.TEST_RUN)


def test_saved_only_recovery_checks_full_coverage_before_loading_vectors(monkeypatch):
    monkeypatch.setattr(mod,'verify_claims',lambda binding:None)
    monkeypatch.setattr(mod,'read_events',lambda *args:[{'event':'batch_saved','details':{'shard':{'path':'missing'}}}])
    def reject(binding,shards):
        assert shards==[{'path':'missing'}]
        raise ValueError('missing, repeated, or out of order')
    monkeypatch.setattr(mod,'verify_shards',reject)
    monkeypatch.setattr(mod,'restore_model',lambda:pytest.fail('Recovery must not load model'))
    with pytest.raises(ValueError,match='missing'):
        mod.recover_saved_vectors({})


def test_saved_only_recovery_uses_recorded_shards_without_model(tmp_path,monkeypatch):
    import numpy as np
    path=tmp_path/'shard.npz';values=np.eye(2,128,dtype=np.float32)
    np.savez(path,embeddings=values)
    monkeypatch.setattr(mod,'verify_claims',lambda binding:None)
    monkeypatch.setattr(mod,'verify_shards',lambda binding,records:None)
    monkeypatch.setattr(mod,'read_events',lambda *args:[{'event':'batch_saved','details':{'shard':{'path':str(path)}}}])
    monkeypatch.setattr(mod,'restore_model',lambda:pytest.fail('Recovery must not load model'))
    np.testing.assert_array_equal(mod.recover_saved_vectors({}),values)
