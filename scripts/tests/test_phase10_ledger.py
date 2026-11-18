"""One-shot crash/concurrency/recovery tests on synthetic vectors only."""
import concurrent.futures
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'phase10_ledger.py'
spec = importlib.util.spec_from_file_location('phase10_ledger', SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def binding(tmp_path, population=3):
    return {'dataset_lock_sha256':'1'*64, 'checkpoint_sha256':'2'*64,
            'protocol_sha256':'3'*64, 'test_rows_sha256':'4'*64,
            'code_sha256':{'inference.py':'5'*64},
            'source_root':str(tmp_path/'dataset'), 'output_dir':str(tmp_path/'output'),
            'expected_images':population,
            'guard_paths':[str(tmp_path/'experiment/one-shot.json'),str(tmp_path/'dataset-guard.json')]}


def claim(tmp_path, population=3):
    value=binding(tmp_path,population)
    mod.claim_once(value['guard_paths'],value)
    return value


def vectors(n):
    data=np.random.default_rng(31).normal(size=(n,128)).astype(np.float32)
    data/=np.linalg.norm(data,axis=1,keepdims=True)
    return data


def complete_fixture(tmp_path):
    value=claim(tmp_path)
    first=mod.write_embedding_shard_once(tmp_path/'output/batch0.npz',vectors(2),np.arange(2,dtype=np.int64),value)
    last=mod.write_embedding_shard_once(tmp_path/'output/batch1.npz',vectors(1),np.array([2],dtype=np.int64),value)
    result=tmp_path/'output/metrics.json';result.write_text('{"synthetic":true}')
    return value,[first,last],{'metrics':result}


def test_claims_are_exclusive_and_keep_identical_frozen_binding(tmp_path):
    value=claim(tmp_path)
    records=mod.verify_claims(value)
    assert len(records)==2 and len({r['claim_group_id'] for r in records})==1
    for record in records:
        assert record['binding']==value
        assert record['inference_replay_allowed'] is False
    original=[Path(p).read_bytes() for p in value['guard_paths']]
    with pytest.raises(mod.OneShotError):mod.claim_once(value['guard_paths'],value)
    assert original==[Path(p).read_bytes() for p in value['guard_paths']]


@pytest.mark.parametrize('field',['protocol_sha256','checkpoint_sha256','test_rows_sha256','output_dir'])
def test_changed_protocol_model_or_output_cannot_repeat_claim(tmp_path,field):
    value=claim(tmp_path);changed=copy.deepcopy(value)
    changed[field]=str(tmp_path/'new-output') if field=='output_dir' else '6'*64
    with pytest.raises(mod.OneShotError):mod.claim_once(changed['guard_paths'],changed)
    with pytest.raises(mod.OneShotError):mod.verify_claims(changed)


def test_partial_or_crashed_guard_remains_a_blocker(tmp_path):
    value=binding(tmp_path)
    path=Path(value['guard_paths'][1]);path.write_bytes(b'{"partial":')
    with pytest.raises(mod.OneShotError):mod.claim_once(value['guard_paths'],value)
    assert path.read_bytes()==b'{"partial":'
    with pytest.raises(mod.OneShotError):mod.verify_guard(path,value)


def test_second_guard_failure_retains_first_guard(tmp_path):
    value=binding(tmp_path)
    ordered=sorted(Path(p) for p in value['guard_paths'])
    ordered[1].parent.mkdir(parents=True,exist_ok=True);ordered[1].write_text('prior partial claim')
    with pytest.raises(mod.OneShotError):mod.claim_once(value['guard_paths'],value)
    assert ordered[0].exists() and ordered[1].read_text()=='prior partial claim'
    with pytest.raises(mod.OneShotError):mod.claim_once(value['guard_paths'],value)


def test_fsync_failure_preserves_guard_and_blocks_retry(tmp_path,monkeypatch):
    value=binding(tmp_path)
    for p in value['guard_paths']:Path(p).parent.mkdir(parents=True,exist_ok=True)
    real=mod.os.fsync
    def fail(_):raise OSError('synthetic sync failure')
    monkeypatch.setattr(mod.os,'fsync',fail)
    with pytest.raises(OSError):mod.acquire_guard(value['guard_paths'][0],value)
    monkeypatch.setattr(mod.os,'fsync',real)
    assert Path(value['guard_paths'][0]).exists()
    with pytest.raises(mod.OneShotError):mod.acquire_guard(value['guard_paths'][0],value)


def test_threaded_claimers_get_exactly_one_winner(tmp_path):
    value=binding(tmp_path)
    def attempt(_):
        try:mod.claim_once(value['guard_paths'],value);return True
        except mod.OneShotError:return False
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(attempt,range(16)))
    assert sum(results)==1
    mod.verify_claims(value)


def test_process_claimers_get_exactly_one_winner(tmp_path):
    value=binding(tmp_path)
    code='''import json,sys
sys.path.insert(0,sys.argv[1])
from phase10_ledger import claim_once,OneShotError
b=json.loads(sys.argv[2])
try:
 claim_once(b['guard_paths'],b)
 print('claimed')
except OneShotError:
 print('blocked')
'''
    processes=[subprocess.Popen([sys.executable,'-c',code,str(SCRIPT.parent),json.dumps(value)],
                 stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for _ in range(4)]
    outputs=[p.communicate(timeout=20) for p in processes]
    assert all(p.returncode==0 for p in processes), outputs
    assert [o[0].strip() for o in outputs].count('claimed')==1


def test_symlink_alias_guard_or_parent_is_rejected(tmp_path):
    value=claim(tmp_path)
    alias=tmp_path/'alias';alias.symlink_to(tmp_path/'experiment',target_is_directory=True)
    with pytest.raises(mod.OneShotError):mod.acquire_guard(alias/'one-shot.json',value)
    alias_file=tmp_path/'guard-alias.json';alias_file.symlink_to(Path(value['guard_paths'][0]))
    with pytest.raises(mod.OneShotError):mod.verify_guard(alias_file,value)
    changed=copy.deepcopy(value);changed['output_dir']=str(alias/'output')
    with pytest.raises(mod.OneShotError):mod.validate_binding(changed)


@pytest.mark.parametrize('kind',['relative','one_guard','repeated_guards','missing_code','bad_sha','bool_count','nan'])
def test_bad_binding_is_rejected_before_claim(tmp_path,kind):
    value=binding(tmp_path)
    if kind=='relative':value['output_dir']='relative/path'
    elif kind=='one_guard':value['guard_paths']=value['guard_paths'][:1]
    elif kind=='repeated_guards':value['guard_paths']*=2
    elif kind=='missing_code':value['code_sha256']={}
    elif kind=='bad_sha':value['protocol_sha256']='notsha'
    elif kind=='bool_count':value['expected_images']=True
    else:value['unrelated_nonfinite']=float('nan')
    with pytest.raises(mod.OneShotError):mod.claim_once(value['guard_paths'],value)
    assert not (tmp_path/'experiment/one-shot.json').exists()


def test_wrong_guard_set_refused(tmp_path):
    value=binding(tmp_path)
    with pytest.raises(mod.OneShotError):mod.claim_once([tmp_path/'other1',tmp_path/'other2'],value)


def test_events_are_append_only_bound_and_hash_chained(tmp_path):
    value=claim(tmp_path);path=tmp_path/'output/events.jsonl'
    first=mod.append_event(path,value,'inference_started',{'batch_size':16})
    prefix=path.read_bytes()
    last=mod.append_event(path,value,'shard_saved',{'row_count':3})
    assert path.read_bytes().startswith(prefix)
    assert last['previous_record_sha256']==first['record_sha256']
    assert mod.read_events(path,value)==[first,last]
    changed=copy.deepcopy(value);changed['protocol_sha256']='6'*64
    with pytest.raises(mod.OneShotError):mod.append_event(path,changed,'new_attempt')


def test_concurrent_events_are_complete_and_sequential(tmp_path):
    value=claim(tmp_path);path=tmp_path/'events.jsonl'
    def append(n):return mod.append_event(path,value,'synthetic_event',{'number':n})
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(append,range(12)))
    records=mod.read_events(path,value)
    assert [r['sequence'] for r in records]==list(range(12))
    assert len({r['details']['number'] for r in records})==12


def test_repeated_first_event_publication_under_thread_contention(tmp_path):
    """Stress the previously failing first-create race, not only existing logs."""
    value=claim(tmp_path)
    # A fresh filename each round forces concurrent first publication repeatedly.
    # Reusing one log would miss the macOS openat(O_CREAT) race entirely.
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for round_number in range(40):
            path=tmp_path/f'events-round-{round_number}.jsonl'
            def append(n):return mod.append_event(path,value,'synthetic_event',{'number':n})
            list(pool.map(append,range(24)))
            records=mod.read_events(path,value)
            assert [r['sequence'] for r in records]==list(range(24))
            assert {r['details']['number'] for r in records}==set(range(24))


def test_existing_event_log_open_never_combines_create_without_exclusive(tmp_path,monkeypatch):
    value=claim(tmp_path);path=tmp_path/'events.jsonl'
    calls=[];real_open=mod.os.open
    def inspect(name,flags,*args,**kwargs):
        if name==path.name:
            calls.append(flags)
            assert not flags & mod.os.O_CREAT or flags & mod.os.O_EXCL
        return real_open(name,flags,*args,**kwargs)
    monkeypatch.setattr(mod.os,'open',inspect)
    mod.append_event(path,value,'first')
    mod.append_event(path,value,'second')
    assert len(calls)==3  # first exclusive create; second EEXIST, noncreating open
    assert calls[0] & mod.os.O_EXCL
    assert calls[1] & mod.os.O_EXCL
    assert not calls[2] & mod.os.O_CREAT


def test_event_open_missing_after_existing_detection_fails_without_retry(tmp_path,monkeypatch):
    value=claim(tmp_path);path=tmp_path/'events.jsonl'
    mod.append_event(path,value,'first')
    original=path.read_bytes();real_open=mod.os.open;calls=[]
    def fail_existing(name,flags,*args,**kwargs):
        if name==path.name:
            calls.append(flags)
            if not flags & mod.os.O_CREAT:
                raise FileNotFoundError('synthetic external removal after EEXIST')
        return real_open(name,flags,*args,**kwargs)
    monkeypatch.setattr(mod.os,'open',fail_existing)
    with pytest.raises(FileNotFoundError):mod.append_event(path,value,'second')
    assert len(calls)==2 and path.read_bytes()==original


def test_process_event_appenders_preserve_all_hash_chained_records(tmp_path):
    value=claim(tmp_path);path=tmp_path/'process-events.jsonl'
    code='''import json,sys
sys.path.insert(0,sys.argv[1])
from phase10_ledger import append_event
b=json.loads(sys.argv[2])
for n in range(12):append_event(sys.argv[3],b,'process_event',{'worker':int(sys.argv[4]),'number':n})
'''
    processes=[subprocess.Popen([sys.executable,'-c',code,str(SCRIPT.parent),json.dumps(value),str(path),str(worker)],
                 stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for worker in range(4)]
    outputs=[p.communicate(timeout=20) for p in processes]
    assert all(p.returncode==0 for p in processes), outputs
    records=mod.read_events(path,value)
    assert len(records)==48
    assert [r['sequence'] for r in records]==list(range(48))
    assert {(r['details']['worker'],r['details']['number']) for r in records}=={
        (worker,number) for worker in range(4) for number in range(12)}


@pytest.mark.parametrize('tamper',['truncated','modified'])
def test_partial_or_tampered_events_never_repaired(tmp_path,tamper):
    value=claim(tmp_path);path=tmp_path/'events.jsonl'
    mod.append_event(path,value,'start')
    raw=path.read_bytes()
    bad=raw[:-3] if tamper=='truncated' else raw.replace(b'"event":"start"',b'"event":"other"')
    path.write_bytes(bad)
    with pytest.raises(mod.OneShotError):mod.append_event(path,value,'retry')
    assert path.read_bytes()==bad


def test_shards_and_completion_readback_verify_actual_content(tmp_path):
    value,shards,artifacts=complete_fixture(tmp_path)
    proof=mod.verify_shards(value,shards)
    assert proof['embedding_rows']==3 and proof['embedding_dimensions']==128
    marker=tmp_path/'output/completed.json'
    result=mod.complete_once(marker,value,artifacts,shards)
    assert result==mod.verify_completion(marker,value)
    assert result['inference_replay_allowed'] is False
    original=marker.read_bytes()
    with pytest.raises(mod.OneShotError):mod.complete_once(marker,value,artifacts,shards)
    assert marker.read_bytes()==original


def test_completion_without_claim_or_shards_refused(tmp_path):
    value=binding(tmp_path)
    with pytest.raises((mod.OneShotError,FileNotFoundError)):
        mod.write_embedding_shard_once(tmp_path/'output/x.npz',vectors(3),np.arange(3,dtype=np.int64),value)
    value=claim(tmp_path)
    with pytest.raises(mod.OneShotError):mod.complete_once(tmp_path/'done.json',value,{'fake':tmp_path/'missing'},[])
    assert not (tmp_path/'done.json').exists()


@pytest.mark.parametrize('kind',['missing_row','repeated_row','out_of_order','wrong_count','wrong_bytes','bad_sha'])
def test_incomplete_or_misrepresented_saved_population_refused(tmp_path,kind):
    value,shards,_=complete_fixture(tmp_path);bad=copy.deepcopy(shards)
    if kind=='missing_row':bad=bad[:1]
    elif kind=='repeated_row':bad=[bad[0],bad[0]]
    elif kind=='out_of_order':bad.reverse()
    elif kind=='wrong_count':bad[0]['row_count']=3
    elif kind=='wrong_bytes':bad[0]['bytes']+=1
    else:bad[0]['sha256']='6'*64
    with pytest.raises(mod.OneShotError):mod.verify_shards(value,bad)


@pytest.mark.parametrize('kind',['float64','nan','zero','dimensions','index_bool','index_float','range','noncontiguous'])
def test_bad_embedding_batches_refused_before_creating_file(tmp_path,kind):
    value=claim(tmp_path);data=vectors(2);indices=np.arange(2,dtype=np.int64)
    if kind=='float64':data=data.astype(np.float64)
    elif kind=='nan':data[0,0]=np.nan
    elif kind=='zero':data[0]=0
    elif kind=='dimensions':data=data[:,:127]
    elif kind=='index_bool':indices=indices.astype(bool)
    elif kind=='index_float':indices=indices.astype(float)
    elif kind=='range':indices=np.array([2,3],dtype=np.int64)
    else:indices=np.array([0,2],dtype=np.int64)
    path=tmp_path/'output/bad.npz'
    with pytest.raises(mod.OneShotError):mod.write_embedding_shard_once(path,data,indices,value)
    assert not path.exists()


def test_saved_shard_and_result_tampering_detected_without_inference(tmp_path):
    value,shards,artifacts=complete_fixture(tmp_path)
    marker=tmp_path/'output/completed.json';mod.complete_once(marker,value,artifacts,shards)
    artifacts['metrics'].write_text('{"modified":true}')
    with pytest.raises(mod.OneShotError):mod.verify_completion(marker,value)
    with Path(shards[0]['path']).open('ab') as f:f.write(b'changed')
    with pytest.raises(mod.OneShotError):mod.verify_shards(value,shards)


def test_existing_partial_shard_never_overwritten(tmp_path):
    value=claim(tmp_path);path=tmp_path/'partial.npz';path.write_bytes(b'incomplete ZIP')
    with pytest.raises(mod.OneShotError):mod.write_embedding_shard_once(path,vectors(3),np.arange(3,dtype=np.int64),value)
    assert path.read_bytes()==b'incomplete ZIP'


@pytest.mark.parametrize('kind',['binding','object','extra_key','indices'])
def test_actual_npz_format_tampering_detected_even_with_updated_file_sha(tmp_path,kind):
    value=claim(tmp_path);path=tmp_path/'batch.npz'
    data={'embeddings':vectors(3),'row_indices':np.arange(3,dtype=np.int64),
          'binding_sha256':np.asarray(mod.canonical_sha256(value))}
    if kind=='binding':data['binding_sha256']=np.asarray('6'*64)
    elif kind=='object':data['embeddings']=np.array([{'not':'vectors'}],dtype=object)
    elif kind=='extra_key':data['unexpected']=np.asarray(1)
    else:data['row_indices']=np.array([0,1,1],dtype=np.int64)
    np.savez(path,**data)
    record={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'bytes':path.stat().st_size,'row_count':3,'row_indices':[0,1,2]}
    with pytest.raises(mod.OneShotError):mod.verify_shards(value,[record])
