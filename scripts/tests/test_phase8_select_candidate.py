"""Preregistered Phase 8 development selection on synthetic audit summaries."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'phase8_select_candidate.py'
spec=importlib.util.spec_from_file_location('phase8_select_candidate',SCRIPT)
mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)


def prereg():
    return dict(registered_before_new_seed_training=True,lock_sha256=mod.LOCK,
                main_validation={'images':282,'gallery_identities':64,'gallery_photos':64,'known_queries':158,'unknown_queries':60},
                repeat_seeds=[43,44],operating_points=[.05,.1],family_selection=mod.FAMILY_RULE,
                representative_seed=mod.REPRESENTATIVE_RULE,
                protected={'physical_carriers':5,'unmapped_physical_slots':3,'Phase5_Test':'no inference or selection','v2_Test':'no image reads, inference or selection in Phase8'},resource_limits={'paid_GPU':False})


def manifest():
    return {'models':[dict(name=f'{family}-seed{seed}',family=family,seed=seed,
                          run_dir=f'/tmp/fake/{family}-{seed}',vectors_path=f'/tmp/fake/{family}-{seed}/restored-validation.npz',
                          vectors_sha256='a'*64,checkpoint_sha256='b'*64)
                      for family in mod.FAMILIES for seed in mod.SEEDS]}


def op(misses,limit):
    return {'fpir_limit':limit,'method':'score_and_margin','known_query_count':158,'unknown_query_count':60,
            'maximum_unknown_accept_count':3 if limit==.05 else 6,'unknown_accepted':3,
            'tp':158-misses,'fn':misses,'fpir':.05,'fnir':misses/158}


def records(values=None):
    values=values or {'head_only':[80,80,80],'lora':[70,70,70],'last2':[10,40,60]}
    return [dict(name=f'{family}-{seed}',family=family,seed=seed,top1=.8,mAP=.9,
                 operating_points=[op(misses,.05),op(misses-1,.1)])
            for family in mod.FAMILIES for seed,misses in zip(mod.SEEDS,values[family])]


def test_mean_family_selection_and_median_seed_not_best_seed():
    selected,ranking=mod.choose_candidate(records())
    assert selected['family']=='last2'
    assert selected['seed']==43  # 40 misses median; 42 has the best 10.
    assert ranking[0]['mean_fnir_at_fpir5']==110/(3*158)


def test_single_exceptional_seed_cannot_replace_mean_family_objective():
    value=records({'head_only':[30,30,30],'lora':[50,50,50],'last2':[1,80,90]})
    selected,_=mod.choose_candidate(value)
    assert selected['family']=='head_only'
    assert selected['seed']==42  # Equal median ties choose smallest seed.


def test_family_ties_use_mean_fnir10_then_map_then_top1_then_lexical():
    value=records({f:[30,30,30] for f in mod.FAMILIES})
    selected,_=mod.choose_candidate(value)
    assert selected['family']=='head_only'
    for row in value:
        if row['family']=='lora':row['mAP']=.91
    selected,_=mod.choose_candidate(value);assert selected['family']=='lora'
    for row in value:
        if row['family']=='last2':row['mAP']=.91;row['top1']=.81
    selected,_=mod.choose_candidate(value);assert selected['family']=='last2'
    for row in value:
        if row['family']=='head_only':row['operating_points'][1]=op(28,.1)
    selected,_=mod.choose_candidate(value);assert selected['family']=='head_only'


def test_median_equal_two_values_uses_ascending_seed():
    selected,_=mod.choose_candidate(records({'head_only':[80,80,80],'lora':[70,70,70],'last2':[20,40,40]}))
    assert selected['seed']==43


def test_missing_duplicate_and_altered_cohort_selection_rejected():
    base=records()
    with pytest.raises(ValueError):mod.choose_candidate(base[:-1])
    bad=copy.deepcopy(base);bad[-1]=bad[-2]
    with pytest.raises(ValueError):mod.choose_candidate(bad)
    for key,value in [('known_query_count',94),('unknown_accepted',4),('method','score_only'),('fnir',.1)]:
        bad=copy.deepcopy(base);bad[0]['operating_points'][0][key]=value
        with pytest.raises(ValueError):mod.choose_candidate(bad)


def test_manifest_requires_exact_nine_seed_family_pairs_and_run_binding():
    value=manifest();assert len(mod.validate_manifest(value))==9
    value['models'].pop()
    with pytest.raises(ValueError):mod.validate_manifest(value)
    value=manifest();value['models'][-1]['seed']=43
    with pytest.raises(ValueError):mod.validate_manifest(value)
    value=manifest();value['models'][0]['vectors_path']='/tmp/test-embeddings.npz'
    with pytest.raises(ValueError):mod.validate_manifest(value)
    value=manifest();del value['models'][0]['checkpoint_sha256']
    with pytest.raises(ValueError):mod.validate_manifest(value)


def test_prereg_rejects_post_training_registration_or_relaxed_protection():
    value=prereg();mod.validate_prereg(value)
    for key,replacement in [('registered_before_new_seed_training',False),('family_selection','best seed mAP'),('representative_seed','best seed'),('lock_sha256','0'*64)]:
        value=prereg();value[key]=replacement
        with pytest.raises(ValueError):mod.validate_prereg(value)
    value=prereg();value['protected']['v2_Test']='allowed'
    with pytest.raises(ValueError):mod.validate_prereg(value)
    value=prereg();value['resource_limits']['paid_GPU']=True
    with pytest.raises(ValueError):mod.validate_prereg(value)


def test_independent_prereg_pin_checked_before_new_output(tmp_path):
    path=tmp_path/'prereg.json';path.write_text(json.dumps(prereg()))
    output=tmp_path/'lock.json'
    with pytest.raises(ValueError):mod.select(path,'0'*64,tmp_path/'missing.json',tmp_path,output)
    assert not output.exists()


def test_existing_candidate_is_never_overwritten(tmp_path):
    target=tmp_path/'lock.json';target.write_text('preserved')
    with pytest.raises(FileExistsError):mod.select(tmp_path/'missing','a'*64,tmp_path/'missing',tmp_path,target)
    assert target.read_text()=='preserved'


def test_oof_evidence_marks_constraint_failure_and_margin_regression():
    aggregate=[]
    for method in ['score_only','score_and_margin']:
        for limit in [.05,.1]:
            aggregate.append({'method':method,'calibration_fpir_limit':limit,'unknown_query_count':60,
                              'unknown_accepted':2 if method=='score_only' else 7,
                              'fpir':2/60 if method=='score_only' else 7/60,
                              'fnir':.4 if method=='score_only' else .5})
    result=mod._oof_evidence({'aggregate':aggregate})
    assert all(r['OOF_constraint_met'] is False and r['control_OOF_constraint_met'] is True for r in result)
    assert all(r['fnir_margin_minus_score_only']>0 and r['single_deployment_threshold_exists'] is False for r in result)


@pytest.fixture
def synthetic_completed_runs(tmp_path,monkeypatch):
    import numpy as np
    validation=[]
    for i in range(64):
        validation.append(dict(partition='validation',role='gallery',source_label=f'G{i:03}',relative_path=f'G{i:03}/g.png',raw_sha256=f'{i:064x}',pixel_sha256=f'{1000+i:064x}',view_group=f'g{i}',leakage_group=f'G{i:03}'))
    for i in range(158):
        validation.append(dict(partition='validation',role='query_known',source_label=f'G{i%64:03}',relative_path=f'G{i%64:03}/q{i}.png',raw_sha256=f'{2000+i:064x}',pixel_sha256=f'{3000+i:064x}',view_group=f'q{i}',leakage_group=f'G{i%64:03}'))
    for i in range(60):
        validation.append(dict(partition='validation',role='query_unknown',source_label=f'U{i%17:03}',relative_path=f'U{i%17:03}/u{i}.png',raw_sha256=f'{4000+i:064x}',pixel_sha256=f'{5000+i:064x}',view_group=f'u{i}',leakage_group=f'U{i%17:03}'))
    class Dataset:
        def rows_for(self,partition):return [{} for _ in range(1254)] if partition=='train' else copy.deepcopy(validation)
    monkeypatch.setattr(mod,'load_v2_dataset',lambda *a,**kw:Dataset())
    reference=json.loads((mod.ROOT/'experiments/phase7-local-2026-11-18/models/head_only/config.json').read_text())
    values=np.random.default_rng(1).normal(size=(282,128)).astype(np.float32)
    values/=np.linalg.norm(values,axis=1,keepdims=True)
    values[64:222]=values[np.arange(158)%64]
    direct=mod.rank_protocol(validation,values,mod.gallery_protocol(validation))
    runs={};sha={}
    for family in mod.FAMILIES:
        for seed in mod.SEEDS:
            run=tmp_path/f'{family}-{seed}';run.mkdir();checkpoint=run/'epoch-001.pt';checkpoint.write_bytes(f'synthetic-{family}-{seed}'.encode())
            runs[family,seed]=run;sha[family,seed]=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    entries=[]
    for family in mod.FAMILIES:
        for seed in mod.SEEDS:
            run=runs[family,seed];config=copy.deepcopy(reference)
            config.update(mode=family,seed=seed,epochs=mod.BUDGETS[family][0],learning_rate=mod.BUDGETS[family][1],initial_head_sha256=None if family=='head_only' else sha['head_only',seed])
            (run/'config.json').write_text(json.dumps(config));(run/'history.json').write_text('[]')
            (run/'completed.json').write_text(json.dumps({'best_checkpoint_sha256':sha[family,seed],'sampled_peak_mps_driver_bytes':10,'memory':{'mps_driver_bytes':10}}))
            vectors=run/'restored-validation.npz'
            np.savez(vectors,validation=values,rows_json=np.asarray(json.dumps(validation)),dataset_lock_sha256=np.asarray(mod.LOCK),checkpoint_sha256=np.asarray(sha[family,seed]))
            entries.append(dict(name=f'{family}-seed{seed}',family=family,seed=seed,run_dir=str(run),vectors_path=str(vectors),vectors_sha256=mod.sha256_file(vectors),checkpoint_sha256=sha[family,seed]))
    calls=[]
    def audit(run,family,seed,*args):
        calls.append((family,seed))
        return ({'checkpoint_sha256':sha[family,seed],'best_checkpoint':'epoch-001.pt','top1':direct['top1_accuracy'],'mAP':direct['mAP']},[],
                {'config_sha256':mod.sha256_file(run/'config.json'),'completion_sha256':mod.sha256_file(run/'completed.json'),'history_sha256':mod.sha256_file(run/'history.json')})
    monkeypatch.setattr(mod,'audit_run',audit)
    pp=tmp_path/'prereg.json';pp.write_text(json.dumps(prereg()))
    mp=tmp_path/'models.json';mp.write_text(json.dumps({'models':entries}))
    return pp,mp,runs,calls


def test_complete_selector_locks_full_rows_pins_thresholds_and_development_status(synthetic_completed_runs,tmp_path):
    pp,mp,_,calls=synthetic_completed_runs;target=tmp_path/'candidate.json'
    result=mod.select(pp,mod.sha256_file(pp),mp,tmp_path,target)
    lock=json.loads(target.read_text())
    assert len(calls)==9 and len(lock['validation_rows'])==282
    assert lock['selected_model']['family']=='head_only' and lock['selected_model']['seed']==42
    assert lock['all_nine_runs_completed_and_audited'] is True
    assert lock['production_recommended'] is False and lock['independent_test_validation_completed'] is False
    assert lock['test_used'] is False and lock['source_image_reads']==0
    assert len(lock['locked_rejection_parameters'])==2
    assert lock['selected_model']['checkpoint_sha256']==result['checkpoint_sha256']
    assert result['candidate_lock_sha256']==mod.sha256_file(target)


@pytest.mark.parametrize('field,value',[('epochs',1),('test_inference',True),('physical_evaluation_inference',True)])
def test_selector_rejects_altered_training_budget_or_test_flags_before_lock(synthetic_completed_runs,tmp_path,field,value):
    pp,mp,runs,_=synthetic_completed_runs
    path=runs['head_only',42]/'config.json';config=json.loads(path.read_text());config[field]=value;path.write_text(json.dumps(config))
    target=tmp_path/'candidate.json'
    with pytest.raises(ValueError):mod.select(pp,mod.sha256_file(pp),mp,tmp_path,target)
    assert not target.exists()
