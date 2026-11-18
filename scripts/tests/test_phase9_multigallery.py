"""Phase9 binding and independent numeric checks on synthetic Validation only."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'phase9_multigallery.py'
spec = importlib.util.spec_from_file_location('phase9_multigallery', SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def example():
    rows = []
    for label, role, view in [('A','gallery','g'), ('B','gallery','g'),
                              ('A','query_known','q1'), ('A','query_known','q2'),
                              ('B','query_known','q1'), ('B','query_known','q2'),
                              ('C','query_unknown','q1'), ('D','query_unknown','q1')]:
        rows.append({'partition':'validation','source_label':label,'role':role,
            'relative_path':f'{label}/{view}.png',
            'raw_sha256':hashlib.sha256(f'raw{label}{view}'.encode()).hexdigest(),
            'pixel_sha256':hashlib.sha256(f'pixel{label}{view}'.encode()).hexdigest(),
            'view_group':f'{label}{view}','leakage_group':label})
    vectors=np.random.default_rng(31).normal(size=(len(rows),8))
    vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
    protocols={mode:mod.gallery_protocol(rows,mode) for mode in mod.MODES}
    ranking=mod.rank_protocol(rows,vectors,protocols['reduced_single'])
    return rows,vectors,protocols,ranking


def test_matched_overlay_excludes_promoted_from_both_query_sets():
    rows,_,p,_=example()
    before=copy.deepcopy(rows)
    mod.assert_matched(p['reduced_single'],p['reduced_mean2'])
    for mode in ('reduced_single','reduced_mean2'):
        assert not set(p[mode]['promoted_indices']) & set(p[mode]['query_indices'])
    assert rows==before


@pytest.mark.parametrize('change',['order','cohort','promoted','excluded','mode'])
def test_unfair_comparison_refused(change):
    _,_,p,_=example();right=copy.deepcopy(p['reduced_mean2'])
    if change=='order':right['query_indices'].reverse()
    elif change=='cohort':right['cohort_id']='0'*64
    elif change=='promoted':right['promoted_indices']=[]
    elif change=='excluded':right['excluded_query_indices']=[]
    else:right['mode']='locked_single'
    with pytest.raises(ValueError):mod.assert_matched(p['reduced_single'],right)


@pytest.mark.parametrize('mode',mod.MODES)
def test_independent_cosine_reciprocal_rank_and_open_set_audit(mode):
    rows,vectors,protocols,_=example()
    ranking=mod.rank_protocol(rows,vectors,protocols[mode])
    assert mod.audit_ranking(rows,vectors,protocols[mode],ranking)['cosine_identity_ranking_verified']
    analysis=mod.analyze_ranking(ranking,limits=(0.,.5))
    for p in analysis['constrained_score']+analysis['constrained_score_margin']:
        assert mod.verify_policy(ranking,p)['fnir']==p['fnir']


def test_manual_count_wrong_known_is_fp_and_fn():
    r={'is_known':np.array([True,True,False,False]),
       'top1_correct':np.array([True,False,False,False])}
    m=mod.manual_metrics(r,np.array([True,True,True,False]))
    assert m=={'tp':1,'fp':2,'fn':1,'tn':1,'f1':.4,'fpir':.5,'fnir':.5}


@pytest.mark.parametrize('tamper',['top1','map','query','score'])
def test_numeric_tampering_caught(tamper):
    rows,v,p,r=example();r=copy.deepcopy(r)
    if tamper=='top1':r['top1_ids'][0]='bad'
    elif tamper=='map':r['mAP']+=.1
    elif tamper=='query':r['query_row_indices'].reverse()
    else:r['scores'][0,0]+=.1
    with pytest.raises((ValueError,AssertionError)):
        mod.audit_ranking(rows,v,p['reduced_single'],r)


def test_policy_tampering_and_nonoptimal_score_threshold_caught():
    _,_,_,r=example()
    p=mod.analyze_ranking(r)['constrained_score'][0]
    bad=dict(p,f1=p['f1']+.1)
    with pytest.raises(ValueError,match='event count'):mod.verify_policy(r,bad)
    # Reject-all is feasible, but is not necessarily the threshold selected by ties.
    bad=dict(p,score_threshold=float(np.nextafter(1.,np.inf)))
    bad.update(mod.manual_metrics(r,mod.acceptance(r,bad)))
    with pytest.raises(ValueError,match='optimum'):mod.verify_policy(r,bad)


@pytest.mark.parametrize('marker',[None,'test','train'])
def test_acceptance_refuses_nonvalidation(marker):
    _,_,_,r=example();r['split']=marker
    with pytest.raises(ValueError):mod.acceptance(r,{'score_threshold':.5,'margin_threshold':0.})


def test_fixed_model_missing_or_tampered_refused(tmp_path,monkeypatch):
    with pytest.raises(ValueError):mod.verify_model_files(tmp_path)
    files={'epoch-003.pt':b'fixture only; never a real model',
           'restored-validation.npz':b'fixture only',
           'config.json':b'{}'}
    checkpoint_sha=hashlib.sha256(files['epoch-003.pt']).hexdigest()
    files['completed.json']=json.dumps({'best_checkpoint':'epoch-003.pt',
                                      'best_checkpoint_sha256':checkpoint_sha}).encode()
    names={'epoch-003.pt':'CHECKPOINT_SHA','restored-validation.npz':'VECTORS_SHA',
           'config.json':'CONFIG_SHA','completed.json':'COMPLETED_SHA'}
    for name,content in files.items():
        (tmp_path/name).write_bytes(content)
        monkeypatch.setattr(mod,names[name],hashlib.sha256(content).hexdigest())
    assert mod.verify_model_files(tmp_path)['epoch-003.pt']==checkpoint_sha
    (tmp_path/'epoch-003.pt').write_bytes(b'tampered')
    with pytest.raises(ValueError):mod.verify_model_files(tmp_path)


def test_existing_or_nonphase9_output_rejected_before_inputs(tmp_path):
    with pytest.raises(ValueError,match='fresh Phase9'):
        mod.run(tmp_path/'missing',tmp_path/'missing',tmp_path/'new-results')
    with pytest.raises(ValueError,match='fresh Phase9'):
        mod.run(tmp_path/'missing',tmp_path/'missing',mod.ROOT/'experiments/phase8-local-2026-11-18')
