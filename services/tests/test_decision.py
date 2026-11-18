"""Fixed development policy and pure synthetic cosine decisions; no Test I/O."""
import copy
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from carrier_service import decision as mod


@pytest.fixture
def payload():
    # Small, already fixed Validation policy metadata; no model/Test features.
    return json.loads((mod.ROOT/mod.POLICY_RELATIVE_PATH).read_text())


def vector(column=0):
    result=np.zeros(128,dtype=np.float32);result[column]=1
    return result


def prototype(score):
    value=np.zeros(128,dtype=np.float64)
    value[0]=score;value[1]=np.sqrt(1-score*score)
    return value


def test_real_policy_sha_and_fixed_two_operating_points(payload):
    mod.validate_policy_payload(payload)
    for point,expected in [('fpir5',.7254211227258719),('fpir10',.7070059653125683)]:
        policy=mod.DevelopmentPolicy(operating_point=point)
        assert policy.threshold==expected
        assert policy.metadata['policy_sha256']==mod.POLICY_SHA256
        assert policy.metadata['development_only'] is True
        assert policy.metadata['production_ready'] is False
        assert policy.metadata['similarity_is_probability'] is False
        assert policy.metadata['current_gallery_fpir_guaranteed'] is False
        assert policy.metadata['validation_gallery_id_count']==64
        assert policy.metadata['validation_known_query_count']==94
        assert policy.metadata['validation_unknown_query_count']==60


def test_policy_and_metadata_cannot_change_effective_threshold():
    policy=mod.DevelopmentPolicy()
    with pytest.raises(FrozenInstanceError):policy._operating_point='fpir10'
    metadata=policy.metadata;metadata['threshold']=0
    assert policy.threshold==.7254211227258719
    with pytest.raises(TypeError):mod.THRESHOLDS['fpir5']=0


@pytest.mark.parametrize('point',[None,5,'5','FPIR5','best','fpir20',True])
def test_unknown_or_dynamic_operating_points_rejected(point):
    with pytest.raises(mod.DecisionPolicyError):mod.DevelopmentPolicy(operating_point=point)


@pytest.mark.parametrize('change',['weights','seed','epoch','score','margin','points','primary','model_type','counts','production'])
def test_policy_drift_is_rejected(payload,change):
    value=copy.deepcopy(payload)
    if change=='weights':value['model']['checkpoint_sha256']='0'*64
    elif change=='seed':value['model']['seed']=43
    elif change=='epoch':value['model']['epoch']=3.
    elif change=='score':value['development_operating_points'][0]['score_threshold']-=1e-10
    elif change=='margin':value['development_operating_points'][0]['margin_threshold']=.1
    elif change=='points':value['development_operating_points'].reverse()
    elif change=='primary':value['primary_rejection']='score_and_margin'
    elif change=='model_type':value['next_independent_validation_candidate']='reduced_single'
    elif change=='counts':value['matched_known_queries']=158
    else:value['production_recommended']=True
    with pytest.raises(mod.DecisionPolicyError):mod.validate_policy_payload(value)


def test_changed_or_symlink_policy_file_rejected(tmp_path):
    path=tmp_path/mod.POLICY_RELATIVE_PATH;path.parent.mkdir(parents=True)
    path.write_text('{}')
    with pytest.raises(mod.DecisionPolicyError,match='SHA'):mod.DevelopmentPolicy(tmp_path)
    path.unlink();path.symlink_to(mod.ROOT/mod.POLICY_RELATIVE_PATH)
    with pytest.raises(mod.DecisionPolicyError,match='unsafe'):mod.DevelopmentPolicy(tmp_path)


def test_empty_gallery_rejects_without_fabricated_similarity():
    result=mod.DevelopmentPolicy().decide(vector(),[],target_carrier_id=1)
    assert result['top1_id'] is None and result['similarity'] is None
    assert result['accepted'] is False and result['notification_recommended'] is False
    assert result['reason']=='gallery_empty' and result['gallery_size']==0
    assert result['push_sent'] is False


def test_cosine_rank_tie_is_ascending_integer_id_and_not_input_order():
    policy=mod.DevelopmentPolicy()
    records=[{'carrier_id':10,'embedding':vector()},{'carrier_id':2,'embedding':vector()}]
    result=policy.decide(vector(),records,target_carrier_id=2)
    assert result['top1_id']==2 and result['similarity']==1.
    assert result['accepted'] is True and result['notification_recommended'] is True
    assert result['notification_reason']=='accepted_target_match'
    assert result['push_sent'] is False


@pytest.mark.parametrize('target,reason',[(None,'target_not_specified'),(3,'target_not_registered'),
                                       (2,'accepted_different_carrier'),(1,'accepted_target_match')])
def test_notification_requires_an_accepted_explicit_matching_target(target,reason):
    records=[{'carrier_id':1,'embedding':vector()},{'carrier_id':2,'embedding':vector(1)}]
    result=mod.DevelopmentPolicy().decide(vector(),records,target_carrier_id=target)
    assert result['accepted'] is True
    assert result['notification_recommended'] is (target==1)
    assert result['notification_reason']==reason


def test_rejected_top1_is_returned_but_never_notifies():
    result=mod.DevelopmentPolicy().decide(vector(),[{'carrier_id':1,'embedding':vector(1)}],target_carrier_id=1)
    assert result['top1_id']==1 and result['similarity']==0.
    assert result['accepted'] is False and result['notification_recommended'] is False
    assert result['notification_reason']=='candidate_rejected'


def test_frozen_threshold_is_applied_inclusively_without_rounding():
    policy=mod.DevelopmentPolicy()
    for score in [policy.threshold-1e-8,policy.threshold,policy.threshold+1e-8]:
        result=policy.decide(vector(),[{'carrier_id':1,'embedding':prototype(score)}])
        assert result['accepted']==(result['similarity']>=policy.threshold)
    assert not policy.decide(vector(),[{'carrier_id':1,'embedding':prototype(policy.threshold-1e-8)}])['accepted']
    assert policy.decide(vector(),[{'carrier_id':1,'embedding':prototype(policy.threshold+1e-8)}])['accepted']


@pytest.mark.parametrize('kind',['zero','nan','inf','wrong_dimension','nonunit','complex','bool'])
@pytest.mark.parametrize('location',['query','gallery'])
def test_invalid_or_nonunit_vectors_rejected(kind,location):
    value=vector().astype(np.float64)
    if kind=='zero':value[:]=0
    elif kind=='nan':value[0]=np.nan
    elif kind=='inf':value[0]=np.inf
    elif kind=='wrong_dimension':value=value[:-1]
    elif kind=='nonunit':value*=2
    elif kind=='complex':value=value.astype(complex)
    else:value=value.astype(bool)
    query=value if location=='query' else vector()
    gallery=value if location=='gallery' else vector()
    with pytest.raises(mod.DecisionPolicyError):
        mod.DevelopmentPolicy().decide(query,[{'carrier_id':1,'embedding':gallery}])


@pytest.mark.parametrize('identifier',[0,-1,True,'1',1.])
def test_invalid_identifiers_rejected(identifier):
    policy=mod.DevelopmentPolicy()
    with pytest.raises(mod.DecisionPolicyError):policy.decide(vector(),[],target_carrier_id=identifier)
    with pytest.raises(mod.DecisionPolicyError):policy.decide(vector(),[{'carrier_id':identifier,'embedding':vector()}])


def test_duplicate_gallery_ids_and_missing_fields_rejected():
    policy=mod.DevelopmentPolicy()
    for records in [[{'carrier_id':1}],
                    [{'carrier_id':1,'embedding':vector()},{'carrier_id':1,'embedding':vector()}],
                    [{'carrier_id':1,'embedding':vector()},None]]:
        with pytest.raises(mod.DecisionPolicyError):policy.decide(vector(),records)


def test_query_and_gallery_arrays_are_not_modified():
    query=vector();gallery=prototype(.8);qcopy=query.copy();gcopy=gallery.copy()
    result=mod.DevelopmentPolicy().decide(query,[{'carrier_id':1,'embedding':gallery}])
    assert result['accepted'] is True
    np.testing.assert_array_equal(query,qcopy);np.testing.assert_array_equal(gallery,gcopy)
    json.dumps(result,allow_nan=False)
