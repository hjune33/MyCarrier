"""Synthetic temporal/GT/duplicate/paired Re-ID tests; no video/model access."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'protocol.py'
spec=importlib.util.spec_from_file_location('video_protocol_test',SCRIPT)
mod=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=mod
spec.loader.exec_module(mod)
VIDEO='a'*64


def row(key,time,token=None,track=1):
    token=token or f'{key}-{time}'
    sha=lambda name:hashlib.sha256((name+token).encode()).hexdigest()
    left=0 if key=='A' else 40
    return {'observation_id':token,'physical_annotation_key':key,'tracker_id':track,
        'video_sha256':VIDEO,'frame_index':int(round(time*10)),'timestamp_seconds':time,
        'frame_width':100,'frame_height':100,'bbox_xyxy':[left,0,left+20,30],
        'crop_raw_sha256':sha('raw'),'crop_pixel_sha256':sha('rgb'),
        'phash64':sha('phash')[:16],'dhash64':sha('dhash')[:16],
        'visual_features':'Visually inspected dark ribbed suitcase',
        'continuity_evidence':'Inspected sampled frames across the visible continuous interval',
        'review_evidence_frames':[int(round(time*10))]}


def manifest():
    return {'schema':mod.SCHEMA,'video_sha256':VIDEO,'fps':10.,'frame_count':100,
        'duration_seconds':10.,'registration_end_seconds':1.,
        'reviewer_kind':'assistant_visual_review','label_scope':mod.LABEL_SCOPE,
        'review_notes':'Synthetic reviewed annotations, not real physical ground truth',
        'rows':[row('A',0.),row('A',.6),row('A',4.5),row('A',7.),row('B',5.,track=2)]}


def unit(index):
    value=np.zeros(128,dtype=np.float32);value[index]=1
    return value


def prediction(attempt,truth,vector,*,used='single',point='fpir5'):
    gallery={'A':unit(0),'B':unit(1)}
    decision=mod.compute_decision(vector,gallery,operating_point=point)
    window=[attempt+'-a',attempt+'-b']
    return {**decision,'attempt_id':attempt,'physical_annotation_key':truth,
        'endpoint_observation_id':window[-1],'window_observation_ids':window,
        'used_observation_ids':[window[-1]] if used=='single' else window}


def test_reviewed_manifest_and_temporal_cohort_are_score_free_and_immutable():
    value=manifest();original=copy.deepcopy(value)
    verified=mod.validate_manifest(value)
    assert verified['observations']==5 and verified['physical_annotation_keys']==2
    selected=mod.select_temporal_candidates(value)
    assert selected['gallery']=={'A':['A-0.0','A-0.6']}
    assert selected['query_start_seconds']==2.
    assert selected['known_query_observation_ids']==['A-4.5','A-7.0']
    assert selected['unknown_query_observation_ids']==['B-5.0']
    assert selected['counts']['registration_crops']==2 and selected['evaluable'] is True
    assert value==original
    assert selected['protocol']['selection_uses_model_scores'] is False
    assert selected['protocol']['independent_physical_identity_verified'] is False
    assert selected['manifest_sha256']==mod.json_digest(value)
    json.dumps(selected,allow_nan=False)


@pytest.mark.parametrize('kind',['schema','reviewer','scope','notes','video','frame','time','bbox',
    'tracker_gt','obvious_tracker_gt','visual','continuity','evidence','evidence_unhashable',
    'same_frame_time','duplicate_box','bad_phash','nan_fps'])
def test_missing_or_conflicting_review_provenance_refused(kind):
    value=manifest();first=value['rows'][0]
    if kind=='schema':value['schema']='notreviewed'
    elif kind=='reviewer':value['reviewer_kind']='automated_tracker'
    elif kind=='scope':value['label_scope']='verified_physical_identity'
    elif kind=='notes':value['review_notes']=''
    elif kind=='video':first['video_sha256']='b'*64
    elif kind=='frame':first['frame_index']=100
    elif kind=='time':first['timestamp_seconds']=-1.
    elif kind=='bbox':first['bbox_xyxy']=[0,0,101,20]
    elif kind=='tracker_gt':first['physical_annotation_key']='1'
    elif kind=='obvious_tracker_gt':first['physical_annotation_key']='track-1'
    elif kind=='visual':first['visual_features']=''
    elif kind=='continuity':first['continuity_evidence']=''
    elif kind=='evidence':first['review_evidence_frames']=[]
    elif kind=='evidence_unhashable':first['review_evidence_frames']=[{}]
    elif kind=='same_frame_time':value['rows'].append(row('B',.1,token='conflict'));value['rows'][-1]['frame_index']=0
    elif kind=='duplicate_box':value['rows'].append(copy.deepcopy(first));value['rows'][-1]['observation_id']='same-box'
    elif kind=='bad_phash':first['phash64']='bad'
    else:value['fps']=np.nan
    with pytest.raises(mod.ProtocolError):mod.validate_manifest(value)


def test_vfr_timestamps_are_preserved_but_must_be_monotonic():
    value=manifest();value['rows'][1]['timestamp_seconds']=.63
    assert mod.validate_manifest(value)['observations']==5
    value['rows'][1]['timestamp_seconds']=8.
    with pytest.raises(mod.ProtocolError,match='monotonic'):mod.validate_manifest(value)


@pytest.mark.parametrize('kwargs',[{'registration_gap_seconds':.49},{'query_gap_seconds':.99},
                                  {'query_gap_seconds':np.nan},{'near_hash_distance':True},
                                  {'near_hash_distance':65}])
def test_minimum_temporal_rules_cannot_be_relaxed(kwargs):
    with pytest.raises(mod.ProtocolError):mod.TemporalProtocol(**kwargs)


def test_v2_temporal_defaults_preserve_frozen_duplicate_and_score_rules():
    policy=mod.TemporalProtocol()
    assert policy.registration_gap_seconds==.5 and policy.query_gap_seconds==1.
    assert policy.near_hash_distance==4
    assert policy.metadata['schema']=='phase12-temporal-selection-v2'
    assert policy.metadata['timing_scope']=='same_video_temporal_proxy_not_independent_capture'
    assert policy.metadata['thresholds']=={'fpir5':.7254211227258719,'fpir10':.7070059653125683}
    assert mod.TemporalProtocol(query_gap_seconds=3.).query_gap_seconds==3.


def test_registration_pair_and_query_near_duplicates_are_excluded_with_reason():
    value=manifest();first=value['rows'][0]
    extra=row('A',.7,token='distinct-second')
    value['rows'][1]['crop_raw_sha256']=first['crop_raw_sha256']
    value['rows'].append(extra)
    query=value['rows'][2]
    query['phash64']=first['phash64']
    selected=mod.select_temporal_candidates(value)
    assert selected['gallery']=={'A':['A-0.0','distinct-second']}
    excluded={r['observation_id']:r for r in selected['unused_observations']}
    assert excluded['A-4.5']['reason']=='registration_near_duplicate'
    assert excluded['A-4.5']['duplicate_check']['phash_distance']==0


def test_exact_pixel_duplicate_and_minimum_time_boundary():
    value=manifest();value['rows'][2]=row('A',2.)
    value['rows'][3]['crop_pixel_sha256']=value['rows'][1]['crop_pixel_sha256']
    selected=mod.select_temporal_candidates(value)
    assert 'A-2.0' in selected['query_observation_ids']
    assert any(r['reason']=='registration_pixel_duplicate' for r in selected['unused_observations'])
    early=manifest();early['rows'].append(row('A',1.99,token='too-early'))
    selected=mod.select_temporal_candidates(early)
    assert 'too-early' not in selected['query_observation_ids']


def test_insufficient_id_is_not_fabricated_into_gallery_and_no_query_metric_is_claimed():
    value=manifest();value['rows']=value['rows'][:2]
    selected=mod.select_temporal_candidates(value)
    assert selected['gallery']=={'A':['A-0.0','A-0.6']}
    assert selected['evaluable'] is False
    assert selected['identity_exclusions']==[{'physical_annotation_key':'A','scope':'no_Known_query_metric',
        'reason':'no_later_nonduplicate_reviewed_Query','Gallery_identity_retained':True}]
    value['rows']=value['rows'][:1]
    selected=mod.select_temporal_candidates(value)
    assert selected['gallery']=={} and selected['evaluable'] is False
    assert selected['identity_exclusions'][0]['reason']=='no_two_time_separated_nonduplicate_early_crops'


def test_hashes_are_deterministic_and_leave_rgb_input_unchanged():
    with Image.new('RGB',(40,50),'white') as image:
        ImageDraw.Draw(image).rectangle((10,5,25,40),fill='black')
        before=image.tobytes()
        left=mod.crop_fingerprints(image);right=mod.crop_fingerprints(image)
        assert left==right and image.tobytes()==before
        assert len(left['phash64'])==len(left['dhash64'])==16
        expected=hashlib.sha256(b'RGB:40:50:'+before).hexdigest()
        assert left['crop_pixel_sha256']==expected
    with Image.new('L',(40,40)) as image:
        with pytest.raises(mod.ProtocolError):mod.crop_fingerprints(image)


def test_hamming_and_conservative_hash_rule_do_not_prove_identity():
    assert mod.hamming64('0'*16,'f'*16)==64
    a=row('A',0.);b=row('B',5.)
    a['phash64']='0'*16;b['phash64']='000000000000000f'
    assert mod.duplicate_details(a,b)['phash_distance']==4
    assert mod.near_duplicate(a,b) is True
    with pytest.raises(mod.ProtocolError):mod.hamming64('bad','0'*16)


def test_aggregate_is_normalized_mean_and_rejects_cancelled_or_malformed_input():
    result=mod.aggregate_vectors([unit(0),unit(1)])
    assert result.dtype==np.float32
    np.testing.assert_allclose(result[:2],1/np.sqrt(2))
    np.testing.assert_array_equal(mod.aggregate_vectors([unit(0)]),unit(0))
    for values in [[],np.ones((2,128)),[unit(0),-unit(0)],np.ones((2,127))]:
        with pytest.raises(mod.ProtocolError):mod.aggregate_vectors(values)


def test_score_only_constants_and_empty_gallery_or_unknown_target():
    accepted=mod.compute_decision(unit(0),{'A':unit(0)},target_key='A')
    assert accepted['accepted'] is True and accepted['notification_recommended'] is True
    assert accepted['threshold']==.7254211227258719
    assert accepted['similarity_is_probability'] is False and accepted['push_sent'] is False
    assert mod.compute_decision(unit(0),{'A':unit(0)},operating_point='fpir10')['threshold']==.7070059653125683
    assert mod.compute_decision(unit(0),{},target_key='A')['similarity'] is None
    assert mod.compute_decision(unit(0),{'A':unit(0)},target_key='B')['notification_recommended'] is False
    with pytest.raises(mod.ProtocolError):mod.compute_decision(unit(0),{},operating_point='custom')
    with pytest.raises(TypeError):mod.THRESHOLDS['fpir5']=0.


def test_paired_metrics_count_wrong_known_as_both_fp_fn_and_keep_failures_separate():
    left=[prediction('q1','A',np.r_[.5,np.sqrt(.75),np.zeros(126)]),
          prediction('q2','B',unit(1)),prediction('q3','C',unit(0)),prediction('q4','D',unit(2))]
    right=[prediction('q1','A',unit(0),used='mean'),prediction('q2','B',unit(0),used='mean'),
           prediction('q3','C',unit(2),used='mean'),prediction('q4','D',unit(2),used='mean')]
    result=mod.summarize_paired(left,right,['A','B'],track_failures=[{'reason':'track_lost','tracker_id':3}])
    assert result['single_frame']['tp']==1 and result['single_frame']['fp']==2 and result['single_frame']['fn']==1
    assert result['single_frame']['f1']==.4 and result['single_frame']['mAP']==.75
    assert result['unit_embedding_mean']['f1']==.5 and result['unit_embedding_mean']['fpir']==0.
    assert result['paired_counts']['known_rescued_by_mean']==result['paired_counts']['known_lost_by_mean']==1
    assert result['paired_counts']['unknown_rescued_by_mean']==1
    assert result['track_failure_reason_counts']=={'track_lost':1}
    assert result['metrics_conditioned_on_eligible_reviewed_query_windows'] is True
    assert result['model_inference_calls']==0 and result['evaluable'] is True
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize('change',['endpoint','window','truth','attempt','single_used','mean_used',
                                  'threshold','accepted','ranks','mixed_points','tracker_truth'])
def test_unfair_or_tuned_paired_predictions_are_refused(change):
    left=[prediction('q1','A',unit(0)),prediction('q2','B',unit(1))]
    right=[prediction('q1','A',unit(0),used='mean'),prediction('q2','B',unit(1),used='mean')]
    if change=='endpoint':right[0]['endpoint_observation_id']='other'
    elif change=='window':right[0]['window_observation_ids']=['different','q1-b']
    elif change=='truth':right[0]['physical_annotation_key']='B'
    elif change=='attempt':right[0]['attempt_id']='other'
    elif change=='single_used':left[0]['used_observation_ids']=left[0]['window_observation_ids']
    elif change=='mean_used':right[0]['used_observation_ids']=['q1-b']
    elif change=='threshold':right[0]['threshold']=0.
    elif change=='accepted':right[0]['accepted']=False
    elif change=='ranks':right[0]['ranked_ids']=['A','A']
    elif change=='mixed_points':left[1]=prediction('q2','B',unit(1),point='fpir10');right[1]=prediction('q2','B',unit(1),point='fpir10',used='mean')
    else:left[0]['tracker_id']='A'
    with pytest.raises(mod.ProtocolError):mod.summarize_paired(left,right,['A','B'])


def test_empty_denominators_are_none_not_perfect_scores():
    result=mod.summarize_paired([],[],['A'])
    assert result['evaluable'] is False
    assert all(result['single_frame'][key] is None for key in ['top1','mAP','f1','fpir','fnir'])
    unknown=prediction('q1','C',unit(2));mean=prediction('q1','C',unit(2),used='mean')
    result=mod.summarize_paired([unknown],[mean],['A','B'])
    assert result['single_frame']['top1'] is None and result['single_frame']['fnir'] is None
    assert result['single_frame']['fpir']==0.
