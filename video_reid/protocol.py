"""Time-separated, visually reviewed video-proxy Re-ID evaluation helpers.

This module does not decode a video, run a detector/embedder, fit a threshold,
modify research inputs, or equate a tracker ID with a physical identity.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import re
from types import MappingProxyType

import numpy as np
from PIL import Image

SCHEMA = 'carrier-phase12-video-proxy-review-v1'
LABEL_SCOPE = 'same_video_observed_object_continuity_proxy'
CHECKPOINT_SHA256 = '97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973'
THRESHOLDS = MappingProxyType({'fpir5':0.7254211227258719, 'fpir10':0.7070059653125683})
_SHA = re.compile(r'[0-9a-f]{64}\Z')
_HASH64 = re.compile(r'[0-9a-f]{16}\Z')


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class TemporalProtocol:
    """Policy v2: >=.5s enrollment and >=1s later, score-free Query crops.

    The short same-video gap is a temporal proxy, not capture independence.
    Policy v1 used 3s; its source and experiment policy remain archived before
    this source-duration adjustment, made before any Last2 inference or scores.
    """
    registration_gap_seconds: float = .5
    query_gap_seconds: float = 1.
    near_hash_distance: int = 4

    def __post_init__(self):
        if (not _finite(self.registration_gap_seconds) or self.registration_gap_seconds < .5
                or not _finite(self.query_gap_seconds) or self.query_gap_seconds < 1
                or type(self.near_hash_distance) is not int or not 0 <= self.near_hash_distance <= 64):
            raise ProtocolError('Temporal gaps must preserve >=.5s registration and >=1s Query separation')

    @property
    def metadata(self):
        return {'schema':'phase12-temporal-selection-v2', **asdict(self),
            'checkpoint_sha256':CHECKPOINT_SHA256, 'thresholds':dict(THRESHOLDS),
            'hash_near_rule':'pHash64 OR dHash64 Hamming distance <= limit; conservative heuristic, not physical identity',
            'query_time_rule':'timestamp >= registration_end_seconds + query_gap_seconds',
            'timing_scope':'same_video_temporal_proxy_not_independent_capture',
            'selection_uses_model_scores':False, 'threshold_tuning_allowed':False,
            'label_scope':LABEL_SCOPE,'independent_physical_identity_verified':False}


def json_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                    separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def _text(value):
    return isinstance(value,str) and bool(value.strip()) and value==value.strip()


def _integer(value,minimum=0):
    return type(value) is int and value>=minimum


def hamming64(left,right):
    if not isinstance(left,str) or not isinstance(right,str) or not _HASH64.fullmatch(left) or not _HASH64.fullmatch(right):
        raise ProtocolError('Expected lowercase 16-hex perceptual hashes')
    return (int(left,16)^int(right,16)).bit_count()


@lru_cache(maxsize=1)
def _dct32():
    index=np.arange(32,dtype=np.float64)
    coefficients=np.cos(np.pi*(2*index[None,:]+1)*index[:,None]/64)
    coefficients[0]*=1/math.sqrt(2)
    return coefficients*math.sqrt(2/32)


def _bits_hex(bits):
    value=0
    for bit in np.ravel(bits):value=(value<<1)|int(bool(bit))
    return f'{value:016x}'


def crop_fingerprints(image):
    """Return display-independent RGB identity and deterministic 64-bit hashes.

    pHash uses an orthonormal DCT-II of 32x32 luminance, upper8x8 excluding
    the DC coefficient from its median and clearing its first bit. dHash compares
    adjacent columns of9x8 luminance. They do not certify real-world identity.
    """
    if not isinstance(image,Image.Image) or image.mode!='RGB' or min(image.size)<1:
        raise ProtocolError('Fingerprinting requires an already oriented representative RGB crop')
    digest=hashlib.sha256(f'RGB:{image.width}:{image.height}:'.encode('ascii'))
    digest.update(image.tobytes())
    luminance=image.convert('L')
    try:
        small=luminance.resize((32,32),Image.Resampling.LANCZOS)
        difference=luminance.resize((9,8),Image.Resampling.LANCZOS)
        try:
            values=np.asarray(small,dtype=np.float64)
            frequencies=(_dct32()@values@_dct32().T)[:8,:8]
            bits=frequencies>np.median(frequencies.ravel()[1:])
            bits[0,0]=False
            dhash=np.asarray(difference,dtype=np.int16)
            return {'crop_pixel_sha256':digest.hexdigest(),'phash64':_bits_hex(bits),
                    'dhash64':_bits_hex(dhash[:,1:]>dhash[:,:-1])}
        finally:small.close();difference.close()
    finally:luminance.close()


def duplicate_details(left,right,protocol=TemporalProtocol()):
    for row in (left,right):
        if (not isinstance(row,dict) or any(not isinstance(row.get(k),str) or not _SHA.fullmatch(row[k])
                for k in ('crop_raw_sha256','crop_pixel_sha256'))):
            raise ProtocolError('Duplicate checks require bound crop raw/pixel hashes')
    phash=hamming64(left.get('phash64'),right.get('phash64'))
    dhash=hamming64(left.get('dhash64'),right.get('dhash64'))
    raw=left['crop_raw_sha256']==right['crop_raw_sha256']
    pixels=left['crop_pixel_sha256']==right['crop_pixel_sha256']
    return {'raw_equal':raw,'pixel_equal':pixels,'phash_distance':phash,'dhash_distance':dhash,
            'is_near':raw or pixels or phash<=protocol.near_hash_distance or dhash<=protocol.near_hash_distance}


def near_duplicate(left,right,protocol=TemporalProtocol()):
    return duplicate_details(left,right,protocol)['is_near']


def validate_manifest(manifest,protocol=TemporalProtocol()):
    """Check explicit visual-review provenance, never the truth of its claims."""
    if (not isinstance(manifest,dict) or manifest.get('schema')!=SCHEMA
            or manifest.get('reviewer_kind')!='assistant_visual_review'
            or manifest.get('label_scope')!=LABEL_SCOPE
            or not _text(manifest.get('review_notes'))
            or not isinstance(manifest.get('video_sha256'),str) or not _SHA.fullmatch(manifest['video_sha256'])
            or not _finite(manifest.get('fps')) or manifest['fps']<=0
            or not _integer(manifest.get('frame_count'),1)
            or not _finite(manifest.get('duration_seconds')) or manifest['duration_seconds']<=0
            or not _finite(manifest.get('registration_end_seconds'))
            or not 0<=manifest['registration_end_seconds']<manifest['duration_seconds']):
        raise ProtocolError('Expected explicit video identity, timing cutoff and separate visual-review provenance')
    rows=manifest.get('rows')
    if not isinstance(rows,list) or not rows:
        raise ProtocolError('A reviewed manifest cannot be empty')
    ids=set();frame_times={};coordinates=set()
    for row in rows:
        if not isinstance(row,dict):raise ProtocolError('Observation must be an object')
        key=row.get('physical_annotation_key');track=row.get('tracker_id')
        if (not _text(row.get('observation_id')) or row['observation_id'] in ids
                or not _text(key) or (track is not None and key==str(track))
                or re.fullmatch(r'(?:track|tracker)[-_ ]?\d+',key,re.I)
                or row.get('video_sha256')!=manifest['video_sha256']
                or not _integer(row.get('frame_index')) or row['frame_index']>=manifest['frame_count']
                or not _finite(row.get('timestamp_seconds'))
                or not 0<=row['timestamp_seconds']<=manifest['duration_seconds']
                or not _integer(row.get('frame_width'),1) or not _integer(row.get('frame_height'),1)
                or not _text(row.get('visual_features')) or not _text(row.get('continuity_evidence'))):
            raise ProtocolError('Observation needs an independent visual annotation key, evidence, video/frame/time and dimensions')
        evidence=row.get('review_evidence_frames')
        if (not isinstance(evidence,list) or not evidence
                or any(not _integer(f) or f>=manifest['frame_count'] for f in evidence)
                or len(evidence)!=len(set(evidence))):
            raise ProtocolError('Visual continuity needs explicit inspected-frame evidence')
        box=row.get('bbox_xyxy')
        if (not isinstance(box,(list,tuple)) or len(box)!=4 or any(not _finite(v) for v in box)
                or not 0<=box[0]<box[2]<=row['frame_width']
                or not 0<=box[1]<box[3]<=row['frame_height']):
            raise ProtocolError('Crop box must be finite, ordered and inside its frame')
        duplicate_details(row,row,protocol)
        coordinate=(row['frame_index'],tuple(box))
        if coordinate in coordinates:raise ProtocolError('One observed box cannot receive two truth labels')
        coordinates.add(coordinate);ids.add(row['observation_id'])
        prior=frame_times.setdefault(row['frame_index'],row['timestamp_seconds'])
        if abs(prior-row['timestamp_seconds'])>1e-6:raise ProtocolError('Same frame has conflicting timestamps')
    ordered=sorted(frame_times.items())
    if any(a[1]>b[1] for a,b in zip(ordered,ordered[1:])):
        raise ProtocolError('Frame timestamps must be monotonic; VFR timings are otherwise preserved')
    try:json_digest(manifest)
    except (ValueError,TypeError) as exc:raise ProtocolError('Manifest must be finite JSON') from exc
    return {'schema':'phase12-reviewed-manifest-check-v1','manifest_sha256':json_digest(manifest),
        'observations':len(rows),'physical_annotation_keys':len({r['physical_annotation_key'] for r in rows}),
        'tracker_id_is_ground_truth':False,'reviewer_kind':'assistant_visual_review',
        'independent_physical_identity_verified':False,'model_inference_calls':0}


def select_temporal_candidates(manifest,protocol=TemporalProtocol()):
    """Select earliest eligible registration pair and a fixed later Query cohort."""
    verified=validate_manifest(manifest,protocol)
    rows=sorted(manifest['rows'],key=lambda r:(r['timestamp_seconds'],r['frame_index'],r['observation_id']))
    end=manifest['registration_end_seconds'];query_start=end+protocol.query_gap_seconds
    keys=sorted({r['physical_annotation_key'] for r in rows})
    gallery={};identity_exclusions=[]
    for key in keys:
        early=[r for r in rows if r['physical_annotation_key']==key and r['timestamp_seconds']<=end]
        pair=None
        for a_index,a in enumerate(early):
            for b in early[a_index+1:]:
                if (b['timestamp_seconds']-a['timestamp_seconds']>=protocol.registration_gap_seconds
                        and not near_duplicate(a,b,protocol)):
                    pair=[a,b];break
            if pair is not None:break
        if pair is None:
            identity_exclusions.append({'physical_annotation_key':key,
                'scope':'not_enrolled_in_Gallery','reason':'no_two_time_separated_nonduplicate_early_crops',
                'early_crop_count':len(early)})
        else:gallery[key]=[r['observation_id'] for r in pair]
    by_id={r['observation_id']:r for r in rows}
    registration_ids=[identity for key in gallery for identity in gallery[key]]
    registration=[by_id[identity] for identity in registration_ids]
    queries=[];unused=[]
    for row in rows:
        if row['observation_id'] in registration_ids:continue
        reason=None;comparison=None
        if row['timestamp_seconds']<query_start:
            reason='inside_registration_window_or_temporal_gap'
        else:
            for enrolled in registration:
                detail=duplicate_details(row,enrolled,protocol)
                if detail['is_near']:
                    reason=('registration_raw_duplicate' if detail['raw_equal'] else
                            'registration_pixel_duplicate' if detail['pixel_equal'] else 'registration_near_duplicate')
                    comparison={'registration_observation_id':enrolled['observation_id'],**detail}
                    break
        if reason is None:queries.append(row['observation_id'])
        else:unused.append({'observation_id':row['observation_id'],'reason':reason,'duplicate_check':comparison})
    known=[identity for identity in queries if by_id[identity]['physical_annotation_key'] in gallery]
    unknown=[identity for identity in queries if by_id[identity]['physical_annotation_key'] not in gallery]
    for key in gallery:
        if not any(by_id[identity]['physical_annotation_key']==key for identity in known):
            identity_exclusions.append({'physical_annotation_key':key,'scope':'no_Known_query_metric',
                'reason':'no_later_nonduplicate_reviewed_Query','Gallery_identity_retained':True})
    return {'schema':'phase12-temporal-candidates-v1','manifest_sha256':verified['manifest_sha256'],
        'protocol':protocol.metadata,'registration_end_seconds':end,'query_start_seconds':query_start,
        'gallery':gallery,'registration_observation_ids':registration_ids,'query_observation_ids':queries,
        'known_query_observation_ids':known,'unknown_query_observation_ids':unknown,
        'unused_observations':unused,'identity_exclusions':identity_exclusions,
        'counts':{'reviewed_crops':len(rows),'gallery_identities':len(gallery),
                  'registration_crops':len(registration_ids),'query_crops':len(queries),
                  'known_query_crops':len(known),'unknown_query_crops':len(unknown),'unused_crops':len(unused)},
        'evaluable':bool(gallery and queries),
        'cohort_sha256':json_digest([by_id[identity] for identity in queries]),
        'unknown_definition':'reviewed visual annotation key absent from this Gallery, not a newly independent physical identity',
        'no_training_or_threshold_tuning':True}


def _unit(value):
    raw=np.asarray(value)
    if raw.shape!=(128,) or raw.dtype.kind not in 'fiu' or np.iscomplexobj(raw):
        raise ProtocolError('Expected a real normalized 128-dimensional embedding')
    vector=raw.astype(np.float64)
    norm=float(np.linalg.norm(vector))
    if not np.isfinite(vector).all() or not math.isfinite(norm) or abs(norm-1.)>2e-5:
        raise ProtocolError('Expected a finite unit128 embedding')
    return vector/norm


def aggregate_vectors(values):
    """Mean of the supplied unit128 endpoints, then L2-normalize; no selection."""
    raw=np.asarray(values)
    if raw.ndim!=2 or raw.shape[1]!=128 or raw.shape[0]<1:
        raise ProtocolError('Aggregation requires one or more unit128 embeddings')
    mean=np.stack([_unit(row) for row in raw]).mean(axis=0)
    norm=float(np.linalg.norm(mean))
    if not math.isfinite(norm) or norm<=1e-12:
        raise ProtocolError('Supplied endpoints cancel to an unstable aggregate')
    return (mean/norm).astype(np.float32)


def compute_decision(query_vector,gallery_vectors,*,operating_point='fpir5',target_key=None):
    """Fixed Phase11 Score-only values; never tune against this video."""
    if operating_point not in THRESHOLDS:raise ProtocolError('Expected fixed fpir5 or fpir10 operating point')
    query=_unit(query_vector)
    if not isinstance(gallery_vectors,dict) or any(not _text(k) for k in gallery_vectors):
        raise ProtocolError('Gallery must map explicit annotation keys to unit128 prototypes')
    if target_key is not None and not _text(target_key):raise ProtocolError('Invalid target annotation key')
    scores=[(key,float(np.clip(query@_unit(value),-1.,1.))) for key,value in gallery_vectors.items()]
    ordered=sorted(scores,key=lambda item:(-item[1],item[0]))
    threshold=THRESHOLDS[operating_point]
    winner,score=ordered[0] if ordered else (None,None)
    accepted=score is not None and score>=threshold
    return {'operating_point':operating_point,'threshold':threshold,'method':'score_only',
        'top1_id':winner,'similarity':score,'accepted':accepted,
        'ranked_ids':[key for key,_ in ordered],
        'notification_recommended':bool(accepted and target_key is not None and winner==target_key),
        'push_sent':False,'development_only':True,'similarity_is_probability':False,
        'current_gallery_fpir_guaranteed':False,'gallery_size':len(scores)}


def _prediction(row,gallery_keys):
    if (not isinstance(row,dict) or not _text(row.get('attempt_id'))
            or not _text(row.get('physical_annotation_key'))
            or not _text(row.get('endpoint_observation_id'))):
        raise ProtocolError('Evaluation needs reviewed truth and an explicit shared Query endpoint')
    window=row.get('window_observation_ids');used=row.get('used_observation_ids')
    if (not isinstance(window,list) or not window or any(not _text(x) for x in window)
            or len(window)!=len(set(window)) or window[-1]!=row['endpoint_observation_id']
            or not isinstance(used,list) or not used or any(x not in window for x in used)
            or len(used)!=len(set(used))):
        raise ProtocolError('A Query window must be fixed, unique and end at its common endpoint')
    name=row.get('operating_point')
    ranked=row.get('ranked_ids')
    if (name not in THRESHOLDS or row.get('threshold')!=THRESHOLDS[name]
            or row.get('method')!='score_only' or type(row.get('accepted')) is not bool
            or not isinstance(ranked,list) or any(not _text(x) for x in ranked)
            or len(ranked)!=len(gallery_keys) or set(ranked)!=set(gallery_keys)):
        raise ProtocolError('Predictions must retain fixed Score-only policy and complete Gallery ranks')
    score=row.get('similarity');top=row.get('top1_id')
    if gallery_keys:
        if not _finite(score) or not -1<=score<=1 or top!=ranked[0] or row['accepted']!=(score>=THRESHOLDS[name]):
            raise ProtocolError('Stored score, rank or fixed threshold acceptance differs')
    elif score is not None or top is not None or row['accepted']:
        raise ProtocolError('An empty Gallery cannot accept or supply similarity')
    if row.get('tracker_id') is not None and row['physical_annotation_key']==str(row['tracker_id']):
        raise ProtocolError('Tracker ID cannot substitute for visual truth')


def _metrics(rows,gallery_keys):
    known=[r for r in rows if r['physical_annotation_key'] in gallery_keys]
    unknown=[r for r in rows if r['physical_annotation_key'] not in gallery_keys]
    hit=lambda r:r['top1_id']==r['physical_annotation_key']
    tp=sum(r['accepted'] and hit(r) for r in known)
    wrong=sum(r['accepted'] and not hit(r) for r in known)
    ua=sum(r['accepted'] for r in unknown)
    nk,nu=len(known),len(unknown);fp=wrong+ua;fn=nk-tp
    ap=[1./(r['ranked_ids'].index(r['physical_annotation_key'])+1) for r in known]
    return {'query_windows':len(rows),'known_windows':nk,'unknown_windows':nu,
        'top1':sum(hit(r) for r in known)/nk if nk else None,'mAP':sum(ap)/nk if nk else None,
        'tp':tp,'fp':fp,'fn':fn,'tn':nu-ua,'known_misidentified':wrong,
        'known_rejected':nk-tp-wrong,'unknown_accepted':ua,
        'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        'fpir':ua/nu if nu else None,'fnir':fn/nk if nk else None}


def summarize_paired(single,mean,gallery_keys,*,track_failures=()):
    """Compare final-frame vs mean on identical windows/endpoints and truth.

    Detection/tracking failures are listed separately: Re-ID rates are conditional
    on eligible reviewed Query windows, not end-to-end airport performance.
    """
    if (not isinstance(single,list) or not isinstance(mean,list) or len(single)!=len(mean)
            or not isinstance(gallery_keys,(list,tuple)) or any(not _text(x) for x in gallery_keys)
            or len(gallery_keys)!=len(set(gallery_keys))):
        raise ProtocolError('Paired evaluation requires two aligned lists and explicit Gallery keys')
    attempts=set();operating_point=None
    for left,right in zip(single,mean):
        _prediction(left,gallery_keys);_prediction(right,gallery_keys)
        binding=('attempt_id','physical_annotation_key','endpoint_observation_id','window_observation_ids','operating_point')
        if any(left[k]!=right[k] for k in binding) or left['attempt_id'] in attempts:
            raise ProtocolError('Single and mean must use identical unique Query windows, endpoints and visual truth')
        if (left['used_observation_ids']!=[left['endpoint_observation_id']]
                or right['used_observation_ids']!=right['window_observation_ids']):
            raise ProtocolError('Single uses the common final frame; mean uses the same full predeclared window')
        if operating_point is not None and left['operating_point']!=operating_point:
            raise ProtocolError('Summarize each fixed operating point separately')
        operating_point=left['operating_point'];attempts.add(left['attempt_id'])
    if (not isinstance(track_failures,(list,tuple)) or any(not isinstance(f,dict) or not _text(f.get('reason')) for f in track_failures)):
        raise ProtocolError('Track failures require explicit reason metadata')
    try:json_digest(track_failures)
    except (ValueError,TypeError) as exc:raise ProtocolError('Failure records must be finite JSON') from exc
    lmetrics,rmetrics=_metrics(single,gallery_keys),_metrics(mean,gallery_keys)
    counts=Counter()
    for left,right in zip(single,mean):
        known=left['physical_annotation_key'] in gallery_keys
        if known:
            a=left['accepted'] and left['top1_id']==left['physical_annotation_key']
            b=right['accepted'] and right['top1_id']==right['physical_annotation_key']
            counts['known_correct_both' if a and b else 'known_rescued_by_mean' if b else 'known_lost_by_mean' if a else 'known_failed_both']+=1
        else:
            a,b=left['accepted'],right['accepted']
            counts['unknown_accepted_both' if a and b else 'unknown_newly_accepted_by_mean' if b else 'unknown_rescued_by_mean' if a else 'unknown_rejected_both']+=1
    keys=('known_correct_both','known_rescued_by_mean','known_lost_by_mean','known_failed_both',
          'unknown_accepted_both','unknown_newly_accepted_by_mean','unknown_rescued_by_mean','unknown_rejected_both')
    return {'schema':'phase12-paired-query-aggregation-v1','operating_point':operating_point,
        'evaluable':bool(single and gallery_keys),
        'single_frame':lmetrics,'unit_embedding_mean':rmetrics,'paired_counts':{key:counts[key] for key in keys},
        'track_failures':list(track_failures),'track_failure_reason_counts':dict(Counter(f['reason'] for f in track_failures)),
        'cohort_sha256':json_digest([{key:r[key] for key in ('attempt_id','physical_annotation_key','endpoint_observation_id','window_observation_ids')} for r in single]),
        'metrics_conditioned_on_eligible_reviewed_query_windows':True,
        'label_scope':LABEL_SCOPE,'tracker_id_is_ground_truth':False,
        'unknown_definition':'visual key not in this Gallery; not newly independent identity truth',
        'score_threshold_tuning_performed':False,'model_inference_calls':0,'push_sent':False}
