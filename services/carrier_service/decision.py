"""Immutable development Score-only decisions from the Phase 9 Validation lock.

No model execution, Test input, calibration, margin rule or push transport lives
here. The original Validation operating target is not a service FPIR guarantee.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
POLICY_SHA256 = '397a909a41d71bdf4c347f033d27a9b1796090a6a218c590d84480eed96499ba'
CHECKPOINT_SHA256 = '97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973'
DATASET_LOCK_SHA256 = '519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3'
POLICY_RELATIVE_PATH = 'experiments/phase9-multigallery-2026-11-18/development-registration-policy-lock.json'
THRESHOLDS = MappingProxyType({'fpir5': 0.7254211227258719, 'fpir10': 0.7070059653125683})
TARGETS = MappingProxyType({'fpir5': .05, 'fpir10': .10})
EMBEDDING_DIM = 128


class DecisionPolicyError(ValueError):
    pass


def validate_policy_payload(value):
    """Check exact conditions; do not select an operating point from outcomes."""
    if not isinstance(value, dict):
        raise DecisionPolicyError('Development policy must be a JSON object')
    if (value.get('schema') != 'phase9-development-registration-policy-v1'
            or value.get('status') != 'VALIDATION_DEVELOPMENT_ONLY'
            or value.get('model') != {'family': 'last2', 'seed': 42, 'epoch': 3,
                                     'checkpoint_sha256': CHECKPOINT_SHA256}
            or value.get('dataset_lock_sha256') != DATASET_LOCK_SHA256
            or value.get('next_independent_validation_candidate') != 'reduced_mean2'
            or value.get('primary_rejection') != 'score_only'
            or value.get('margin_use') != 'control_only'
            or type(value.get('matched_known_queries')) is not int or value['matched_known_queries'] != 94
            or type(value.get('matched_unknown_queries')) is not int or value['matched_unknown_queries'] != 60
            or value.get('production_recommended') is not False):
        raise DecisionPolicyError('Fixed model or Validation development policy differs')
    model = value['model']
    if type(model.get('seed')) is not int or type(model.get('epoch')) is not int:
        raise DecisionPolicyError('Fixed seed/epoch must be integers')
    points = value.get('development_operating_points')
    if not isinstance(points, list) or len(points) != 2:
        raise DecisionPolicyError('Expected exactly the two Validation operating points')
    for point, name in zip(points, ('fpir5', 'fpir10')):
        if (not isinstance(point, dict) or point.get('fpir_limit') != TARGETS[name]
                or point.get('score_threshold') != THRESHOLDS[name]
                or type(point.get('margin_threshold')) not in (int, float)
                or point['margin_threshold'] != 0.):
            raise DecisionPolicyError('Validation Score-only thresholds changed')


def _load_policy(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise DecisionPolicyError('Pinned Validation policy file is missing or unsafe')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != POLICY_SHA256:
        raise DecisionPolicyError('Pinned Validation policy SHA differs')
    value = json.loads(raw)
    validate_policy_payload(value)
    if path.read_bytes() != raw:
        raise DecisionPolicyError('Validation policy changed during read')


def _unit_vector(value, description):
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise DecisionPolicyError(description + ' must be a 128-dimensional unit vector') from exc
    if (raw.shape != (EMBEDDING_DIM,) or np.iscomplexobj(raw)
            or raw.dtype.kind not in 'fiu'):
        raise DecisionPolicyError(description + ' must be a numeric 128-dimensional unit vector')
    vector = raw.astype(np.float64)
    if not np.isfinite(vector).all():
        raise DecisionPolicyError(description + ' must be finite')
    scale = float(np.max(np.abs(vector)))
    if scale == 0 or scale > 1.00002:
        raise DecisionPolicyError(description + ' must have unit norm')
    scaled = vector / scale
    scaled_norm = float(np.linalg.norm(scaled))
    norm = scale * scaled_norm
    if not np.isclose(norm, 1., atol=2e-5, rtol=0):
        raise DecisionPolicyError(description + ' must have unit norm')
    return scaled / scaled_norm


def _carrier_id(value):
    if type(value) is not int or value < 1:
        raise DecisionPolicyError('Carrier IDs must be positive integers')
    return value


@dataclass(frozen=True, init=False)
class DevelopmentPolicy:
    _operating_point: str

    def __init__(self, repository_root=ROOT, operating_point='fpir5'):
        if not isinstance(operating_point, str) or operating_point not in THRESHOLDS:
            raise DecisionPolicyError('Operating point must be fpir5 or fpir10')
        _load_policy(Path(repository_root) / POLICY_RELATIVE_PATH)
        object.__setattr__(self, '_operating_point', operating_point)

    @property
    def operating_point(self):
        return self._operating_point

    @property
    def threshold(self):
        return THRESHOLDS[self._operating_point]

    @property
    def metadata(self):
        return {'policy_version': 'phase9-mean2-score-only-development-v1',
                'policy_sha256': POLICY_SHA256, 'checkpoint_sha256': CHECKPOINT_SHA256,
                'operating_point': self.operating_point, 'threshold': self.threshold,
                'validation_fpir_target': TARGETS[self.operating_point],
                'validation_gallery_id_count': 64, 'validation_known_query_count': 94,
                'validation_unknown_query_count': 60,
                'development_only': True, 'production_ready': False,
                'score_type': 'cosine_similarity', 'similarity_is_probability': False,
                'current_gallery_fpir_guaranteed': False,
                'gallery_changes_require_separate_calibration': True,
                'notification_transport_enabled': False}

    def decide(self, query_vector, gallery_records, target_carrier_id=None):
        query = _unit_vector(query_vector, 'Query embedding')
        if target_carrier_id is not None:
            _carrier_id(target_carrier_id)
        if not isinstance(gallery_records, (list, tuple)):
            raise DecisionPolicyError('Gallery must be an explicit snapshot of carrier records')
        records = []
        ids = set()
        for record in gallery_records:
            if not isinstance(record, Mapping) or 'carrier_id' not in record or 'embedding' not in record:
                raise DecisionPolicyError('Gallery record requires carrier_id and embedding')
            carrier_id = _carrier_id(record['carrier_id'])
            if carrier_id in ids:
                raise DecisionPolicyError('Gallery IDs must be unique')
            ids.add(carrier_id)
            prototype = _unit_vector(record['embedding'], 'Gallery prototype')
            score = float(np.clip(query @ prototype, -1., 1.))
            records.append((carrier_id, score))
        base = {'threshold': self.threshold, 'operating_point': self.operating_point,
                'development_only': True, 'push_sent': False, 'gallery_size': len(records)}
        if not records:
            return {**base, 'top1_id': None, 'similarity': None, 'accepted': False,
                    'notification_recommended': False, 'reason': 'gallery_empty',
                    'notification_reason': 'no_registered_carriers'}
        winner, score = min(records, key=lambda pair: (-pair[1], pair[0]))
        accepted = score >= self.threshold
        if not accepted:
            notification_reason = 'candidate_rejected'
        elif target_carrier_id is None:
            notification_reason = 'target_not_specified'
        elif target_carrier_id not in ids:
            notification_reason = 'target_not_registered'
        elif winner != target_carrier_id:
            notification_reason = 'accepted_different_carrier'
        else:
            notification_reason = 'accepted_target_match'
        return {**base, 'top1_id': winner, 'similarity': score, 'accepted': accepted,
                'notification_recommended': accepted and target_carrier_id is not None and winner == target_carrier_id,
                'reason': 'accepted_at_development_threshold' if accepted else 'below_development_threshold',
                'notification_reason': notification_reason}
