"""video/ 순수 로직 테스트 — YOLO·모델·서버 없이 실행된다."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video.decision import AlertGate, DecisionConfig, TrackState, apply_result  # noqa: E402

cv2 = pytest.importorskip("cv2")
from video.search_client import SearchClient, SearchError, encode_crop  # noqa: E402


def res(recommended, top1=3, sim=0.8, accepted=None, sid="s"):
    return {"notification_recommended": recommended, "top1_id": top1, "similarity": sim,
            "accepted": recommended if accepted is None else accepted, "search_id": sid}


def test_match_needs_multiple_hits():
    tr, cfg = TrackState(first_t=0), DecisionConfig(min_votes=2)
    assert apply_result(tr, res(True, sid="a"), cfg, target_id=3) == "pending"
    assert apply_result(tr, res(True, sid="b"), cfg, target_id=3) == "MATCH"
    assert tr.last_hit_search_id == "b"
    # 판정 끝난 트랙은 더 이상 변하지 않음
    assert apply_result(tr, res(False), cfg, target_id=3) == "MATCH"
    assert tr.queries == 2


def test_low_hit_ratio_blocks_match_then_rejects():
    tr, cfg = TrackState(first_t=0), DecisionConfig(min_votes=2, min_hit_ratio=0.5, reject_after=6)
    seq = [False, False, False, True, True]          # 2/5 = 0.4 < 0.5
    states = [apply_result(tr, res(r, sim=0.7), cfg, target_id=3) for r in seq]
    assert states[-1] == "pending"
    assert apply_result(tr, res(False), cfg, target_id=3) == "reject"


def test_monitor_mode_never_matches_but_counts_candidates():
    tr, cfg = TrackState(first_t=0), DecisionConfig(reject_after=3)
    apply_result(tr, res(False, top1=5, accepted=True, sim=0.75), cfg)
    apply_result(tr, res(False, top1=5, accepted=True, sim=0.78), cfg)
    assert apply_result(tr, res(False, top1=7, accepted=False, sim=0.4), cfg) == "reject"
    assert tr.top_candidate() == 5 and tr.best_similarity == pytest.approx(0.78)


def test_empty_gallery_result_is_safe():
    tr = TrackState(first_t=0)
    apply_result(tr, {"top1_id": None, "similarity": None, "accepted": False,
                      "notification_recommended": False}, DecisionConfig(), target_id=1)
    assert tr.best_similarity is None and tr.queries == 1


def test_alert_gate_cooldown():
    g = AlertGate(30)
    assert g.allow(10) and not g.allow(25) and g.allow(41)


def test_encode_crop_respects_server_min_side():
    assert encode_crop(np.zeros((20, 100, 3), np.uint8)) is None
    data = encode_crop(np.zeros((64, 48, 3), np.uint8))
    assert data[:2] == b"\xff\xd8"


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def post(self, url, **kw):
        self.calls.append((url, kw))
        return self.responses.pop(0)


def test_client_retries_gallery_changed_once_and_sends_target():
    s = FakeSession([FakeResponse(409, {"reason": "gallery_changed"}),
                     FakeResponse(200, {"success": True, "top1_id": 1})])
    out = SearchClient("http://x/", session=s).search(b"jpg", target_carrier_id=1)
    assert out["top1_id"] == 1 and len(s.calls) == 2
    assert s.calls[0][0] == "http://x/search" and s.calls[0][1]["data"] == {"target_carrier_id": "1"}


def test_client_raises_with_server_reason():
    s = FakeSession([FakeResponse(422, {"reason": "protected_image", "detail": "보호"})])
    with pytest.raises(SearchError) as e:
        SearchClient(session=s).search(b"jpg")
    assert e.value.status == 422 and e.value.reason == "protected_image"
