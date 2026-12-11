"""video/ 순수 로직 테스트 — YOLO·모델·서버 없이 실행된다."""
from pathlib import Path
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # 저장소 루트
from video.decision import AlertGate, DecisionConfig, TrackState, apply_result  # noqa: E402

cv2 = pytest.importorskip("cv2")
from video.search_client import SearchClient, SearchError, encode_crop, to_result  # noqa: E402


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
        self.calls.append(("POST", url, kw))
        return self.responses.pop(0)

    def get(self, url, **kw):
        self.calls.append(("GET", url, kw))
        return self.responses.pop(0)


def match_body(carrier_id=3, sim=0.8, match=True, threshold=0.7254):
    return {"success": True, "match": match, "similarity": sim, "threshold": threshold,
            "carrier_id": carrier_id, "confidence": "high" if match else "low"}


def test_to_result_hit_only_when_accepted_and_top1_is_target():
    assert to_result(match_body(3, 0.8, True), 3)["notification_recommended"] is True
    assert to_result(match_body(5, 0.8, True), 3)["notification_recommended"] is False   # 남의 캐리어
    assert to_result(match_body(3, 0.7, False), 3)["notification_recommended"] is False  # threshold 미달
    r = to_result(match_body(5, 0.8, True))                                               # 모니터 모드
    assert r["accepted"] and r["top1_id"] == 5 and not r["notification_recommended"]


def test_search_posts_match_without_saving_notification():
    s = FakeSession([FakeResponse(200, match_body(3, 0.81, True))])
    out = SearchClient("http://x/", session=s).search(b"jpg", target_carrier_id=3)
    method, url, kw = s.calls[0]
    assert (method, url) == ("POST", "http://x/match")
    assert kw["data"] == {"save_notification": "false"}
    assert out["notification_recommended"] and out["similarity"] == 0.81


def test_search_raises_when_server_says_no_result():
    s = FakeSession([FakeResponse(200, {"success": False, "message": "등록된 캐리어가 없습니다. 먼저 등록하세요."})])
    with pytest.raises(SearchError) as e:
        SearchClient(session=s).search(b"jpg")
    assert e.value.reason == "no_result" and "등록된 캐리어가 없습니다" in e.value.detail


def test_search_raises_on_http_error():
    s = FakeSession([FakeResponse(500, {"detail": "boom"})])
    with pytest.raises(SearchError) as e:
        SearchClient(session=s).search(b"jpg")
    assert e.value.status == 500


def test_health_works_with_old_server_without_health_endpoint():
    s = FakeSession([FakeResponse(200, [{"carrier_id": 5}, {"carrier_id": 4}]),
                     FakeResponse(404, {"detail": "Not Found"})])
    h = SearchClient(session=s).health()
    assert h == {"threshold": None, "carriers": 2, "carrier_ids": [5, 4]}


def test_notify_sends_carrier_and_similarity():
    s = FakeSession([FakeResponse(200, {"success": True, "notified": True})])
    SearchClient("http://x", session=s).notify(3, 0.8123)
    method, url, kw = s.calls[0]
    assert url == "http://x/notify"
    assert kw["data"] == {"carrier_id": "3", "similarity": "0.8123", "confidence": "high"}


class FakeCap:
    """프레임을 빠르게 계속 내보내는 가짜 카메라."""
    def __init__(self, n):
        self.i, self.n = 0, n

    def read(self):
        import time
        time.sleep(0.001)
        if self.i >= self.n:
            return False, None
        self.i += 1
        return True, self.i

    def release(self):
        pass


def test_latest_frame_reader_skips_stale_frames_and_stops_at_end():
    import time
    pytest.importorskip("requests")
    from video.track_search import LatestFrameReader
    r = LatestFrameReader(FakeCap(200))
    ok, first = r.read()
    time.sleep(0.1)                      # 처리 지연 동안 카메라는 계속 프레임을 보냄
    ok, later = r.read()
    assert ok and later - first > 1      # 밀린 프레임은 건너뛰고 최신 프레임을 받음
    while ok:
        ok, _ = r.read(timeout=2)
    assert not ok                        # 스트림 끝나면 False


class SlowClient:
    """판정에 시간이 걸리는 가짜 서버 클라이언트."""
    def __init__(self, delay=0.2):
        self.delay = delay

    def search(self, jpeg, target):
        import time
        time.sleep(self.delay)
        if jpeg == b"bad":
            raise SearchError(200, "no_result", "이미지를 읽지 못했습니다.")
        return {"top1_id": target, "similarity": 0.8, "accepted": True, "notification_recommended": True}

    def notify(self, carrier_id, similarity):
        return {"success": True, "notified": True}


def test_async_judge_does_not_block_and_returns_results_later():
    import time
    from video.track_search import AsyncJudge
    j = AsyncJudge(SlowClient(0.2), target=3, max_inflight=2)
    t0 = time.perf_counter()
    j.submit_search(1, b"jpg")
    j.submit_search(2, b"bad")
    assert time.perf_counter() - t0 < 0.05          # 제출은 바로 끝남 (기다리지 않음)
    assert j.searches_full()                        # 동시 판정 2개 → 가득 참
    assert j.poll() == []                           # 아직 안 끝남
    out = sorted(j.close(timeout=2), key=lambda r: r[1])
    assert [(k, tid) for k, tid, *_ in out] == [("search", 1), ("search", 2)]
    assert out[0][2]["notification_recommended"] and out[0][3] is None
    assert isinstance(out[1][3], SearchError)       # 오류는 결과로 전달 (메인 스레드에서 처리)
    assert not j.searches_full()


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def _local(carriers, embed_vec, threshold=0.7254):
    from video.local_matcher import LocalMatcher
    s = FakeSession([FakeResponse(200, carriers) for _ in range(5)])
    return LocalMatcher("http://x", lambda img: embed_vec, threshold, gallery_refresh=1e9, session=s), s


def test_local_matcher_picks_top1_and_applies_threshold():
    a, b = _unit(np.eye(128)[0]), _unit(np.eye(128)[1])
    q = _unit(0.9 * np.eye(128)[0] + 0.1 * np.eye(128)[1])          # a 와 코사인 ≈ 0.994
    m, _ = _local([{"carrier_id": 7, "embedding": a.tolist()},
                   {"carrier_id": 8, "embedding": b.tolist()}], q)
    assert m.health()["carrier_ids"] == [7, 8]
    jpg = encode_crop(np.full((64, 64, 3), 128, np.uint8))
    r = m.search(jpg, target_carrier_id=7)
    assert r["top1_id"] == 7 and r["accepted"] and r["notification_recommended"]
    assert r["similarity"] == pytest.approx(float(a @ q))
    assert not m.search(jpg, target_carrier_id=8)["notification_recommended"]   # Top-1 이 남의 것
    m.threshold = 0.999                                                          # 기준 미달
    assert not m.search(jpg, target_carrier_id=7)["accepted"]


def test_local_matcher_skips_other_model_vectors_and_errors_when_empty():
    m, _ = _local([{"carrier_id": 1, "embedding": [0.1] * 512}], _unit(np.ones(128)))
    h = m.health()
    assert h["carriers"] == 0 and h["skipped_other_model"] == 1
    with pytest.raises(SearchError) as e:
        m.search(encode_crop(np.zeros((64, 64, 3), np.uint8)))
    assert "등록된 캐리어가 없습니다" in e.value.detail


def test_local_matcher_rejects_undecodable_image():
    m, _ = _local([{"carrier_id": 1, "embedding": _unit(np.ones(128)).tolist()}], _unit(np.ones(128)))
    with pytest.raises(SearchError) as e:
        m.search(b"not a jpeg")
    assert "이미지를 읽지 못했습니다" in e.value.detail


# ---------------- 브라우저 카메라 입력 (--source browser)
def test_browser_camera_receives_frames_and_checks_key():
    import socket
    import cv2
    import numpy as np
    import requests
    from video.browser_source import BrowserCamera

    with socket.socket() as s:                      # 빈 포트 찾기
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cam = BrowserCamera(port=port, host="127.0.0.1", key="secret", idle_timeout=1.0)
    try:
        base = f"http://127.0.0.1:{port}"
        assert "카메라 시작" in requests.get(base + "/", timeout=3).text
        img = np.zeros((90, 160, 3), np.uint8)
        img[:, :80] = 255
        jpeg = cv2.imencode(".jpg", img)[1].tobytes()

        r = requests.post(base + "/frame?k=wrong", data=jpeg, timeout=3)
        assert r.status_code == 403                 # 키가 다르면 거부
        assert cam.seq == 0

        cam.status["alert"] = "테스트 알림"
        r = requests.post(base + "/frame?k=secret", data=jpeg, timeout=3)
        assert r.status_code == 200 and r.json()["alert"] == "테스트 알림"
        ok, frame = cam.read()
        assert ok and frame.shape == (90, 160, 3)
        assert (cam.get(cv2.CAP_PROP_FRAME_WIDTH), cam.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (160, 90)

        assert requests.post(base + "/frame?k=secret", data=b"not a jpeg", timeout=3).status_code == 400
        t0 = time.perf_counter()
        ok, _ = cam.read()                          # 새 사진이 idle_timeout 동안 없으면 종료
        assert not ok and time.perf_counter() - t0 < 3
    finally:
        cam.release()


# ---------------- 시간 기준 거절 / 최근 판정 창
def _res(hit, sim=0.8, top1=26):
    return {"top1_id": top1, "similarity": sim, "accepted": hit, "notification_recommended": hit}


def test_reject_waits_for_min_seconds():
    cfg = DecisionConfig(min_votes=2, min_hit_ratio=0.5, reject_after=6, reject_min_sec=5.0, window=6)
    tr = TrackState(first_t=0.0)
    for i in range(8):                                  # 0.3초 간격으로 8번 miss → 2.1초: 아직 거절 X
        assert apply_result(tr, _res(False, 0.6), cfg, 26, now_t=i * 0.3) == "pending"
    assert apply_result(tr, _res(False, 0.6), cfg, 26, now_t=5.0) == "reject"


def test_recent_window_lets_late_hits_match():
    """화면에 들어오는 동안의 miss 6번 뒤에 hit 가 2번 나오면 MATCH (누적 비율 2/8 이어도)."""
    cfg = DecisionConfig(min_votes=2, min_hit_ratio=0.5, reject_after=6, reject_min_sec=5.0, window=4)
    tr = TrackState(first_t=0.0)
    for i in range(6):
        apply_result(tr, _res(False, 0.6), cfg, 26, now_t=i * 0.5)
    assert apply_result(tr, _res(True), cfg, 26, now_t=3.0) == "pending"
    assert apply_result(tr, _res(True), cfg, 26, now_t=3.5) == "MATCH"   # 최근 4개 중 2 hit = 0.5


def test_old_behaviour_without_time_options():
    cfg = DecisionConfig(min_votes=2, min_hit_ratio=0.5, reject_after=3)
    tr = TrackState(first_t=0.0)
    for _ in range(2):
        apply_result(tr, _res(False), cfg, 26)
    assert apply_result(tr, _res(False), cfg, 26) == "reject"


def test_judgment_log_writes_csv_and_names_crop(tmp_path):
    import csv as _csv
    from video.track_search import JudgmentLog
    log = JudgmentLog(str(tmp_path))
    tr = TrackState(first_t=0.0)
    log.submitted(3, b"\xff\xd8fakejpeg", 1.25)
    apply_result(tr, _res(True, 0.81), DecisionConfig(), 26, now_t=1.4)
    log.write(3, tr, _res(True, 0.81), 1.4, "")
    log.submitted(3, b"\xff\xd8x", 1.8)
    log.drop(3)                                          # 판정 실패 → 임시 크롭 삭제
    log.close()
    rows = list(_csv.DictReader(open(tmp_path / "judgments.csv", encoding="utf-8-sig")))
    assert len(rows) == 1 and rows[0]["track"] == "3" and rows[0]["hit"] == "True"
    assert sorted(os.listdir(tmp_path / "crops")) == ["t3_01_1.2s_0.810_hit.jpg"]


def test_browser_stop_button_ends_reading():
    import socket
    import requests
    from video.browser_source import BrowserCamera
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cam = BrowserCamera(port=port, host="127.0.0.1", key="k1")
    try:
        assert requests.post(f"http://127.0.0.1:{port}/stop?k=bad", timeout=3).status_code == 403
        assert requests.post(f"http://127.0.0.1:{port}/stop?k=k1", timeout=3).json() == {"stopped": True}
        ok, _ = cam.read()
        assert not ok and cam.stop_requested
    finally:
        cam.release()


def test_browser_session_reset_accepts_same_link_again():
    import socket
    import cv2
    import requests
    from video.browser_source import BrowserCamera
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cam = BrowserCamera(port=port, host="127.0.0.1", key="k2")
    url = f"http://127.0.0.1:{port}"
    jpeg = cv2.imencode(".jpg", np.zeros((40, 40, 3), np.uint8))[1].tobytes()
    try:
        requests.post(f"{url}/frame?k=k2", data=jpeg, timeout=3)
        assert cam.read()[0]
        requests.post(f"{url}/stop?k=k2", timeout=3)
        assert cam.read()[0] is False                                 # 세션 1 끝
        assert requests.post(f"{url}/frame?k=k2", data=jpeg, timeout=3).json().get("stopped")
        cam.reset_session()                                           # 같은 서버·키 유지
        assert not cam.wait_first_frame(timeout=0.2)                  # 아직 새 사진 없음
        r = requests.post(f"{url}/frame?k=k2", data=jpeg, timeout=3).json()
        assert not r.get("stopped") and cam.wait_first_frame(timeout=1)
        assert cam.read()[0]                                          # 세션 2 이어서
    finally:
        cam.release()
