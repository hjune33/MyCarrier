"""영상/카메라 → 캐리어 탐지·추적 → 트랙별 크롭을 서버 /match 로 판정 → 내 캐리어면 알림.

파이프라인
  1) YOLO + ByteTrack : 프레임마다 캐리어 탐지, 같은 캐리어에 같은 트랙 ID
  2) 크롭 선택         : 트랙마다 stride 프레임 간격, conf ≥ search_conf, 화면 가장자리에 잘리지 않은 박스
  3) 서버 판정         : 크롭을 POST /match (고정 Last2 DINOv2 모델이 서버에서 임베딩·threshold 판정)
                         save_notification=false 라서 크롭마다 알림이 쌓이지 않음
                         백그라운드 작업자가 처리 → 판정을 기다리는 동안에도 탐지·추적은 계속됨
  4) 트랙 단위 집계    : hit(threshold 수락 + Top-1 = 내 캐리어)가 여러 번 쌓여야 MATCH (video/decision.py)
  5) 알림              : POST /notify 로 알림 1건 저장(앱 알림 탭) + 콘솔/맥 알림/webhook, 쿨다운으로 중복 방지

먼저 앱에서 내 캐리어를 등록해 carrier_id 를 확인한다 (서버 GET /carriers 로도 확인 가능).

사용법 (저장소 루트에서)
  python -m video.track_search --source 수취대.mp4 --target 3
  python -m video.track_search --source http://192.168.0.5:8080/video --target 3 --show   # 안드로이드 폰(IP Webcam)
  python -m video.track_search --source 0 --target 3 --show                               # 맥 웹캠
  python -m video.track_search --source 수취대.mp4                                          # target 없이: 후보만 집계
  python -m video.track_search --source http://192.168.0.5:8080/video --target 3 --show --local-model
      # 맥 판정 모드: 판정을 이 PC(MPS)에서 → 1회 수십 ms. 가중치(MyCarrier/carrier_model/weights) 필요
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait

import cv2
import numpy as np
import requests

from video.decision import AlertGate, DecisionConfig, TrackState, apply_result
from video.search_client import SearchClient, SearchError, encode_crop

HERE = os.path.dirname(os.path.abspath(__file__))
COCO_LUGGAGE = [24, 26, 28]   # backpack, handbag, suitcase


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True,
                   help="영상 파일 / 카메라 번호(0) / 스트림 URL (http://폰IP:8080/video, rtsp://...) / "
                        "browser (아무 폰이나 링크를 열면 카메라가 됨)")
    p.add_argument("--browser-port", type=int, default=8765, help="--source browser 일 때 이 PC에서 열 포트")
    p.add_argument("--no-tunnel", action="store_true",
                   help="--source browser 에서 https 터널(cloudflared)을 쓰지 않음 (같은 와이파이 + localhost 테스트용)")
    p.add_argument("--server", default=os.environ.get("MYCARRIER_SERVER", "http://127.0.0.1:8000"))
    p.add_argument("--target", default=None,
                   help="알림 받을 등록 carrier_id, 또는 latest (가장 최근 등록한 캐리어를 자동으로 따라감). "
                        "없으면 모니터 모드: 알림 없이 후보만 집계")
    p.add_argument("--yolo", default="yolo11m.pt")
    p.add_argument("--classes", type=int, nargs="+", default=COCO_LUGGAGE)
    p.add_argument("--conf", type=float, default=0.15, help="YOLO 탐지 신뢰도")
    p.add_argument("--search-conf", type=float, default=0.3, help="이 신뢰도 이상 박스만 서버 검색")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--judge-interval", type=float, default=0.2,
                   help="같은 트랙을 다시 판정하는 간격(초). 프레임 수가 아니라 시간 기준")
    p.add_argument("--min-votes", type=int, default=2)
    p.add_argument("--min-hit-ratio", type=float, default=0.5)
    p.add_argument("--reject-after", type=int, default=6, help="최소 이만큼 판정해야 reject 가능")
    p.add_argument("--reject-min-sec", type=float, default=5.0,
                   help="첫 판정 후 이 시간(초)이 지나야 reject (빠른 맥 판정에서 2~3초 만에 포기하는 것 방지)")
    p.add_argument("--edge-grace", type=float, default=1.0,
                   help="화면 가장자리에 걸친 박스는 판정 안 함. 단 이 시간(초) 이상 계속 걸쳐 있으면 그냥 판정 "
                        "(가까이서 찍어 캐리어가 화면을 꽉 채우는 경우)")
    p.add_argument("--window", type=int, default=6, help="MATCH 계산에 쓰는 최근 판정 수")
    p.add_argument("--no-crops", action="store_true", help="판정한 크롭 사진을 저장하지 않음 (judgments.csv 는 항상 저장)")
    p.add_argument("--cooldown", type=float, default=30)
    p.add_argument("--max-inflight", type=int, default=2,
                   help="동시에 진행할 서버 판정 요청 수 (가득 차면 그 프레임 크롭은 건너뜀)")
    p.add_argument("--timeout", type=float, default=10)
    p.add_argument("--local-model", nargs="?", const="default", default=None, metavar="MODEL_DIR",
                   help="맥 판정 모드: 서버 대신 이 PC에서 판정 (기본 경로 MyCarrier/carrier_model). "
                        "등록 목록은 서버 /carriers, 알림은 서버 /notify")
    p.add_argument("--threshold", type=float, default=None,
                   help="맥 판정 모드의 판정 기준 (기본: 서버 main.py 와 같은 0.7254)")
    p.add_argument("--embed-device", default="auto", help="맥 판정 모드 모델 장치: auto / mps / cpu")
    p.add_argument("--gallery-refresh", type=float, default=10,
                   help="맥 판정 모드에서 서버 등록 목록을 다시 받아오는 간격(초)")
    p.add_argument("--show", action="store_true")
    p.add_argument("--save", action="store_true", help="결과 영상 저장")
    p.add_argument("--mac-notify", action="store_true")
    p.add_argument("--webhook", default=None, help="알림 JSON 을 POST 할 URL")
    p.add_argument("--out", default="video_results")
    return p.parse_args(argv)


def crop(frame, box, pad=0.05):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    return frame[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]


def touches_edge(box, w, h, m=4):
    x1, y1, x2, y2 = box
    return x1 <= m or y1 <= m or x2 >= w - m or y2 >= h - m


class LatestFrameReader:
    """실시간 소스(카메라·스트림)용: 별도 스레드가 계속 읽고 '가장 최근 프레임'만 넘겨준다.

    cv2.VideoCapture 를 그대로 read() 하면, 처리(YOLO+서버 판정)가 카메라보다 느릴 때
    프레임이 버퍼에 쌓여서 화면이 점점 과거로 밀린다(지연 누적). 중간 프레임은 버린다.
    """

    def __init__(self, cap):
        self.cap, self.frame, self.ok = cap, None, True
        self.cond = threading.Condition()
        self.seq, self.read_seq = 0, 0
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.ok:
            ok, frame = self.cap.read()
            with self.cond:
                if not ok:
                    self.ok = False
                else:
                    self.frame, self.seq = frame, self.seq + 1
                self.cond.notify_all()

    def read(self, timeout=10.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > self.read_seq or not self.ok, timeout=timeout)
            if self.seq <= self.read_seq:          # 새 프레임 없음 (스트림 끊김/타임아웃)
                return False, None
            self.read_seq = self.seq
            return True, self.frame

    def release(self):
        self.ok = False
        self.cap.release()


class AsyncJudge:
    """서버 판정(/match)·알림(/notify)을 백그라운드 스레드에서 처리한다.

    서버 판정은 AWS CPU 기준 1초 이상 걸린다. 메인 루프에서 기다리면 그동안 YOLO 추적이 멈춰서
    캐리어가 '순간이동'한 것처럼 보이고 트랙 ID가 계속 새로 생긴다(같은 트랙에 표가 안 쌓임).
    메인 루프는 submit_*() 로 맡기고 바로 다음 프레임으로 가며, 끝난 결과는 poll() 로 가져간다.
    """

    def __init__(self, client, target, max_inflight=2):
        self.client, self.target, self.max_inflight = client, target, max_inflight
        self.pool = ThreadPoolExecutor(max_workers=max_inflight + 1)   # +1: 알림 요청용 여유
        self.pending = {}                                              # future -> (kind, tid)

    def _timed(self, fn, *args):
        t0 = time.perf_counter()
        try:
            return fn(*args), None, time.perf_counter() - t0
        except Exception as e:                     # 예외는 메인 스레드에서 처리
            return None, e, time.perf_counter() - t0

    def searches_full(self):
        return sum(k == "search" for k, _ in self.pending.values()) >= self.max_inflight

    def submit_search(self, tid, jpeg):
        self.pending[self.pool.submit(self._timed, self.client.search, jpeg, self.target)] = ("search", tid)

    def submit_notify(self, tid, carrier_id, similarity):
        self.pending[self.pool.submit(self._timed, self.client.notify, carrier_id, similarity)] = ("notify", tid)

    def poll(self, timeout=0):
        """끝난 작업들: [(kind, tid, result, error, 걸린초)]. timeout>0 이면 그만큼 기다림."""
        if timeout and self.pending:
            wait(list(self.pending), timeout=timeout)
        done = [f for f in self.pending if f.done()]
        return [(*self.pending.pop(f), *f.result()) for f in done]

    def close(self, timeout=15):
        """남은 작업을 timeout 동안 마저 받아온다 (종료 직전 알림 요청 유실 방지)."""
        out, deadline = [], time.perf_counter() + timeout
        while self.pending and time.perf_counter() < deadline:
            out += self.poll(timeout=deadline - time.perf_counter())
        self.pool.shutdown(wait=False, cancel_futures=True)
        return out


def pick_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class Notifier:
    def __init__(self, a):
        self.a = a
        os.makedirs(os.path.join(a.out, "alerts"), exist_ok=True)

    def send(self, tid, tr, video_t, server_check):
        snap = os.path.join(self.a.out, "alerts", f"track{tid}_{video_t:.1f}s.jpg")
        if tr.best_crop is not None:
            cv2.imwrite(snap, tr.best_crop)
        payload = dict(event="carrier_found", carrier_id=self.a.target, track_id=tid,
                       best_similarity=round(tr.best_similarity or 0, 4),
                       hits=tr.hits, searches=tr.queries,
                       video_time_sec=round(video_t, 2),
                       seconds_after_appear=round(video_t - tr.first_t, 2),
                       server_notify=server_check, snapshot=snap,
                       timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
        print(f"\n🔔 ALERT  내 캐리어가 나왔습니다!  {json.dumps(payload, ensure_ascii=False)}\n")
        if self.a.mac_notify and sys.platform == "darwin":
            msg = f"유사도 {payload['best_similarity']:.2f} · 등장 {payload['seconds_after_appear']}초 만에 확인"
            subprocess.Popen(["osascript", "-e",
                              f'display notification "{msg}" with title "캐리어 도착" sound name "Glass"'])
        if self.a.webhook:
            try:
                req = urllib.request.Request(self.a.webhook, data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=3)
            except Exception as e:
                print(f"   webhook 전송 실패: {e}")
        return payload


class JudgmentLog:
    """판정 1건마다 judgments.csv 한 줄 + (선택) 판정한 크롭 사진.

    크롭 파일 이름에 결과가 붙는다: crops/t{트랙}_{n번째}_{시각}s_{유사도}_{hit|miss}.jpg
    → 정답 캐리어가 왜 기준을 못 넘었는지 사진으로 바로 확인할 수 있다.
    """

    FIELDS = ["time_s", "track", "n", "since_first_s", "similarity", "top1_id", "accepted", "hit",
              "track_state", "crop"]

    def __init__(self, out, save_crops=True):
        self.save_crops = save_crops
        self.crop_dir = os.path.join(out, "crops")
        if save_crops:
            os.makedirs(self.crop_dir, exist_ok=True)
        self.f = open(os.path.join(out, "judgments.csv"), "w", newline="", encoding="utf-8-sig")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        self.w.writeheader()
        self.pending = {}                                 # tid -> (임시 크롭 경로, 요청 시각)
        self.first_req = {}                               # tid -> 첫 판정 요청 시각

    def submitted(self, tid, jpeg, t):
        path = None
        if self.save_crops:
            path = os.path.join(self.crop_dir, f"t{tid}_pending.jpg")
            with open(path, "wb") as f:
                f.write(jpeg)
        self.pending[tid] = (path, t)
        self.first_req.setdefault(tid, t)

    def drop(self, tid):
        path, _ = self.pending.pop(tid, (None, None))
        if path and os.path.exists(path):
            os.remove(path)

    def write(self, tid, tr, res, now_t, state_change):
        path, t_req = self.pending.pop(tid, (None, now_t))
        sim = res.get("similarity")
        hit = bool(tr.recent_hits and tr.recent_hits[-1])
        name = ""
        if path and os.path.exists(path):
            name = (f"t{tid}_{tr.queries:02d}_{t_req:.1f}s_"
                    f"{(sim if sim is not None else 0):.3f}_{'hit' if hit else 'miss'}.jpg")
            os.replace(path, os.path.join(self.crop_dir, name))
        self.w.writerow({"time_s": round(t_req, 2), "track": tid, "n": tr.queries,
                         "since_first_s": round(t_req - self.first_req.get(tid, t_req), 2),
                         "similarity": None if sim is None else round(sim, 4),
                         "top1_id": res.get("top1_id"), "accepted": res.get("accepted"), "hit": hit,
                         "track_state": state_change, "crop": name})
        self.f.flush()

    def close(self):
        self.f.close()


class TargetWatch:
    """서버 등록 목록을 주기적으로 확인한다 (백그라운드 스레드).

    · 고정 대상(--target 26): 실행 중 지워지면 경고 (지워진 뒤엔 어떤 판정도 hit 가 될 수 없음)
    · latest(--target latest): 가장 최근 등록 id 를 self.latest 에 갱신 → 메인 루프가 대상을 바꿈
      (등록 캐리어가 바뀌어도 프로그램·링크를 다시 띄울 필요 없음)
    """

    def __init__(self, server, target, every=5.0):
        self.url, self.target, self.every = f"{server.rstrip('/')}/carriers", target, every
        self.missing = False
        self.latest = None
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop.wait(self.every):
            try:
                ids = [c["carrier_id"] for c in requests.get(self.url, timeout=5).json()]
            except Exception:
                continue                                  # 서버 일시 오류는 무시
            self.latest = max(ids) if ids else None       # carrier_id 는 등록 순서대로 커짐
            if self.target is None:                       # latest 모드: 경고 대신 메인 루프가 대상 교체
                continue
            missing = self.target not in ids
            if missing and not self.missing:
                print(f"⚠️ 대상 캐리어 #{self.target} 가 서버에서 삭제됐습니다. 현재 등록: {ids}\n"
                      f"   재등록했다면 새 번호로 다시 실행하세요 (--target 새번호).")
            elif self.missing and not missing:
                print(f"✅ 대상 캐리어 #{self.target} 가 다시 보입니다.")
            self.missing = missing

    def stop(self):
        self._stop.set()


def draw(frame, dets, tracks, alerted):
    for (x1, y1, x2, y2), tid, _ in dets:
        tr = tracks[tid]
        col = {"MATCH": (0, 230, 0), "reject": (120, 120, 120)}.get(tr.state, (0, 200, 255))
        sim = f"{tr.best_similarity:.2f}" if tr.best_similarity is not None else "..."
        busy = " *" if tr.inflight else ""          # * = 서버 판정 진행 중
        why = f" [{tr.skip}]" if getattr(tr, "skip", "") and tr.queries == 0 else ""   # 판정 안 된 이유
        txt = f"{'MATCH ' if tr.state == 'MATCH' else ''}ID{tid} {tr.hits}/{tr.queries} {sim}{busy}{why}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 5 if tr.state == "MATCH" else 2)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ly = y1 if y1 - th - 10 >= 0 else y1 + th + 10
        cv2.rectangle(frame, (x1, ly - th - 10), (x1 + tw + 6, ly), col, -1)
        cv2.putText(frame, txt, (x1 + 3, ly - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    if alerted:
        cv2.putText(frame, "YOUR CARRIER HAS ARRIVED!", (15, frame.shape[0] - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 230, 0), 3)


def open_browser_camera(a):
    """--source browser: 폰 브라우저용 페이지를 열고 https 링크를 보여준 뒤 첫 사진을 기다린다."""
    from video.browser_source import BrowserCamera
    cam = BrowserCamera(port=a.browser_port)
    if a.no_tunnel:
        base = f"http://127.0.0.1:{a.browser_port}"
        print("※ --no-tunnel: 폰 브라우저는 https 가 아니면 카메라를 막습니다 (이 PC 브라우저 테스트용).")
    else:
        print("https 링크 만드는 중 (cloudflared)...")
        try:
            base = cam.start_tunnel()
        except RuntimeError as e:
            cam.release()
            raise SystemExit(str(e))
    link = cam.link(base)
    cam.public_link = link
    print("\n" + "=" * 70)
    print("  📱 카메라로 쓸 폰에서 아래 링크를 열고 [카메라 시작]을 누르세요")
    print(f"  {link}")
    print("=" * 70 + "\n")
    with open(os.path.join(a.out, "camera_link.txt"), "w") as f:
        f.write(link + "\n")
    print("폰에서 첫 화면이 올 때까지 기다리는 중... (Ctrl+C 로 취소)")
    try:
        cam.wait_first_frame()
    except KeyboardInterrupt:
        cam.release()
        raise SystemExit("취소했습니다.")
    print(f"폰 카메라 연결됨: {cam.size[0]}x{cam.size[1]}")
    return cam


def _stop_by_signal(signum, frame):
    raise KeyboardInterrupt                       # Ctrl+C 와 똑같이: 결과 저장 후 종료


def main(argv=None):
    a = parse_args(argv)
    # 백그라운드 실행(SIGINT 무시 상태)이나 kill(SIGTERM)로 끝내도 결과를 저장하도록
    signal.signal(signal.SIGINT, _stop_by_signal)
    signal.signal(signal.SIGTERM, _stop_by_signal)
    os.makedirs(a.out, exist_ok=True)
    if a.local_model:
        from video.local_matcher import DEFAULT_MODEL_DIR, DEFAULT_THRESHOLD, LocalMatcher, load_embedder
        model_dir = DEFAULT_MODEL_DIR if a.local_model == "default" else a.local_model
        try:
            embedder = load_embedder(model_dir, a.embed_device)
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            raise SystemExit(f"맥 판정 모델을 열 수 없습니다: {e}\n"
                             f"가중치를 {os.path.join(model_dir, 'weights')} 에 넣었는지 확인하세요.")
        client = LocalMatcher(a.server, embedder.embed,
                              a.threshold if a.threshold is not None else DEFAULT_THRESHOLD,
                              a.gallery_refresh, a.timeout)
        print(f"맥 판정 모드: 모델 {embedder.metadata['model_version']} on {embedder.device}")
    else:
        client = SearchClient(a.server, timeout=a.timeout)

    # ---- 서버 확인 (모델·threshold 는 서버가 고정)
    try:
        h = client.health()
    except (requests.RequestException, SearchError) as e:
        raise SystemExit(f"서버({a.server})에 연결할 수 없습니다: {e}\n"
                         "서버 주소(--server)와 서버 실행 여부를 확인하세요.")
    thr = h["threshold"]
    print(f"서버 연결: threshold={thr if thr is not None else '알 수 없음(예전 서버)'} "
          f"등록 {h['carriers']}개 {h['carrier_ids']}")
    if h.get("skipped_other_model"):
        print(f"※ 다른 모델(128차원 아님)로 등록된 캐리어 {h['skipped_other_model']}개는 비교에서 제외합니다.")
    if thr is None:
        print("※ 서버에 /health 가 없는 예전 버전입니다. 크롭마다 알림이 저장될 수 있으니 서버를 업데이트하세요.")
    follow_latest = str(a.target).lower() == "latest"
    if follow_latest:
        a.target = max(h["carrier_ids"]) if h["carrier_ids"] else None
        print(f"대상: 가장 최근 등록 캐리어를 자동으로 따라갑니다 → 지금은 "
              f"{'#' + str(a.target) if a.target is not None else '없음 (등록하면 자동 시작)'}")
    elif a.target is not None:
        try:
            a.target = int(a.target)
        except ValueError:
            raise SystemExit(f"--target 은 숫자나 latest 여야 합니다: {a.target}")
    if not h["carriers"] and not follow_latest:
        raise SystemExit("등록된 캐리어가 없습니다. 앱에서 먼저 등록하세요.")
    if not follow_latest and a.target is not None and a.target not in h["carrier_ids"]:
        raise SystemExit(f"--target {a.target} 은 등록되지 않은 carrier_id 입니다. 등록 목록: {h['carrier_ids']}")
    if a.target is None and not follow_latest:
        print("※ --target 미지정: 모니터 모드 (트랙별 Top-1 후보만 집계, 알림 없음)")

    from ultralytics import YOLO
    device = pick_device()
    yolo = YOLO(a.yolo)
    cfg = DecisionConfig(min_votes=a.min_votes, min_hit_ratio=a.min_hit_ratio,
                         reject_after=a.reject_after, cooldown_sec=a.cooldown,
                         reject_min_sec=a.reject_min_sec, window=a.window)
    gate, notifier = AlertGate(a.cooldown), Notifier(a)

    is_browser = str(a.source).lower() == "browser"
    src = int(a.source) if str(a.source).isdigit() else a.source
    is_file = isinstance(src, str) and os.path.isfile(src)
    if is_browser:
        cap = open_browser_camera(a)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {a.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    # 실시간이면 최신 프레임만 (브라우저 입력은 원래 최신 프레임만 보관)
    reader = cap if (is_file or is_browser) else LatestFrameReader(cap)
    tracker = os.path.join(HERE, "carrier_tracker.yaml")
    writer = (cv2.VideoWriter(os.path.join(a.out, "track_search.mp4"),
                              cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)) if a.save else None)

    tracks, alerts, errors = {}, [], {}
    screen_snap = []   # 알림 난 트랙: 다음 화면을 박스·라벨 그대로 저장 (alerts/screen_*.jpg)
    t_yolo, t_search = [], []
    n_search, n_skipped = 0, 0
    idx, start_wall = -1, time.perf_counter()
    judge = AsyncJudge(client, a.target, a.max_inflight)
    empty_warned = [False]                             # 등록 목록이 비었다고 이미 알렸는지
    jlog = JudgmentLog(a.out, save_crops=not a.no_crops)
    watch = (TargetWatch(a.server, None) if follow_latest
             else TargetWatch(a.server, a.target) if a.target is not None else None)
    finished_rows, session = [], 1                     # 브라우저: 연결이 끊길 때마다 세션 결과를 모아 둠

    def switch_target(new):
        """latest 모드: 대상 캐리어가 바뀌면 판정 상태를 새로 시작한다."""
        old, a.target, judge.target = a.target, new, new
        tracks.clear()
        gate.last_alert_t = None
        if hasattr(client, "_refresh_gallery"):        # 맥 판정: 새 등록 벡터를 바로 받아옴
            try:
                client._refresh_gallery(force=True)
            except Exception as e:
                print(f"   등록 목록 새로고침 실패: {e}")
        if is_browser:
            cap.status["alert"] = None
        print(f"🔄 대상 캐리어 변경: {'#' + str(old) if old is not None else '없음'} → "
              f"{'#' + str(new) if new is not None else '없음 (등록하면 자동 시작)'}")

    def track_rows(trs, sess=None):
        return [{"session": sess, "track_id": t, "target": getattr(tr, "target", None), "state": tr.state,
                 "searches": tr.queries, "hits": tr.hits, "best_similarity": tr.best_similarity,
                 "mean_similarity": float(np.mean(tr.similarities)) if tr.similarities else None,
                 "top1_candidate": tr.top_candidate(), "first_sec": round(tr.first_t, 2)}
                for t, tr in trs.items() if tr.queries]

    def write_summary(final):
        rows = sorted(finished_rows + track_rows(tracks, session if is_browser else None),
                      key=lambda r: -(r["best_similarity"] or -1))
        ms = lambda v: float(np.mean(v) * 1000) if v else 0.0
        summary = {"source": str(a.source), "server": a.server,
                   "target": "latest" if follow_latest else a.target, "last_target": a.target,
                   "judge": "local" if a.local_model else "server", "threshold": thr, "final": final,
                   "frames": idx + 1, "searches": n_search, "skipped_busy": n_skipped, "errors": errors,
                   "yolo_ms_mean": ms(t_yolo), "search_ms_mean": ms(t_search),
                   "alerts": alerts, "tracks": rows}
        with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return summary, rows, ms
    alert_by_tid = {}                                  # 서버 알림 결과를 로컬 알림 기록에 채워 넣기용
    print(f"처리 시작 (device={device}, 입력 {fps:.0f}fps, 동시 판정 {a.max_inflight}개)")

    def handle(results, now_t):
        """백그라운드에서 끝난 판정·알림 결과를 트랙에 반영 (메인 스레드에서만 호출)."""
        nonlocal n_search
        for kind, tid, res, err, sec in results:
            if kind == "notify":
                check = res if err is None else {"success": False, "error": str(err)}
                if err is not None:
                    print(f"   서버 알림 저장 실패 (로컬 알림은 보냄): {err}")
                if tid in alert_by_tid:
                    alert_by_tid[tid]["server_notify"] = check
                continue

            tr = tracks.get(tid)
            if tr is None:                               # 대상 변경·세션 전환으로 트랙이 초기화됨
                jlog.drop(tid)
                continue
            tr.inflight = False
            t_search.append(sec)
            if err is not None:
                jlog.drop(tid)
            if isinstance(err, SearchError):
                errors[err.reason] = errors.get(err.reason, 0) + 1
                if "등록된 캐리어가 없습니다" in err.detail:
                    # 끝내지 않고 기다림: 실시간 카메라(특히 브라우저 링크)는 끊기면 다시 연결하기 번거로움
                    if not empty_warned[0]:
                        print("⚠️ 서버에 등록된 캐리어가 없습니다. 앱에서 다시 등록하면 이어서 판정합니다.")
                        empty_warned[0] = True
                    continue
                print(f"   서버 판정 실패(건너뜀): {err}")   # 이미지 디코딩 실패, 서버 5xx 등
                continue
            if err is not None:
                errors["connection"] = errors.get("connection", 0) + 1
                print(f"   서버 요청 실패: {err}")
                continue
            n_search += 1
            if a.target is not None:                     # 요청 중 대상이 바뀌었을 수 있음 → 현재 대상으로 판단
                res = dict(res, notification_recommended=bool(res.get("accepted")
                                                              and res.get("top1_id") == a.target))
            tr.target = a.target
            prev_state = tr.state
            new_state = apply_result(tr, res, cfg, a.target, now_t)
            jlog.write(tid, tr, res, now_t, new_state if new_state != prev_state else "")
            if empty_warned[0]:
                print("✅ 등록된 캐리어가 다시 생겼습니다. 판정을 이어갑니다.")
                empty_warned[0] = False

            if new_state == "MATCH" and prev_state != "MATCH":
                if gate.allow(now_t):
                    # 로컬 알림(콘솔/맥/webhook)은 바로, 서버 알림 저장(앱 알림 탭)은 백그라운드로
                    payload = notifier.send(tid, tr, now_t, {"pending": True})
                    if is_browser:                       # 카메라 폰 화면에도 표시
                        cap.status["alert"] = (f"내 캐리어(#{a.target}) 감지! "
                                               f"유사도 {(tr.best_similarity or 0) * 100:.1f}%")
                    alerts.append(payload)
                    alert_by_tid[tid] = payload
                    screen_snap.append((tid, now_t))
                    judge.submit_notify(tid, a.target, tr.best_similarity or 0)
                else:
                    print(f"   (트랙 {tid}도 MATCH지만 쿨다운 중이라 알림 생략: ID 전환 추정)")

    try:
        while True:
            ok, frame = reader.read()
            if not ok and is_browser and cap.opened:
                # 링크는 살려 둔다: 결과만 중간 저장하고, 같은 링크로 다시 열면 새 세션으로 이어감
                why = "[실험 종료]를 눌렀습니다" if cap.stop_requested else "폰 연결이 끊겼습니다 (30초간 화면 없음)"
                handle(judge.poll(), time.perf_counter() - start_wall)
                _, rows_now, _ = write_summary(final=False)
                print(f"\n■ 세션 {session} 끝: {why}. 결과 저장 → {os.path.join(a.out, 'summary.json')}")
                print(f"  같은 링크로 다시 열면 이어서 합니다: {cap.public_link}\n  (프로그램 완전 종료: Ctrl+C)")
                finished_rows.extend(track_rows(tracks, session))
                tracks.clear()
                gate.last_alert_t = None                 # 새 세션 = 새 실험: 쿨다운도 초기화
                session += 1
                cap.reset_session()
                cap.wait_first_frame()
                print(f"▶ 세션 {session} 시작 (폰 다시 연결됨)")
                continue
            if not ok:
                if not is_file:
                    print("카메라/스트림에서 프레임이 더 오지 않습니다 (연결 끊김?). 종료합니다.")
                break
            if W == 0 or H == 0:                 # 일부 스트림은 크기를 미리 알려주지 않음
                H, W = frame.shape[:2]
            idx += 1
            video_t = idx / fps if is_file else time.perf_counter() - start_wall

            t0 = time.perf_counter()
            r = yolo.track(frame, persist=True, tracker=tracker, classes=a.classes, conf=a.conf,
                           imgsz=a.imgsz, device=device, verbose=False)[0]
            t_yolo.append(time.perf_counter() - t0)

            dets = []
            if r.boxes is not None and r.boxes.id is not None:
                dets = list(zip(r.boxes.xyxy.int().tolist(), r.boxes.id.int().tolist(),
                                r.boxes.conf.tolist()))

            if follow_latest and watch.latest != a.target and watch.latest is not None:
                switch_target(watch.latest)
            target_gone = watch is not None and watch.missing
            if is_browser:
                cap.status["tracks"] = len(dets)
                cap.status["target"] = a.target
                cap.status["warning"] = (f"대상 캐리어 #{a.target} 가 서버에서 삭제됨 — 재등록했다면 새 번호로 다시 실행"
                                         if target_gone else
                                         "등록된 캐리어가 없습니다 — 앱에서 등록하면 자동으로 시작"
                                         if a.target is None and follow_latest else None)
            handle(judge.poll(), video_t)                    # 그사이 끝난 판정 결과 반영 (기다리지 않음)

            for b, tid, c in dets:
                tr = tracks.setdefault(tid, TrackState(first_t=video_t))
                if tr.state != "pending" or tr.inflight or video_t - tr.last_search_t < a.judge_interval:
                    continue
                # 판정을 건너뛰는 이유를 화면 라벨에 보여준다 (0/0 으로만 보이면 원인을 알 수 없음)
                if c < a.search_conf:
                    tr.skip = f"conf{c:.2f}"
                    continue
                if touches_edge(b, W, H) and video_t - tr.first_t < a.edge_grace:
                    tr.skip = "edge"
                    continue
                tr.skip = ""
                if judge.searches_full():                    # 서버가 바쁨 → 이 프레임은 건너뛰고 다음 기회에
                    n_skipped += 1
                    continue
                jpeg = encode_crop(crop(frame, b))
                if jpeg is None:
                    continue
                tr.last_search_frame, tr.last_search_t, tr.inflight = idx, video_t, True
                jlog.submitted(tid, jpeg, video_t)
                if c > tr.best_conf:
                    tr.best_conf, tr.best_crop = c, crop(frame, b, pad=0.02).copy()
                judge.submit_search(tid, jpeg)               # 백그라운드로 보내고 바로 다음으로

            if a.show or writer:
                draw(frame, dets, tracks, bool(alerts))
                if target_gone:
                    cv2.putText(frame, f"TARGET #{a.target} DELETED ON SERVER", (15, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                while screen_snap:
                    s_tid, s_t = screen_snap.pop()
                    cv2.imwrite(os.path.join(a.out, "alerts", f"screen_track{s_tid}_{s_t:.1f}s.jpg"), frame)
                if writer:
                    writer.write(frame)
                if a.show:
                    cv2.imshow("track_search", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        print("\n중단했습니다 (Ctrl+C). 지금까지 결과를 저장합니다.")

    reader.release()
    last_t = idx / fps if is_file else time.perf_counter() - start_wall
    handle(judge.close(), last_t)                       # 남은 판정·알림 요청 마무리
    jlog.close()
    if watch:
        watch.stop()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # ---- 요약
    summary, rows, ms = write_summary(final=True)

    print("\n===== 결과 =====")
    print(f"프레임 {idx + 1}개, 서버 판정 {n_search}회 (평균 {ms(t_search):.0f}ms, 서버 바빠서 건너뜀 {n_skipped}회), "
          f"YOLO 평균 {ms(t_yolo):.1f}ms, 오류 {errors or '없음'}")
    print(f"{'세션':>4} {'트랙':>5} {'대상':>5} {'상태':>7} {'hit/검색':>8} {'최고유사도':>9} {'Top-1후보':>9}")
    for r in rows[:20]:
        bs = f"{r['best_similarity']:.3f}" if r["best_similarity"] is not None else "-"
        print(f"{str(r['session'] or '-'):>4} {r['track_id']:>5} {str(r['target'] or '-'):>5} {r['state']:>7} "
              f"{r['hits']:>3}/{r['searches']:<4} {bs:>9} {str(r['top1_candidate']):>9}")
    print(f"알림 {len(alerts)}건 → {os.path.join(a.out, 'summary.json')}")
    return summary


if __name__ == "__main__":
    main()
