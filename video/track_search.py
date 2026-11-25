"""영상/카메라 → 캐리어 탐지·추적 → 트랙별 크롭을 서버 /match 로 판정 → 내 캐리어면 알림.

파이프라인
  1) YOLO + ByteTrack : 프레임마다 캐리어 탐지, 같은 캐리어에 같은 트랙 ID
  2) 크롭 선택         : 트랙마다 stride 프레임 간격, conf ≥ search_conf, 화면 가장자리에 잘리지 않은 박스
  3) 서버 판정         : 크롭을 POST /match (고정 Last2 DINOv2 모델이 서버에서 임베딩·threshold 판정)
                         save_notification=false 라서 크롭마다 알림이 쌓이지 않음
  4) 트랙 단위 집계    : hit(threshold 수락 + Top-1 = 내 캐리어)가 여러 번 쌓여야 MATCH (video/decision.py)
  5) 알림              : POST /notify 로 알림 1건 저장(앱 알림 탭) + 콘솔/맥 알림/webhook, 쿨다운으로 중복 방지

먼저 앱에서 내 캐리어를 등록해 carrier_id 를 확인한다 (서버 GET /carriers 로도 확인 가능).

사용법 (저장소 루트에서)
  python -m video.track_search --source 수취대.mp4 --target 3
  python -m video.track_search --source http://192.168.0.5:8080/video --target 3 --show   # 안드로이드 폰(IP Webcam)
  python -m video.track_search --source 0 --target 3 --show                               # 맥 웹캠
  python -m video.track_search --source 수취대.mp4                                          # target 없이: 후보만 집계
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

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
                   help="영상 파일 / 카메라 번호(0) / 스트림 URL (http://폰IP:8080/video, rtsp://...)")
    p.add_argument("--server", default=os.environ.get("MYCARRIER_SERVER", "http://127.0.0.1:8000"))
    p.add_argument("--target", type=int, default=None,
                   help="알림 받을 등록 carrier_id (없으면 모니터 모드: 알림 없이 후보만 집계)")
    p.add_argument("--yolo", default="yolo11m.pt")
    p.add_argument("--classes", type=int, nargs="+", default=COCO_LUGGAGE)
    p.add_argument("--conf", type=float, default=0.15, help="YOLO 탐지 신뢰도")
    p.add_argument("--search-conf", type=float, default=0.3, help="이 신뢰도 이상 박스만 서버 검색")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--stride", type=int, default=5, help="트랙당 N프레임마다 1회 검색")
    p.add_argument("--min-votes", type=int, default=2)
    p.add_argument("--min-hit-ratio", type=float, default=0.5)
    p.add_argument("--reject-after", type=int, default=6)
    p.add_argument("--cooldown", type=float, default=30)
    p.add_argument("--timeout", type=float, default=10)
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


def draw(frame, dets, tracks, alerted):
    for (x1, y1, x2, y2), tid, _ in dets:
        tr = tracks[tid]
        col = {"MATCH": (0, 230, 0), "reject": (120, 120, 120)}.get(tr.state, (0, 200, 255))
        sim = f"{tr.best_similarity:.2f}" if tr.best_similarity is not None else "..."
        txt = f"{'MATCH ' if tr.state == 'MATCH' else ''}ID{tid} {tr.hits}/{tr.queries} {sim}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 5 if tr.state == "MATCH" else 2)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ly = y1 if y1 - th - 10 >= 0 else y1 + th + 10
        cv2.rectangle(frame, (x1, ly - th - 10), (x1 + tw + 6, ly), col, -1)
        cv2.putText(frame, txt, (x1 + 3, ly - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    if alerted:
        cv2.putText(frame, "YOUR CARRIER HAS ARRIVED!", (15, frame.shape[0] - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 230, 0), 3)


def main(argv=None):
    a = parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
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
    if thr is None:
        print("※ 서버에 /health 가 없는 예전 버전입니다. 크롭마다 알림이 저장될 수 있으니 서버를 업데이트하세요.")
    if not h["carriers"]:
        raise SystemExit("등록된 캐리어가 없습니다. 앱에서 먼저 등록하세요.")
    if a.target is not None and a.target not in h["carrier_ids"]:
        raise SystemExit(f"--target {a.target} 은 등록되지 않은 carrier_id 입니다. 등록 목록: {h['carrier_ids']}")
    if a.target is None:
        print("※ --target 미지정: 모니터 모드 (트랙별 Top-1 후보만 집계, 알림 없음)")

    from ultralytics import YOLO
    device = pick_device()
    yolo = YOLO(a.yolo)
    cfg = DecisionConfig(a.min_votes, a.min_hit_ratio, a.reject_after, a.cooldown)
    gate, notifier = AlertGate(a.cooldown), Notifier(a)

    src = int(a.source) if str(a.source).isdigit() else a.source
    is_file = isinstance(src, str) and os.path.isfile(src)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {a.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    reader = cap if is_file else LatestFrameReader(cap)   # 실시간이면 최신 프레임만
    tracker = os.path.join(HERE, "carrier_tracker.yaml")
    writer = (cv2.VideoWriter(os.path.join(a.out, "track_search.mp4"),
                              cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)) if a.save else None)

    tracks, alerts, errors = {}, [], {}
    t_yolo, t_search, n_search = [], [], 0
    idx, start_wall = -1, time.perf_counter()
    print(f"처리 시작 (device={device}, 입력 {fps:.0f}fps)")

    while True:
        ok, frame = reader.read()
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

        for b, tid, c in dets:
            tr = tracks.setdefault(tid, TrackState(first_t=video_t))
            if (tr.state != "pending" or c < a.search_conf or touches_edge(b, W, H)
                    or idx - tr.last_search_frame < a.stride):
                continue
            jpeg = encode_crop(crop(frame, b))
            if jpeg is None:
                continue
            tr.last_search_frame = idx
            if c > tr.best_conf:
                tr.best_conf, tr.best_crop = c, crop(frame, b, pad=0.02).copy()
            t1 = time.perf_counter()
            try:
                res = client.search(jpeg, a.target)
            except SearchError as e:
                errors[e.reason] = errors.get(e.reason, 0) + 1
                if "등록된 캐리어가 없습니다" in e.detail:
                    raise SystemExit("서버에 등록된 캐리어가 없어졌습니다. 앱에서 다시 등록하세요.")
                # 그 밖의 오류(이미지 디코딩 실패, 서버 5xx)는 이 크롭만 건너뜀
                print(f"   서버 판정 실패(건너뜀): {e}")
                continue
            except requests.RequestException as e:
                errors["connection"] = errors.get("connection", 0) + 1
                print(f"   서버 요청 실패: {e}")
                continue
            finally:
                t_search.append(time.perf_counter() - t1)
            n_search += 1

            if apply_result(tr, res, cfg, a.target) == "MATCH":
                if gate.allow(video_t):
                    try:   # 서버에 알림 1건 저장 → 주인 앱 알림 탭에 표시
                        check = client.notify(a.target, tr.best_similarity or 0)
                    except (requests.RequestException, SearchError) as e:
                        check = {"success": False, "error": str(e)}
                        print(f"   서버 알림 저장 실패 (로컬 알림은 계속): {e}")
                    alerts.append(notifier.send(tid, tr, video_t, check))
                else:
                    print(f"   (트랙 {tid}도 MATCH지만 쿨다운 중이라 알림 생략: ID 전환 추정)")

        if a.show or writer:
            draw(frame, dets, tracks, bool(alerts))
            if writer:
                writer.write(frame)
            if a.show:
                cv2.imshow("track_search", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    reader.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # ---- 요약
    rows = sorted(({"track_id": t, "state": tr.state, "searches": tr.queries, "hits": tr.hits,
                    "best_similarity": tr.best_similarity,
                    "mean_similarity": float(np.mean(tr.similarities)) if tr.similarities else None,
                    "top1_candidate": tr.top_candidate(),
                    "first_sec": round(tr.first_t, 2)}
                   for t, tr in tracks.items() if tr.queries),
                  key=lambda r: -(r["best_similarity"] or -1))
    ms = lambda v: float(np.mean(v) * 1000) if v else 0.0
    summary = {"source": str(a.source), "server": a.server, "target": a.target,
               "frames": idx + 1, "searches": n_search, "errors": errors,
               "yolo_ms_mean": ms(t_yolo), "search_ms_mean": ms(t_search),
               "alerts": alerts, "tracks": rows}
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n===== 결과 =====")
    print(f"프레임 {idx + 1}개, 서버 검색 {n_search}회 (평균 {ms(t_search):.0f}ms), "
          f"YOLO 평균 {ms(t_yolo):.1f}ms, 오류 {errors or '없음'}")
    print(f"{'트랙':>6} {'상태':>7} {'hit/검색':>8} {'최고유사도':>9} {'Top-1후보':>9}")
    for r in rows[:15]:
        bs = f"{r['best_similarity']:.3f}" if r["best_similarity"] is not None else "-"
        print(f"{r['track_id']:>6} {r['state']:>7} {r['hits']:>3}/{r['searches']:<4} {bs:>9} "
              f"{str(r['top1_candidate']):>9}")
    print(f"알림 {len(alerts)}건 → {os.path.join(a.out, 'summary.json')}")
    return summary


if __name__ == "__main__":
    main()
