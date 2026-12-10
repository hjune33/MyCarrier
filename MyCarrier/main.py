"""
main.py — MyCarrier 백엔드 API
  POST /register  : 캐리어 등록 (앱 → 서버)   사진 업로드 → 벡터 → DB 저장
  GET  /carriers  : 매칭용 갤러리 (정주③ → 서버)  등록된 캐리어+벡터 목록
  POST /notify    : 매칭 결과 알림 (정주③ → 서버)
  GET  /flight    : 편명으로 수취대/도착시간 조회 (공공데이터 실연동)

실행: uvicorn main:app --reload
문서: http://127.0.0.1:8000/docs
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # 맥 OpenMP 충돌(torch+cv2) 회피
os.environ["OMP_NUM_THREADS"] = "1"           # OpenMP 스레드 1개 → 충돌로 멈추는 것 방지

import io
import tempfile
from typing import List
import numpy as np
import cv2
import requests


def _decode_image(data: bytes):
    """업로드된 이미지 bytes → BGR numpy. jpg/png/webp/bmp/tiff/gif + HEIC까지.
    cv2가 못 읽으면 PIL로 폴백(HEIC는 pillow-heif 설치 시)."""
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_REDUCED_COLOR_2)   # jpg/png/webp/bmp/tiff 등
    if img is not None:
        return img
    # cv2 실패(HEIC 등) → PIL 폴백
    try:
        from PIL import Image
        try:
            import pillow_heif                 # 있으면 HEIC/HEIF도 지원
            pillow_heif.register_heif_opener()
        except Exception:
            pass
        pil = Image.open(io.BytesIO(data)).convert("RGB")
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        return None
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

import db
from register import register_carrier, extract_frames
from embedder import embed   # 매칭(/match)에서 벨트 사진 임베딩용

# 매칭 판정 임계값 (코사인 유사도, top1 >= 이 값이면 "내 캐리어").
#  · 0.7254 = 준우 Last2(seed42·epoch3) 모델의 Phase 10 Validation 개발값
#    (사진 2장 평균 등록, 오인식률 FPIR 5% 목표, 64 ID Gallery 기준).
#  · 실제 수취대 환경에서 같은 오인식률을 보장하지는 않음 → 실측 후 조정.
#  · 환경변수 MATCH_THRESHOLD 로 덮어쓸 수 있음 (FPIR 10% 기준은 0.7070).
MATCH_THRESHOLD = float(os.environ.get("MATCH_THRESHOLD", "0.7254211227258719"))

# 공공데이터 인증키:
#   1) 클라우드 배포 → 환경변수 SERVICE_KEY (HF Spaces secret 등)
#   2) 로컬 개발     → secret.py (깃에 안 올라감)
SERVICE_KEY = os.environ.get("SERVICE_KEY")
if not SERVICE_KEY:
    try:
        from secret import SERVICE_KEY
    except ImportError:
        SERVICE_KEY = "여기에_인증키"   # 둘 다 없을 때 자리표시

app = FastAPI(title="MyCarrier API")

# 개발용 CORS (어느 출처에서든 호출 허용). 배포 땐 출처 제한 권장.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

FLIGHT_URL = "http://apis.data.go.kr/B551177/statusOfBaggageClaimDesk/getFltArrivalsBaggageClaimDesk"


@app.on_event("startup")
def _startup():
    db.init_db()   # 서버 뜰 때 테이블 보장


# (Flutter 웹앱 서빙은 파일 맨 아래에서 — 모든 API 라우트 뒤에 mount)


@app.get("/health")
def health():
    """서버 상태 (실시간 카메라 클라이언트가 시작할 때 확인)."""
    return {"ok": True, "threshold": MATCH_THRESHOLD, "carriers": db.count_carriers()}


# ---------- ① 등록 ----------
@app.post("/signup")
def signup(username: str = Form(...), password: str = Form(...)):
    """회원가입 → account_id 발급"""
    aid = db.create_account(username.strip(), password)
    if aid is None:
        return {"success": False, "message": "이미 있는 아이디예요."}
    return {"success": True, "account_id": aid, "username": username.strip()}


@app.post("/login")
def login(username: str = Form(...), password: str = Form(...)):
    """로그인 → account_id 반환"""
    aid = db.verify_account(username.strip(), password)
    if aid is None:
        return {"success": False, "message": "아이디 또는 비밀번호가 올바르지 않아요."}
    return {"success": True, "account_id": aid, "username": username.strip()}


@app.post("/register")
async def register(
    flight_no: str = Form(""),          # 편명 선택 (없어도 등록 가능)
    account_id: str = Form(""),         # 로그인 유저 (없으면 공용)
    files: List[UploadFile] = File(...),
):
    """캐리어 사진들 업로드 → 품질 선별 → 벡터 → DB 저장"""
    images = []
    for f in files:
        data = await f.read()
        img = _decode_image(data)                   # BGR (여러 포맷 지원)
        if img is not None:
            images.append(img)

    if not images:
        return {"success": False, "message": "유효한 이미지가 없습니다."}

    return register_carrier(flight_no, images, account_id=(int(account_id) if account_id else None))


# ---------- ①-2 등록 (영상) ----------
@app.post("/register_video")
async def register_video(
    flight_no: str = Form(""),          # 편명 선택 (없어도 등록 가능)
    file: UploadFile = File(...),
):
    """캐리어 영상 업로드 → 프레임 추출 → 품질 선별 → 벡터 → DB 저장"""
    data = await file.read()
    # cv2.VideoCapture는 파일 경로가 필요해서 임시 파일로 저장
    suffix = os.path.splitext(file.filename or "")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        frames = extract_frames(tmp_path, every_n=10, max_frames=30)
    finally:
        os.remove(tmp_path)

    if not frames:
        return {"success": False, "message": "영상에서 프레임을 읽지 못했습니다."}

    return register_carrier(flight_no, frames)


# ---------- ② 갤러리 ----------
@app.get("/carriers")
def carriers(account_id: int | None = None):
    """등록된 캐리어 (account_id 주면 그 유저 것만)."""
    return db.get_carriers(account_id)


@app.delete("/carriers/{carrier_id}")
def delete_carrier(carrier_id: int):
    """캐리어 1개 삭제"""
    n = db.delete_carrier(carrier_id)
    return {"success": n > 0, "remaining": db.count_carriers()}


@app.delete("/carriers")
def delete_all_carriers():
    """전체 삭제 (테스트 정리용)"""
    db.delete_all_carriers()
    return {"success": True, "remaining": 0}


# ---------- ②-2 매칭 (핵심: 벨트 사진 → 내 캐리어 판정) ----------
@app.post("/match")
async def match(file: UploadFile = File(...),
                account_id: str = Form(""),
                save_notification: bool = Form(True)):
    """
    벨트(컨베이어)에서 찍은 사진 1장 업로드
      → 임베딩 → 등록된 모든 캐리어와 코사인 유사도 비교
      → 가장 비슷한 캐리어 + 판정(내 캐리어 맞음/아님) 반환

    save_notification=false : 판정만 하고 알림은 저장하지 않음.
      실시간 카메라(video/track_search.py)는 크롭마다 /match 를 여러 번 부르므로
      false 로 보내고, 트랙 단위로 확정됐을 때만 /notify 로 알림을 1번 남긴다.
    """
    data = await file.read()
    img = _decode_image(data)                   # BGR (여러 포맷 지원)
    if img is None:
        return {"success": False, "message": "이미지를 읽지 못했습니다."}

    query = np.asarray(embed(img), dtype=np.float32)   # L2 정규화된 벡터
    carriers = db.get_carriers(int(account_id) if account_id else None)
    if not carriers:
        return {"success": False, "message": "등록된 캐리어가 없습니다. 먼저 등록하세요."}

    # 저장 벡터도 L2 정규화돼 있으므로 내적 = 코사인 유사도
    scored = []
    for c in carriers:
        vec = np.asarray(c["embedding"], dtype=np.float32)
        sim = float(np.dot(query, vec))
        scored.append((sim, c))
    scored.sort(key=lambda x: x[0], reverse=True)

    best_sim, best = scored[0]
    if best_sim >= MATCH_THRESHOLD:
        confidence, matched, verdict = "high", True, "내 캐리어가 맞아요!"
    elif best_sim >= MATCH_THRESHOLD - 0.10:
        confidence, matched, verdict = "medium", False, "비슷하지만 확실하지 않아요"
    else:
        confidence, matched, verdict = "low", False, "내 캐리어가 아닌 것 같아요"

    # 주인 캐리어로 판정되면 알림 자동 생성 (공항: 카메라 감지 → 주인에게 알림)
    # save_notification=False: 실시간 카메라(video/)가 크롭 판정만 할 때 — 확정은 /notify 로 따로 보냄
    if matched and save_notification:
        # 같은 캐리어는 최초 1회만 알림 (영상 연속 매칭 시 중복 방지)
        already = any(n["carrier_id"] == best["carrier_id"] for n in db.get_notifications())
        if not already:
            db.save_notification(best["carrier_id"], best_sim, confidence)

    return {
        "success": True,
        "match": matched,                       # True면 주인 캐리어로 판정
        "verdict": verdict,                     # 앱에 보여줄 문구
        "confidence": confidence,               # high / medium / low
        "similarity": round(best_sim, 3),       # 가장 높은 유사도
        "threshold": MATCH_THRESHOLD,
        "carrier_id": best["carrier_id"],
        "thumbnail": best["thumbnail"],         # 가장 비슷한 등록 캐리어 썸네일
        "color_name": best["color_name"],
        "color_hex": best["color_hex"],
        # 참고용 상위 3개 (등록 캐리어 중 비슷한 순)
        "top": [
            {
                "carrier_id": c["carrier_id"],
                "similarity": round(s, 3),
                "thumbnail": c["thumbnail"],
                "color_name": c["color_name"],
                "color_hex": c["color_hex"],
            } for s, c in scored[:3]
        ],
    }


# ---------- ③ 알림 ----------
@app.post("/notify")
def notify(carrier_id: int = Form(...),
           similarity: float = Form(...),
           confidence: str = Form(...)):
    """매칭 결과로 주인에게 알림. confidence: high/medium/low"""
    owner = db.get_user_by_carrier(carrier_id)
    if owner is None:
        return {"success": False, "message": "해당 캐리어 없음"}

    if confidence == "high":
        # TODO: 실제 푸시 발송 (지금은 DB 알림 저장 + 로그로 대체)
        db.save_notification(carrier_id, similarity, confidence)
        print(f"[알림] user {owner['user_id']} (편명 {owner['flight_no']}) "
              f"→ 캐리어 {carrier_id} 도착! (유사도 {similarity})")
        return {"success": True, "notified": True, "user_id": owner["user_id"]}

    return {"success": True, "notified": False, "reason": f"신뢰도 낮음({confidence})"}


@app.get("/notifications")
def notifications():
    """알림 목록 (최신순). 앱 알림 탭에서 사용."""
    return db.get_notifications()


@app.delete("/notifications")
def clear_notifications():
    """알림 전체 삭제 (테스트 정리용)"""
    db.delete_all_notifications()
    return {"success": True}


# ---------- ④ 항공편 (실연동) ----------
def _fmt_time(t):   # "202611100032" → "00:32"
    return f"{t[8:10]}:{t[10:12]}" if t and len(t) >= 12 else None


@app.get("/arrivals")
def arrivals():
    """현재 인천공항 도착 편명 목록 (앱에서 편명 몰라도 골라서 조회)"""
    params = {"serviceKey": SERVICE_KEY, "type": "json", "numOfRows": 30, "pageNo": 1}
    res = requests.get(FLIGHT_URL, params=params, timeout=5)
    items = res.json()["response"]["body"]["items"] or []
    out, seen = [], set()
    for it in items:
        fid = it.get("flightId")
        if not fid or fid in seen:
            continue
        seen.add(fid)
        out.append({
            "flight_no": fid,
            "belt_no": it.get("bagCarouselId"),
            "origin": it.get("airport"),
            "bag_first_time": _fmt_time(it.get("bagFirstTime")),
        })
    return out


_TERMINAL = {"P01": "제1터미널", "P02": "탑승동", "P03": "제2터미널"}


def _bag_status(belt, bag_remark, first, estimated, scheduled):
    """수하물이 지금 나오는 중인지 / 곧 나올지 / 예정 시각 안내 문구"""
    if bag_remark == "FBG":
        return "지금 수하물 나오는 중"
    if bag_remark == "LBG":
        return "수하물 배출 완료"
    if first:
        return "수하물 나오는 중"
    if belt:
        return "곧 수하물 나올 예정"
    t = estimated or scheduled
    return f"수취대 미배정 · 도착예정 {t}" if t else "수취대 아직 미배정"


@app.get("/flight")
def get_flight(flight_no: str):
    """편명 → 수취대·수하물·항공편 상세 (인천공항공사 공공데이터)"""
    params = {"serviceKey": SERVICE_KEY, "flightId": flight_no.upper(),
              "type": "json", "numOfRows": 10, "pageNo": 1}
    res = requests.get(FLIGHT_URL, params=params, timeout=5)
    items = res.json()["response"]["body"]["items"]

    if not items:
        return {"success": False, "message": "항공편 정보 없음"}

    item = items[0]
    tid = item.get("terminalId")
    belt = item.get("bagCarouselId")
    sched = _fmt_time(item.get("scheduleDatetime"))
    est = _fmt_time(item.get("estimatedDatetime"))
    first = _fmt_time(item.get("bagFirstTime"))
    return {
        "success": True,
        "flight_no": item.get("flightId"),
        "airline": item.get("airline"),              # 항공사명
        "status": item.get("remark"),                # 도착/지연/착륙/결항
        "origin": item.get("airport"),               # 출발지
        "belt_no": belt,                             # 수취대
        "bag_status": _bag_status(belt, item.get("bagRemark"), first, est, sched),
        "scheduled": sched,                          # 예정 시각
        "estimated": est,                            # 변경(예상)
        "landing": _fmt_time(item.get("landingDatetime")),      # 착륙 시각
        "bag_first_time": first,                     # 수하물 처음
        "bag_last_time": _fmt_time(item.get("bagLastTime")),    # 수하물 마지막
        "terminal": _TERMINAL.get(tid, tid),         # 제1터미널 등
        "arrival_gate": item.get("gateNo"),          # 게이트
        "exit": item.get("exit"),                    # 출구
    }


# ---------- Flutter 웹앱 서빙 (모든 API 라우트 뒤에 mount) ----------
# 배포 시: flutter build web 결과물을 webapp/ 폴더에 넣으면
#          같은 서버가 API + 웹앱을 함께 서빙 → 링크 하나로 끝.
if os.path.isdir("webapp"):
    app.mount("/", StaticFiles(directory="webapp", html=True), name="web")
elif os.path.exists("index.html"):
    @app.get("/")
    def home():
        return FileResponse("index.html")
