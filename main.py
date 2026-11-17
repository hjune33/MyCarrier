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

import tempfile
from typing import List
import numpy as np
import cv2
import requests
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

import db
from register import register_carrier, extract_frames

# 공공데이터 인증키 (secret.py 에서 불러옴 — 깃에 안 올라감)
try:
    from secret import SERVICE_KEY
except ImportError:
    SERVICE_KEY = "여기에_인증키"   # secret.py 없을 때 자리표시

app = FastAPI(title="MyCarrier API")

# 개발용 CORS (어느 출처에서든 호출 허용). 배포 땐 출처 제한 권장.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

FLIGHT_URL = "http://apis.data.go.kr/B551177/statusOfBaggageClaimDesk/getFltArrivalsBaggageClaimDesk"


@app.on_event("startup")
def _startup():
    db.init_db()   # 서버 뜰 때 테이블 보장


# ---------- 앱 화면 (프론트) ----------
@app.get("/")
def home():
    """http://127.0.0.1:8000/ 열면 앱 화면이 뜸"""
    return FileResponse("index.html")


# ---------- ① 등록 ----------
@app.post("/register")
async def register(
    flight_no: str = Form(...),
    files: List[UploadFile] = File(...),
):
    """캐리어 사진들 업로드 → 품질 선별 → 벡터 → DB 저장"""
    images = []
    for f in files:
        data = await f.read()
        arr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)   # BGR
        if img is not None:
            images.append(img)

    if not images:
        return {"success": False, "message": "유효한 이미지가 없습니다."}

    return register_carrier(flight_no, images)


# ---------- ①-2 등록 (영상) ----------
@app.post("/register_video")
async def register_video(
    flight_no: str = Form(...),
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
def carriers():
    """등록된 캐리어 전체 (매칭용). 정주③가 이걸로 매칭."""
    return db.get_carriers()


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
        # TODO: 실제 푸시 발송 (지금은 로그/응답으로 대체)
        print(f"[알림] user {owner['user_id']} (편명 {owner['flight_no']}) "
              f"→ 캐리어 {carrier_id} 도착! (유사도 {similarity})")
        return {"success": True, "notified": True, "user_id": owner["user_id"]}

    return {"success": True, "notified": False, "reason": f"신뢰도 낮음({confidence})"}


# ---------- ④ 항공편 (실연동) ----------
def _fmt_time(t):   # "202611100032" → "00:32"
    return f"{t[8:10]}:{t[10:12]}" if t and len(t) >= 12 else None


@app.get("/flight")
def get_flight(flight_no: str):
    """편명 → 수취대 번호 + 수하물 도착시간 (인천공항공사 공공데이터)"""
    params = {"serviceKey": SERVICE_KEY, "flightId": flight_no.upper(),
              "type": "json", "numOfRows": 10, "pageNo": 1}
    res = requests.get(FLIGHT_URL, params=params, timeout=5)
    items = res.json()["response"]["body"]["items"]

    if not items:
        return {"success": False, "message": "항공편 정보 없음"}

    item = items[0]
    return {
        "success": True,
        "flight_no": item.get("flightId"),
        "belt_no": item.get("bagCarouselId"),
        "bag_first_time": _fmt_time(item.get("bagFirstTime")),
        "terminal": item.get("terminalId"),
        "arrival_gate": item.get("gateNo"),
        "origin": item.get("airport"),
    }
