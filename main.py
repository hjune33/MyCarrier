"""MyCarrier local two-photo registration and fixed Last2 search API."""
from contextlib import asynccontextmanager
from pathlib import Path
import json
import os
import sqlite3
import time
import uuid

import requests
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import db
from carrier_ops import register_photos, search_photo
from embedder import (DEFAULT_LIMITS, RESEARCH_ROOT, ImageValidationError, ModelBusyError,
                      ModelResourceError, ModelError, get_embedder, ProtectedImagePolicy,
                      DevelopmentPolicy)

try:
    from secret import SERVICE_KEY
except ImportError:
    SERVICE_KEY = "여기에_인증키"
FLIGHT_URL = "http://apis.data.go.kr/B551177/statusOfBaggageClaimDesk/getFltArrivalsBaggageClaimDesk"
APP_DIR=Path(__file__).resolve().parent
MAX_REQUEST_BYTES=2*DEFAULT_LIMITS.max_bytes+256*1024


class UploadBodyLimit:
    """Bound multipart bodies before parsing, including chunked uploads."""
    def __init__(self, app, maximum=MAX_REQUEST_BYTES):
        self.app=app;self.maximum=maximum

    async def __call__(self, scope, receive, send):
        if scope['type']!='http' or scope.get('method')!='POST' or scope.get('path') not in {'/register','/search'}:
            return await self.app(scope,receive,send)
        lengths=[v for k,v in scope.get('headers',[]) if k.lower()==b'content-length']
        if len(lengths)>1:
            return await JSONResponse({'detail':'잘못된 요청 크기입니다.','reason':'invalid_content_length'},400)(scope,receive,send)
        if lengths:
            try:length=int(lengths[0])
            except (ValueError,OverflowError):length=-1
            if length<0:
                return await JSONResponse({'detail':'잘못된 요청 크기입니다.','reason':'invalid_content_length'},400)(scope,receive,send)
            if length>self.maximum:
                return await JSONResponse({'detail':'업로드 크기 제한을 초과했습니다.','reason':'request_too_large'},413)(scope,receive,send)
        chunks=[];count=0
        while True:
            message=await receive()
            if message['type']=='http.disconnect':return
            body=message.get('body',b'');count+=len(body)
            if count>self.maximum:
                return await JSONResponse({'detail':'업로드 크기 제한을 초과했습니다.','reason':'request_too_large'},413)(scope,receive,send)
            chunks.append(message)
            if not message.get('more_body',False):break
        index=0
        async def replay():
            nonlocal index
            if index<len(chunks):
                result=chunks[index];index+=1;return result
            return await receive()
        return await self.app(scope,replay,send)


def _read_upload(upload):
    try:
        raw=upload.file.read(DEFAULT_LIMITS.max_bytes+1)
        if len(raw)>DEFAULT_LIMITS.max_bytes:
            raise ImageValidationError('사진 용량 제한을 초과했습니다.',code='image_too_large')
        return raw
    finally:upload.file.close()


def create_app(*, embedder_factory=None, protection_policy=None, database_path=None, operating_point=None):
    @asynccontextmanager
    async def lifespan(api):
        started=time.perf_counter()
        api.state.model=(embedder_factory or get_embedder)()
        api.state.policy=DevelopmentPolicy(RESEARCH_ROOT,operating_point=operating_point or os.environ.get('MYCARRIER_DEV_OPERATING_POINT','fpir5'))
        api.state.protection=protection_policy or ProtectedImagePolicy.load(RESEARCH_ROOT)
        api.state.database=db.init_db(database_path or os.environ.get('MYCARRIER_DB_PATH',APP_DIR/'carriers.db'),api.state.model.metadata)
        api.state.instance_id=uuid.uuid4().hex
        api.state.startup_ms=(time.perf_counter()-started)*1000
        try:yield
        finally:
            api.state.shutdown_verification=api.state.model.verify_unchanged()

    api=FastAPI(title='MyCarrier API',version='0.11.0',lifespan=lifespan)
    api.add_middleware(UploadBodyLimit)
    origins=[s.strip() for s in os.environ.get('MYCARRIER_ALLOWED_ORIGINS','').split(',') if s.strip()]
    if origins:
        api.add_middleware(CORSMiddleware,allow_origins=origins,allow_methods=['GET','POST','DELETE'],allow_headers=['Content-Type'])

    @api.exception_handler(ImageValidationError)
    async def image_error(request,exc):
        status=413 if exc.code=='image_too_large' else 422
        messages={'two_photos_required':'등록 사진은 정확히 2장이어야 합니다.',
          'different_angles_confirmation_required':'서로 다른 각도의 사진인지 확인해주세요.',
          'duplicate_registration_photos':'같은 사진 대신 서로 다른 사진 2장을 선택해주세요.',
          'protected_image':'보호된 평가용 사진은 서비스 검증에 사용할 수 없습니다.'}
        return JSONResponse({'detail':messages.get(exc.code,'사진 형식·크기·손상 여부를 확인해주세요.'),'reason':exc.code},status)

    @api.exception_handler(ModelError)
    async def model_error(request,exc):
        reason='model_busy' if isinstance(exc,ModelBusyError) else 'model_resource_limit' if isinstance(exc,ModelResourceError) else 'model_unavailable'
        return JSONResponse({'detail':'모델이 요청을 처리할 수 없습니다. 잠시 후 다시 시도해주세요.','reason':reason},503)

    @api.exception_handler(db.GalleryChangedError)
    async def gallery_changed(request,exc):
        return JSONResponse({'detail':'검색 중 등록 목록이 바뀌었습니다. 다시 검색해주세요.','reason':'gallery_changed'},409)

    @api.exception_handler(db.StorageIntegrityError)
    async def storage_error(request,exc):
        return JSONResponse({'detail':'저장 데이터 검증에 실패했습니다. 복원 상태를 확인해주세요.','reason':'storage_integrity'},503)

    @api.exception_handler(sqlite3.OperationalError)
    async def db_error(request,exc):
        return JSONResponse({'detail':'저장소가 사용 중이거나 접근할 수 없습니다.','reason':'storage_unavailable'},503)

    @api.get('/')
    def home():return FileResponse(APP_DIR/'index.html')

    @api.get('/health')
    def health(verify_model:bool=False):
        return {'status':'ready','instance_id':api.state.instance_id,'model':api.state.model.metadata,
            'threshold_policy':api.state.policy.metadata,'gallery_version':db.gallery_version(),
            'carriers':db.count_carriers(),'startup_ms':api.state.startup_ms,
            'model_integrity':api.state.model.verify_unchanged() if verify_model else None,
            'protection':api.state.protection.summary,'development_only':True,'push_integration_enabled':False}

    @api.post('/register')
    def register(files:list[UploadFile]=File(...),flight_no:str=Form(''),display_name:str=Form(''),
                 different_angles_confirmed:bool=Form(False)):
        if len(files)!=2:
            for file in files:file.file.close()
            raise ImageValidationError('Exactly two photos required',code='two_photos_required')
        if len(flight_no)>32 or len(display_name)>80:raise HTTPException(422,'이름 또는 편명이 너무 깁니다.')
        try:
            return register_photos([_read_upload(file) for file in files],api.state.model,api.state.protection,
                flight_no=flight_no,display_name=display_name,different_angles_confirmed=different_angles_confirmed)
        except ValueError as exc:
            if isinstance(exc,(ImageValidationError,db.StorageIntegrityError,db.GalleryChangedError)):raise
            raise HTTPException(422,str(exc)) from exc
        finally:
            for file in files:file.file.close()

    @api.post('/search')
    def search(file:UploadFile=File(...),target_carrier_id:int|None=Form(None)):
        try:return search_photo(_read_upload(file),api.state.model,api.state.protection,
                                api.state.policy,target_carrier_id=target_carrier_id)
        except LookupError as exc:raise HTTPException(404,str(exc)) from exc
        except ValueError as exc:
            if isinstance(exc,(ImageValidationError,db.StorageIntegrityError,db.GalleryChangedError)):raise
            raise HTTPException(422,str(exc)) from exc

    @api.get('/carriers')
    def carriers():return db.get_carriers(api.state.model.metadata,include_embeddings=True)

    @api.get('/carriers/{carrier_id}')
    def carrier(carrier_id:int):
        value=db.get_carrier(carrier_id,api.state.model.metadata,include_embeddings=False)
        if value is None:raise HTTPException(404,'해당 캐리어가 없습니다.')
        return value

    @api.delete('/carriers/{carrier_id}')
    def delete_carrier(carrier_id:int):
        count=db.delete_carrier(carrier_id)
        if not count:raise HTTPException(404,'해당 캐리어가 없습니다.')
        return {'success':True,'remaining':db.count_carriers(),'gallery_version':db.gallery_version()}

    @api.delete('/carriers')
    def delete_all_carriers():
        raise HTTPException(405,'전체 삭제 대신 캐리어별 삭제를 사용해주세요.')

    @api.post('/notify')
    def notify(search_id:str=Form(...)):
        value=db.get_search_decision(search_id,api.state.model.metadata)
        if value is None:raise HTTPException(404,'서버 검색 판단이 없습니다.')
        return {'success':True,'search_id':search_id,'notification_recommended':value['notification_recommended'],
            'is_stale':value['is_stale'],'notified':False,'push_sent':False,
            'reason':value['stale_reason'] if value['is_stale'] else value['reason'],
            'message':'알림 판단만 제공합니다. 실제 푸시는 전송하지 않습니다.'}

    @api.post('/register_video')
    def register_video():
        raise HTTPException(501,'현재 개발 서비스는 사진 2장 등록만 지원합니다.')

    @api.get('/flight')
    def flight_route(flight_no:str):
        try:return get_flight(flight_no)
        except (requests.RequestException,ValueError,KeyError,TypeError):raise HTTPException(503,'항공편 정보를 확인할 수 없습니다.')

    @api.get('/arrivals')
    def arrivals_route():
        try:return arrivals()
        except (requests.RequestException,ValueError,KeyError,TypeError):raise HTTPException(503,'도착편 정보를 확인할 수 없습니다.')
    return api


# ---------- ④ 항공편 (실연동) ----------
def _fmt_time(t):   # "202611100032" → "00:32"
    return f"{t[8:10]}:{t[10:12]}" if t and len(t) >= 12 else None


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


app=create_app()
