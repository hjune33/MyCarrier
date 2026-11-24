"""MyCarrier local two-photo registration and fixed Last2 search API."""
from contextlib import asynccontextmanager
from pathlib import Path
import json
import io
import os
import sqlite3
import time
import uuid
from dataclasses import replace

import requests
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from demo_auth import DemoAuth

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
MAX_REQUEST_BYTES=5*DEFAULT_LIMITS.max_bytes+512*1024
# Optional read-only reuse of the user-specified deployed flight service.
FLIGHT_SERVICE_BASE=os.environ.get('MYCARRIER_FLIGHT_API_BASE','').rstrip('/')
if FLIGHT_SERVICE_BASE and FLIGHT_SERVICE_BASE != 'http://16.178.148.78:8000':
    raise ValueError('Flight relay must use the existing approved deployment')


class UploadBodyLimit:
    """Bound multipart bodies before parsing, including chunked uploads."""
    def __init__(self, app, maximum=MAX_REQUEST_BYTES):
        self.app=app;self.maximum=maximum

    async def __call__(self, scope, receive, send):
        path=scope.get('path','')
        frame_upload=path.startswith('/live/sessions/') and path.endswith('/frames')
        if scope['type']!='http' or scope.get('method')!='POST' or (path not in {'/register','/search','/roi/proposals','/register/guided','/registration/guided/check'} and not frame_upload):
            return await self.app(scope,receive,send)
        route_limit=(1024*1024+64*1024 if frame_upload or path=='/registration/guided/check'
                     else 5*1024*1024+128*1024 if path=='/register/guided'
                     else MAX_REQUEST_BYTES if path=='/register' else 2*DEFAULT_LIMITS.max_bytes+256*1024)
        maximum=min(self.maximum,route_limit)
        lengths=[v for k,v in scope.get('headers',[]) if k.lower()==b'content-length']
        if len(lengths)>1:
            return await JSONResponse({'detail':'잘못된 요청 크기입니다.','reason':'invalid_content_length'},400)(scope,receive,send)
        if lengths:
            try:length=int(lengths[0])
            except (ValueError,OverflowError):length=-1
            if length<0:
                return await JSONResponse({'detail':'잘못된 요청 크기입니다.','reason':'invalid_content_length'},400)(scope,receive,send)
            if length>maximum:
                return await JSONResponse({'detail':'업로드 크기 제한을 초과했습니다.','reason':'request_too_large'},413)(scope,receive,send)
        chunks=[];count=0
        while True:
            message=await receive()
            if message['type']=='http.disconnect':return
            body=message.get('body',b'');count+=len(body)
            if count>maximum:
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


def create_app(*, embedder_factory=None, protection_policy=None, database_path=None, operating_point=None,
               live_enabled=None, detector_factory=None, demo_password=None, frontend_path=None):
    enabled = live_enabled if live_enabled is not None else os.environ.get('MYCARRIER_LIVE_ENABLED') == '1'
    password = demo_password if demo_password is not None else os.environ.get('MYCARRIER_DEMO_PASSWORD', '')
    if enabled and not password and detector_factory is None:
        raise RuntimeError('Live demo requires a configured demo password before external access')
    db_path = database_path or os.environ.get('MYCARRIER_DB_PATH', APP_DIR/'carriers.db')
    auth = DemoAuth(password, secret_path=str(db_path)+'.demo-secret')
    @asynccontextmanager
    async def lifespan(api):
        started=time.perf_counter()
        api.state.model=(embedder_factory or get_embedder)()
        api.state.policy=DevelopmentPolicy(RESEARCH_ROOT,operating_point=operating_point or os.environ.get('MYCARRIER_DEV_OPERATING_POINT','fpir5'))
        api.state.protection=protection_policy or ProtectedImagePolicy.load(RESEARCH_ROOT)
        api.state.database=db.init_db(database_path or os.environ.get('MYCARRIER_DB_PATH',APP_DIR/'carriers.db'),api.state.model.metadata)
        from carrier_service.scheduler import InferenceScheduler
        from live_store import LiveStore
        api.state.scheduler=InferenceScheduler()
        api.state.live_store=LiveStore(str(db.DB_PATH)+'.live.sqlite3')
        api.state.live_enabled=bool(enabled)
        api.state.detector=None
        if enabled:
            try:
                if detector_factory is not None:
                    api.state.detector=detector_factory()
                else:
                    from carrier_service.detector import YoloDetector
                    api.state.detector=YoloDetector(RESEARCH_ROOT)
            except Exception:
                api.state.scheduler.close()
                raise
        api.state.instance_id=uuid.uuid4().hex
        api.state.startup_ms=(time.perf_counter()-started)*1000
        try:yield
        finally:
            api.state.scheduler.close()
            if api.state.detector is not None and hasattr(api.state.detector,'verify_unchanged'):
                api.state.detector_shutdown_verification=api.state.detector.verify_unchanged()
            api.state.shutdown_verification=api.state.model.verify_unchanged()

    api=FastAPI(title='MyCarrier API',version='0.11.0',lifespan=lifespan)
    api.state.demo_auth=auth
    api.add_middleware(UploadBodyLimit)
    auth.install(api)
    static_path=APP_DIR/'static'
    from live_routes import install_live_routes
    install_live_routes(api)
    origins=[s.strip() for s in os.environ.get('MYCARRIER_ALLOWED_ORIGINS','').split(',') if s.strip()]
    if origins:
        api.add_middleware(CORSMiddleware,allow_origins=origins,allow_methods=['GET','POST','DELETE'],allow_headers=['Content-Type'])

    @api.exception_handler(ImageValidationError)
    async def image_error(request,exc):
        status=413 if exc.code=='image_too_large' else 422
        messages={'two_photos_required':'등록 사진은 정확히 2장이어야 합니다.',
          'different_angles_confirmation_required':'서로 다른 각도의 사진인지 확인해주세요.',
          'duplicate_registration_photos':'같은 사진이 반복됐어요. 서로 다른 방향을 다시 촬영하거나 다른 사진을 선택해주세요.',
          'invalid_roi':'사진 안에서 캐리어 전체가 들어오도록 영역을 다시 지정해주세요.',
          'roi_too_small':'캐리어 영역이 너무 작습니다. 영역을 넓히거나 더 가까운 사진을 선택해주세요.',
          'roi_source_mismatch':'사진이 바뀌었습니다. 새 사진의 캐리어 영역을 다시 확인해주세요.',
          'live_jpeg_required':'카메라 사진을 읽지 못했습니다. 촬영을 다시 시작해주세요.',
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

    from flutter_frontend import install_flutter_frontend
    flutter_index = install_flutter_frontend(api, frontend_path or os.environ.get('MYCARRIER_FLUTTER_WEB_ROOT'))
    if static_path.is_dir():
        api.mount('/static',StaticFiles(directory=static_path),name='static')

    @api.get('/')
    def home():return FileResponse(flutter_index or APP_DIR/'index.html')

    @api.get('/health')
    def health(verify_model:bool=False):
        return {'status':'ready','instance_id':api.state.instance_id,'model':api.state.model.metadata,
            'live_enabled':api.state.live_enabled,
            'detector':getattr(api.state.detector,'metadata',None),
            'threshold_policy':api.state.policy.metadata,'gallery_version':db.gallery_version(),
            'carriers':db.count_carriers(),'startup_ms':api.state.startup_ms,
            'model_integrity':api.state.model.verify_unchanged() if verify_model else None,
            'protection':api.state.protection.summary,'development_only':True,'push_integration_enabled':False}

    @api.post('/register')
    def register(files:list[UploadFile]=File(...),flight_no:str=Form(''),display_name:str=Form(''),
                 different_angles_confirmed:bool=Form(False),rois:str|None=Form(None),views:str|None=Form(None)):
        if len(files) not in (2,5) or views is not None and len(files)!=5:
            for file in files:file.file.close()
            raise ImageValidationError('정면·측면·후면·상단·하단 사진 5장이 필요해요.' if views is not None else 'Exactly two photos required',
                                       code='five_photos_required' if views is not None else 'two_photos_required')
        if len(flight_no)>32 or len(display_name)>80:raise HTTPException(422,'이름 또는 편명이 너무 깁니다.')
        try:
            result=register_photos([_read_upload(file) for file in files],api.state.model,api.state.protection,
                flight_no=flight_no,display_name=display_name,different_angles_confirmed=different_angles_confirmed,
                rois=json.loads(rois) if rois is not None else None,scheduler=api.state.scheduler,
                views=json.loads(views) if views is not None else None)
            # The shared web demo needs metadata, never raw prototype vectors.
            return {key:value for key,value in result.items() if key!='embedding'} if auth.enabled else result
        except ValueError as exc:
            if isinstance(exc,(ImageValidationError,db.StorageIntegrityError,db.GalleryChangedError)):raise
            raise HTTPException(422,str(exc)) from exc
        finally:
            for file in files:file.file.close()

    @api.post('/search')
    def search(file:UploadFile=File(...),target_carrier_id:int|None=Form(None),roi:str|None=Form(None)):
        try:return search_photo(_read_upload(file),api.state.model,api.state.protection,
                                api.state.policy,target_carrier_id=target_carrier_id,
                                roi=json.loads(roi) if roi is not None else None,scheduler=api.state.scheduler)
        except LookupError as exc:raise HTTPException(404,str(exc)) from exc
        except ValueError as exc:
            if isinstance(exc,(ImageValidationError,db.StorageIntegrityError,db.GalleryChangedError)):raise
            raise HTTPException(422,str(exc)) from exc

    @api.post('/registration/guided/check')
    def guided_check(file:UploadFile=File(...),region:str|None=Form(None)):
        from guided_registration import inspect_capture
        try:
            return inspect_capture(_read_upload(file),api.state.detector,api.state.protection,
                                   api.state.scheduler,json.loads(region) if region is not None else None)
        except (TypeError,ValueError) as exc:
            if isinstance(exc,ImageValidationError):raise
            raise HTTPException(422,'촬영 영역을 확인해주세요.') from exc

    @api.post('/register/guided')
    def guided_register(files:list[UploadFile]=File(...),regions:str=Form(...),
                        views_confirmed:bool=Form(False),flight_no:str=Form(''),display_name:str=Form('')):
        from guided_registration import register_guided
        try:
            if len(files)!=5:
                raise ImageValidationError('정면·측면·후면·상단·하단 사진 5장이 필요해요.',code='five_photos_required')
            if len(flight_no)>32 or len(display_name)>80:raise HTTPException(422,'이름 또는 편명이 너무 깁니다.')
            result=register_guided([_read_upload(file) for file in files],json.loads(regions),
                api.state.model,api.state.detector,api.state.protection,api.state.scheduler,
                confirmed=views_confirmed,flight_no=flight_no,display_name=display_name)
            return {key:value for key,value in result.items() if key!='embedding'}
        except (TypeError,ValueError) as exc:
            if isinstance(exc,(ImageValidationError,db.StorageIntegrityError,db.GalleryChangedError)):raise
            raise HTTPException(422,'촬영 데이터와 영역을 확인해주세요.') from exc
        finally:
            for file in files:file.file.close()

    @api.get('/carriers')
    def carriers():return db.get_carriers(api.state.model.metadata,include_embeddings=not auth.enabled)

    @api.post('/roi/proposals')
    def proposals(file:UploadFile=File(...)):
        from carrier_service.roi import suggest_rois
        from embedder import decode_image
        with decode_image(_read_upload(file),
                forbidden_raw_sha256=api.state.protection.forbidden_raw_sha256,
                forbidden_pixel_sha256=api.state.protection.forbidden_pixel_sha256) as decoded:
            if api.state.detector is None:
                return suggest_rois(decoded,None)
            owned=replace(decoded,image=decoded.image.copy())
            def infer():
                try:return suggest_rois(owned,api.state.detector)
                finally:owned.close()
            try:return api.state.scheduler.run(infer)
            except ModelError:
                # A valid source still supports manual selection. Never invent a box.
                return {**suggest_rois(decoded,None),
                    'warning':'자동 탐지를 사용할 수 없어 영역을 직접 지정해주세요.'}

    @api.get('/carriers/{carrier_id}')
    def carrier(carrier_id:int):
        value=db.get_carrier(carrier_id,api.state.model.metadata,include_embeddings=False)
        if value is None:raise HTTPException(404,'해당 캐리어가 없습니다.')
        return value

    @api.get('/carriers/{carrier_id}/photos/{view}')
    def registration_photo(carrier_id:int,view:str,preview:bool=False):
        photo=db.get_carrier_photo(carrier_id,view,include_metadata=True)
        if photo is None:raise HTTPException(404,'저장된 촬영 사진이 없습니다.')
        raw=photo['data'];fmt=photo['format']
        if preview and fmt!='JPEG':
            from carrier_ops import _decode
            with _decode(raw,api.state.protection) as decoded:
                decoded.image.thumbnail((1024,1024))
                buffer=io.BytesIO();decoded.image.save(buffer,format='JPEG',quality=90);raw=buffer.getvalue()
            fmt='JPEG'
        media={'JPEG':'image/jpeg','PNG':'image/png','WEBP':'image/webp','HEIC':'image/heic','HEIF':'image/heif','AVIF':'image/avif'}.get(fmt,'application/octet-stream')
        return Response(raw,media_type=media,headers={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'})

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
    if FLIGHT_SERVICE_BASE:
        response=requests.get(FLIGHT_SERVICE_BASE+'/arrivals',timeout=5)
        response.raise_for_status()
        value=response.json()
        if not isinstance(value,list):raise ValueError('Invalid flight service response')
        return value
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
    if FLIGHT_SERVICE_BASE:
        response=requests.get(FLIGHT_SERVICE_BASE+'/flight',params={'flight_no':flight_no.upper()},timeout=5)
        response.raise_for_status()
        value=response.json()
        if not isinstance(value,dict):raise ValueError('Invalid flight service response')
        return value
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
