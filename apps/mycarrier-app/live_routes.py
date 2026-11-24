"""Bounded single-camera demo, conservative Track voting and web events.

Track numbers are display identifiers, never physical-identity ground truth.
The fixed photograph threshold is experimental under the new ROI/video input.
"""
from __future__ import annotations

import asyncio
import threading
import time

import anyio

from fastapi import File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

import db
from embedder import ImageValidationError, decode_image
from carrier_service.images import ImageLimits
from carrier_service.model import ModelUnavailableError
from carrier_service.roi import ROI_POLICY_SHA256, prepare_roi
from registration_policy import gallery_compatible
from live_store import LiveStateError, model_identity
from video_reid.detection import IoUTracker, box_iou


FRAME_LIMITS = ImageLimits(max_bytes=1024 * 1024, max_pixels=1280 * 1280,
                           max_edge=1280, min_edge=32)


class TrackEvidence:
    """Frame-independent score decisions; no Query embedding averaging."""
    def __init__(self, *, tracker_factory=IoUTracker):
        self._factory = tracker_factory
        self.reset()

    def reset(self):
        self.tracker = self._factory(iou_threshold=.30, max_missed=2, min_hits=2)
        self.votes = {}
        self.context = None
        self.last_time = None
        self.size = None

    @staticmethod
    def _ambiguous(detections, previous):
        if any(box_iou(a.xyxy, b.xyxy) >= .30
               for index, a in enumerate(detections) for b in detections[index + 1:]):
            return True
        old = [row['last_xyxy'] for row in previous if row['state'] != 'ended']
        links = [[box_iou(box, det.xyxy) >= .30 for det in detections] for box in old]
        return (any(sum(row) > 1 for row in links)
                or any(sum(row[col] for row in links) > 1 for col in range(len(detections))))

    def process(self, decoded, detections, *, sequence, now, context, model, policy, gallery):
        if (self.context != context or self.size != (decoded.width, decoded.height)
                or self.last_time is not None and (now <= self.last_time or now - self.last_time >= 1.)
                or len(self.tracker.summaries()) > 128):
            self.reset()
        self.context, self.size = context, (decoded.width, decoded.height)
        self.last_time = now
        if len(detections) > 4:
            self.reset()
            return {'status': 'crowded', 'detections': [], 'candidates': []}
        if self._ambiguous(detections, self.tracker.summaries()):
            self.reset()
            return {'status': 'ambiguous_tracking', 'detections': [
                {'xyxy': list(det.xyxy), 'confidence': det.confidence,
                 'track_id': None, 'accepted': False, 'confirmed': False,
                 'reason': 'ambiguous_tracking'} for det in detections], 'candidates': []}
        rows = self.tracker.update(detections, frame_index=sequence, timestamp_seconds=now,
                                   width=decoded.width, height=decoded.height)
        present = {row['track_id'] for row in rows}
        self.votes = {key: value for key, value in self.votes.items() if key in present}
        candidates = []
        for row in rows:
            track_id, box = row['track_id'], row['xyxy']
            row.update(top1_id=None, similarity=None, accepted=False, confirmed=False)
            reason = None
            if min(box[2] - box[0], box[3] - box[1]) < 64:
                reason = 'roi_too_small'
            elif box[0] <= 1 or box[1] <= 1 or box[2] >= decoded.width - 1 or box[3] >= decoded.height - 1:
                reason = 'roi_at_frame_border'
            elif not gallery:
                reason = 'gallery_empty'
            if reason:
                self.votes.pop(track_id, None)
                row.update(reason=reason, confirming_observations=0)
                continue
            image, _ = prepare_roi(decoded, {'source_sha256': decoded.raw_sha256, 'box': box})
            try:
                vector = model.embed(image).vector
            finally:
                image.close()
            decision = policy.decide(vector, gallery)
            row.update(top1_id=decision['top1_id'], similarity=decision['similarity'],
                       accepted=decision['accepted'], reason=decision['reason'])
            if not decision['accepted']:
                self.votes.pop(track_id, None)
                row['confirming_observations'] = 0
                continue
            existing = self.votes.get(track_id)
            if existing is None or existing['carrier_id'] != decision['top1_id']:
                existing = {'carrier_id': decision['top1_id'], 'observations': []}
            observations = [(stamp, score) for stamp, score in existing['observations'] if now - stamp <= 2.]
            if not observations or now - observations[-1][0] >= .25:
                observations.append((now, decision['similarity']))
            existing['observations'] = observations[-3:]
            self.votes[track_id] = existing
            row['confirming_observations'] = len(existing['observations'])
            if len(existing['observations']) == 3 and row['track_state'] == 'confirmed':
                row['confirmed'] = True
                candidates.append({'carrier_id': decision['top1_id'], 'top1_id': decision['top1_id'],
                    'similarity': min(score for _, score in existing['observations']),
                    'threshold': policy.threshold, 'operating_point': policy.operating_point,
                    'track_id': track_id, 'confirmation_count': 3,
                    'score_aggregation': 'minimum_of_three_confirming_cosines',
                    'model_version': model.metadata['model_version'],
                    'model_identity_sha256': model_identity(model.metadata),
                    'gallery_version': context[1], 'roi_policy_sha256': ROI_POLICY_SHA256})
        return {'status': 'processed' if gallery else 'gallery_empty',
                'detections': rows, 'candidates': candidates}


class LiveRuntime:
    def __init__(self, api):
        self.api = api
        self.engines = {}
        self.lock = threading.Lock()

    def reset(self, session_id):
        with self.lock:
            self.engines.pop(session_id, None)

    def reset_all(self):
        with self.lock:
            self.engines.clear()

    def process(self, session_id, claim, raw):
        state = self.api.state
        if state.live_store.clock() > claim['deadline']:
            raise LiveStateError('이 프레임은 만료됐습니다.', reason='frame_expired')
        if state.detector is None:
            raise ModelUnavailableError('Video detector is disabled or unavailable')
        with decode_image(raw, limits=FRAME_LIMITS,
                forbidden_raw_sha256=state.protection.forbidden_raw_sha256,
                forbidden_pixel_sha256=state.protection.forbidden_pixel_sha256) as decoded:
            if decoded.original_format != 'JPEG':
                raise ImageValidationError('Live frames must be JPEG', code='live_jpeg_required')
            snapshot = db.get_gallery_snapshot(state.model.metadata)
            gallery = [row for row in snapshot['carriers'] if gallery_compatible(row)]
            context = (claim['segment_id'], snapshot['gallery_version'],
                       model_identity(state.model.metadata), ROI_POLICY_SHA256)
            detections = state.detector.detect(decoded.image)
            with self.lock:
                engine = self.engines.setdefault(session_id, TrackEvidence())
                result = engine.process(decoded, detections, sequence=claim['sequence'],
                    now=claim['received_at'], context=context,
                    model=state.model, policy=state.policy, gallery=gallery)
            if model_identity(state.model.metadata) != context[2]:
                raise LiveStateError('모델 상태가 바뀌었습니다.', reason='model_changed')
            committed = state.live_store.finish_frame(claim, result.pop('candidates'),
                gallery_path=db.DB_PATH, gallery_version=snapshot['gallery_version'])
            return committed | result | {'width': decoded.width, 'height': decoded.height,
                'sequence': claim['sequence'], 'gallery_version': snapshot['gallery_version'],
                'gallery_size': len(gallery), 'excluded_incompatible_count':
                    len(snapshot['excluded_carriers']) + len(snapshot['carriers']) - len(gallery),
                'roi_policy_sha256': ROI_POLICY_SHA256, 'push_sent': False,
                'development_only': True, 'current_video_fpir_guaranteed': False}


def _client(request):
    return getattr(request.state, 'demo_client_id', 'local')


def _event_status(event, metadata, snapshot, replay_until):
    compatible_ids = {row['carrier_id'] for row in snapshot['carriers'] if gallery_compatible(row)}
    stale = (event['gallery_version'] != snapshot['gallery_version']
             or event['model_identity_sha256'] != model_identity(metadata)
             or event['roi_policy_sha256'] != ROI_POLICY_SHA256
             or event['carrier_id'] not in compatible_ids)
    return event | {'is_stale': stale, 'replayed': event['event_id'] <= replay_until,
                    'notification_recommended': not stale, 'push_sent': False}


def install_live_routes(api):
    runtime = LiveRuntime(api)
    api.state.live_runtime = runtime

    def require_enabled():
        if not getattr(api.state, 'live_enabled', True) or api.state.detector is None:
            raise ModelUnavailableError('Video detector is disabled or unavailable')

    @api.exception_handler(LiveStateError)
    async def state_error(request, error):
        from fastapi.responses import JSONResponse
        return JSONResponse({'detail': str(error), 'reason': error.reason}, error.status)

    @api.get('/live/sessions')
    def sessions(request: Request):
        return {'success': True, 'sessions': api.state.live_store.list_sessions(_client(request))}

    @api.post('/live/sessions')
    def create_session(request: Request):
        require_enabled()
        result = api.state.live_store.create(_client(request))
        runtime.reset_all()
        return result

    @api.post('/live/sessions/{session_id}/resume')
    def resume_session(session_id: str, request: Request):
        require_enabled()
        result = api.state.live_store.resume(session_id, _client(request))
        runtime.reset(session_id)
        return result

    @api.delete('/live/sessions/{session_id}')
    def end_session(session_id: str, request: Request):
        require_enabled()
        result = api.state.live_store.end(session_id, _client(request))
        runtime.reset(session_id)
        return result

    @api.post('/live/sessions/{session_id}/frames')
    async def frame(session_id: str, request: Request, file: UploadFile = File(...),
                    segment_id: str = Form(...), sequence: int = Form(...), ticket: str = Form(...)):
        claim = None
        try:
            require_enabled()
            raw = await file.read(FRAME_LIMITS.max_bytes + 1)
            if len(raw) > FRAME_LIMITS.max_bytes:
                raise ImageValidationError('Live frame upload too large', code='image_too_large')
            claim = await run_in_threadpool(api.state.live_store.begin_frame,
                session_id, _client(request), segment_id, sequence, ticket)
            return await run_in_threadpool(api.state.scheduler.run,
                lambda: runtime.process(session_id, claim, raw), live=True)
        except BaseException:
            if claim is not None:
                # Even a disconnected request must relinquish its claim. Store
                # writer waits and the model-worker lock must not block the ASGI
                # event loop or the unrelated viewers' WebSocket heartbeat.
                with anyio.CancelScope(shield=True):
                    await run_in_threadpool(api.state.live_store.abort_frame, claim)
                    await run_in_threadpool(runtime.reset, session_id)
            raise
        finally:
            await file.close()

    @api.websocket('/live/sessions/{session_id}/events')
    async def events(websocket: WebSocket, session_id: str):
        auth = getattr(api.state, 'demo_auth', None)
        if auth is None or await auth.authorize_websocket(websocket) is None:
            if auth is None:
                await websocket.close(code=1008)
            return
        try:
            after = int(websocket.query_params.get('after_event_id', '0'))
            carrier = websocket.query_params.get('carrier_id')
            carrier = int(carrier) if carrier is not None and carrier != '' else None
            if after < 0 or carrier is not None and carrier < 1:
                raise ValueError('Invalid cursor or target')
            await run_in_threadpool(api.state.live_store.session, session_id)
        except (ValueError, LiveStateError):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        replay_until = await run_in_threadpool(api.state.live_store.latest_event_id, session_id)
        last_heartbeat = 0.
        try:
            while True:
                if not (await run_in_threadpool(auth.status, websocket))['authenticated']:
                    await websocket.close(code=4401)
                    return
                batch = await run_in_threadpool(api.state.live_store.events,
                    session_id, after=after, carrier_id=carrier)
                snapshot = await run_in_threadpool(db.get_gallery_snapshot, api.state.model.metadata)
                for event in batch:
                    await websocket.send_json({'type': 'event', 'event': _event_status(
                        event, api.state.model.metadata, snapshot, replay_until)})
                    after = event['event_id']
                now = time.monotonic()
                if now - last_heartbeat >= 5.:
                    session = await run_in_threadpool(api.state.live_store.session, session_id)
                    await websocket.send_json({'type': 'heartbeat', 'status': session['status'],
                        'latest_event_id': await run_in_threadpool(api.state.live_store.latest_event_id, session_id)})
                    last_heartbeat = now
                try:
                    await asyncio.wait_for(websocket.receive_text(), timeout=.25)
                except asyncio.TimeoutError:
                    pass
        except (WebSocketDisconnect, RuntimeError):
            return
