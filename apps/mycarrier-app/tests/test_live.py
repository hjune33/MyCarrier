"""Synthetic camera/session regressions; no research images or real model.

These tests establish state/notification behavior, not video Re-ID accuracy.
"""
from __future__ import annotations

import hashlib
import io
import asyncio
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'services'))
sys.path.insert(0, str(APP))

import db
from carrier_service.images import ImageValidationError
from carrier_service.model import EmbeddingResult, ModelError
from carrier_service.decision import DevelopmentPolicy
from carrier_service.protection import ProtectedImagePolicy
from carrier_service.roi import ROI_POLICY_VERSION, ROI_POLICY_SHA256
from live_routes import install_live_routes
from live_store import LiveStateError, LiveStore, model_identity
from video_reid.detection import Detection


class Clock:
    def __init__(self):
        self.value = 100.

    def __call__(self):
        return self.value

    def advance(self, seconds=.5):
        self.value += seconds


class Model:
    def __init__(self):
        self.calls = 0
        self.metadata = {'model_version': 'synthetic-live-test', 'dimension': 128,
                         'preprocessing_sha256': '1' * 64,
                         'checkpoint_sha256': '2' * 64, 'model_state_sha256': '3' * 64}
        self.hook = None

    def embed(self, image):
        self.calls += 1
        if self.hook:
            self.hook()
        index = int(np.argmax(np.asarray(image).mean(axis=(0, 1))))
        vector = np.zeros(128, dtype=np.float32)
        vector[index] = 1.
        return EmbeddingResult(vector, {}, {})


class Detector:
    def __init__(self):
        self.boxes = [Detection((20., 20., 160., 160.), .8)]

    def detect(self, image):
        return list(self.boxes)


class Scheduler:
    def run(self, fn, live=False):
        assert live is True
        return fn()


class Auth:
    allowed = True

    def status(self, connection):
        return {'authenticated': self.allowed}

    async def authorize_websocket(self, ws):
        if not self.allowed:
            await ws.close(code=1008)
            return None
        return 'publisher'


def image_bytes(color=(210, 20, 10), *, size=(192, 192), fmt='JPEG'):
    with Image.new('RGB', size, color) as image:
        out = io.BytesIO()
        image.save(out, format=fmt)
        return out.getvalue()


def registration(model, *, index=0, roi=True):
    vector = np.zeros(128, dtype=np.float32)
    vector[index] = 1
    images = []
    for raw, pixel in [('a' * 64, 'b' * 64), ('c' * 64, 'd' * 64)]:
        item = {'raw_sha256': raw, 'pixel_sha256': pixel, 'width': 192, 'height': 192}
        if roi:
            item['roi'] = {'policy_version': ROI_POLICY_VERSION, 'policy_sha256': ROI_POLICY_SHA256,
                           'source_sha256': raw, 'crop_pixel_sha256': pixel,
                           'input_pixel_sha256': pixel, 'box': [20, 20, 160, 160]}
        images.append(item)
    return db.register_carrier_record('', vector, model.metadata, images,
                                      display_name='합성 캐리어', different_angles_confirmed=True)


@pytest.fixture
def setup(tmp_path):
    clock, model, detector, auth = Clock(), Model(), Detector(), Auth()
    db.init_db(tmp_path / 'gallery.sqlite3', model.metadata)
    store = LiveStore(tmp_path / 'live.sqlite3', clock=clock, wall_clock=clock)
    app = FastAPI()

    @app.middleware('http')
    async def identity(request, call_next):
        request.state.demo_client_id = request.headers.get('X-Demo-Client', 'publisher')
        return await call_next(request)

    @app.exception_handler(ImageValidationError)
    async def image_error(request, error):
        return JSONResponse({'detail': str(error), 'reason': error.code},
                            413 if error.code == 'image_too_large' else 422)

    @app.exception_handler(ModelError)
    async def model_error(request, error):
        return JSONResponse({'detail': 'Synthetic model is unavailable'}, 503)

    app.state.model, app.state.detector = model, detector
    app.state.policy = DevelopmentPolicy(ROOT)
    app.state.protection = ProtectedImagePolicy([], [], summary={'synthetic_test': True})
    app.state.scheduler, app.state.demo_auth, app.state.live_store = Scheduler(), auth, store
    app.state.live_enabled = True
    install_live_routes(app)
    with TestClient(app) as client:
        yield SimpleNamespace(app=app, client=client, model=model, detector=detector,
                              store=store, clock=clock, auth=auth)


def start(env):
    response = env.client.post('/live/sessions')
    assert response.status_code == 200, response.text
    return response.json()


def frame(env, session, *, sequence=None, color=(210, 20, 10), raw=None, advance=.5):
    sequence = session.get('sequence', -1) + 1 if sequence is None else sequence
    response = env.client.post(f"/live/sessions/{session['session_id']}/frames",
        data={'segment_id': session['segment_id'], 'sequence': sequence, 'ticket': session['ticket']},
        files={'file': ('frame.jpg', raw if raw is not None else image_bytes(color), 'image/jpeg')})
    if response.status_code == 200:
        session.update(response.json())
    env.clock.advance(advance)
    return response


def confirm(env, session):
    results = [frame(env, session) for _ in range(3)]
    assert all(response.status_code == 200 for response in results), [r.text for r in results]
    return results


def test_create_single_camera_publisher_binding_and_no_ticket_in_listing(setup):
    env = setup
    session = start(env)
    assert env.client.post('/live/sessions').status_code == 409
    listing = env.client.get('/live/sessions', headers={'X-Demo-Client': 'viewer'}).json()['sessions']
    assert len(listing) == 1 and listing[0]['can_publish'] is False
    assert 'ticket' not in listing[0] and 'publisher' not in listing[0]
    assert env.client.post(f"/live/sessions/{session['session_id']}/resume",
                           headers={'X-Demo-Client': 'viewer'}).status_code == 403
    assert env.client.delete(f"/live/sessions/{session['session_id']}",
                             headers={'X-Demo-Client': 'viewer'}).status_code == 403


def test_three_separated_observations_emit_once_without_embedding_leak(setup):
    env = setup
    carrier = registration(env.model)
    session = start(env)
    first, second, third = confirm(env, session)
    assert first.json()['events'] == second.json()['events'] == []
    assert [r.json()['detections'][0]['confirming_observations'] for r in [first, second, third]] == [1, 2, 3]
    event = third.json()['events'][0]
    assert event['carrier_id'] == carrier['carrier_id'] and event['confirmation_count'] == 3
    assert event['similarity'] == pytest.approx(1.) and event['push_sent'] is False
    assert 'embedding' not in str(event) and 'thumbnail' not in event
    assert frame(env, session).json()['events'] == []
    assert len(env.store.events(session['session_id'])) == 1


def test_unknown_is_rejected_and_does_not_accumulate(setup):
    env = setup
    registration(env.model)
    session = start(env)
    for _ in range(4):
        response = frame(env, session, color=(10, 220, 20)).json()
        assert response['events'] == []
        assert response['detections'][0]['accepted'] is False
        assert response['detections'][0]['confirming_observations'] == 0
    assert env.store.events(session['session_id']) == []


@pytest.mark.parametrize('legacy', [False, True])
def test_empty_or_legacy_gallery_never_calls_embedder(setup, legacy):
    env = setup
    if legacy:
        registration(env.model, roi=False)
    session = start(env)
    result = frame(env, session).json()
    assert result['gallery_size'] == 0 and result['status'] == 'gallery_empty'
    assert result['events'] == [] and env.model.calls == 0
    assert result['excluded_incompatible_count'] == int(legacy)


@pytest.mark.parametrize('kind', ['small', 'border', 'crowded', 'overlap'])
def test_unsafe_regions_or_ambiguous_detections_do_not_infer(setup, kind):
    env = setup
    registration(env.model)
    if kind == 'small':
        env.detector.boxes = [Detection((20., 20., 40., 60.), .9)]
    elif kind == 'border':
        env.detector.boxes = [Detection((0., 20., 160., 160.), .9)]
    elif kind == 'crowded':
        env.detector.boxes = [Detection((20., 20., 160., 160.), .9)] * 5
    else:
        env.detector.boxes = [Detection((20., 20., 160., 160.), .9), Detection((30., 30., 170., 170.), .9)]
    session = start(env)
    for _ in range(3):
        assert frame(env, session).json()['events'] == []
    assert env.model.calls == 0


def test_gap_and_ambiguous_intervening_frame_reset_old_evidence(setup):
    env = setup
    registration(env.model)
    session = start(env)
    frame(env, session)
    frame(env, session)
    original = env.detector.boxes
    env.detector.boxes = original * 2
    assert frame(env, session).json()['status'] == 'ambiguous_tracking'
    env.detector.boxes = original
    result = frame(env, session).json()
    assert result['events'] == [] and result['detections'][0]['confirming_observations'] == 1
    env.clock.advance(.6)  # >1s between this and the last observation.
    result = frame(env, session).json()
    assert result['events'] == [] and result['detections'][0]['confirming_observations'] == 1


def test_competing_top1_resets_three_vote_requirement(setup):
    env = setup
    registration(env.model)
    green = registration(env.model, index=1)
    session = start(env)
    frame(env, session)
    frame(env, session)
    for _ in range(2):
        result = frame(env, session, color=(10, 220, 20)).json()
        assert result['events'] == []
    result = frame(env, session, color=(10, 220, 20)).json()
    assert result['events'][0]['carrier_id'] == green['carrier_id']


def test_server_limits_transmission_rate_without_consuming_retry_ticket(setup):
    env = setup
    registration(env.model)
    session = start(env)
    assert frame(env, session, advance=.05).status_code == 200
    for _ in range(2):
        response = frame(env, session, advance=.05)
        assert response.status_code == 429 and response.json()['reason'] == 'frame_rate_limit'
    env.clock.advance(.4)
    assert frame(env, session).status_code == 200
    assert env.model.calls == 2


def test_expired_frame_requires_resume_before_inference(setup):
    env = setup
    registration(env.model)
    session = start(env)
    env.clock.advance(2.1)
    response = frame(env, session)
    assert response.status_code == 409 and response.json()['reason'] == 'frame_expired'
    assert env.model.calls == 0
    resumed = env.client.post(f"/live/sessions/{session['session_id']}/resume").json()
    assert resumed['segment_id'] != session['segment_id']
    assert frame(env, resumed).status_code == 200


def test_ticket_reuse_sequence_reversal_and_wrong_segment_are_rejected(setup):
    env = setup
    session = start(env)
    initial = dict(session)
    assert frame(env, session).status_code == 200
    assert frame(env, initial, sequence=1).status_code == 409
    assert frame(env, session, sequence=0).json()['reason'] == 'stale_sequence'
    wrong = dict(session, segment_id='not-this-segment')
    assert frame(env, wrong).json()['reason'] == 'segment_changed'


def test_expiry_during_inference_cannot_store_event(setup):
    env = setup
    registration(env.model)
    session = start(env)
    frame(env, session)
    frame(env, session)
    env.model.hook = lambda: env.clock.advance(2.1)
    result = frame(env, session)
    assert result.status_code == 409 and result.json()['reason'] == 'frame_expired'
    assert env.store.events(session['session_id']) == []


def test_gallery_change_during_final_inference_cannot_store_event(setup):
    env = setup
    carrier = registration(env.model)
    session = start(env)
    frame(env, session)
    frame(env, session)
    env.model.hook = lambda: db.delete_carrier(carrier['carrier_id'])
    result = frame(env, session)
    assert result.status_code == 409 and result.json()['reason'] == 'gallery_changed'
    assert env.store.events(session['session_id']) == []


def test_model_identity_change_during_inference_cannot_store_event(setup):
    env = setup
    registration(env.model)
    session = start(env)
    frame(env, session)
    frame(env, session)
    env.model.hook = lambda: env.model.metadata.update(model_state_sha256='4' * 64)
    result = frame(env, session)
    assert result.status_code == 409 and result.json()['reason'] == 'model_changed'
    assert env.store.events(session['session_id']) == []


def test_reconnect_resets_evidence_and_preserves_event_dedupe(setup):
    env = setup
    registration(env.model)
    session = start(env)
    confirm(env, session)
    resumed = env.client.post(f"/live/sessions/{session['session_id']}/resume").json()
    responses = confirm(env, resumed)
    assert responses[0].json()['detections'][0]['confirming_observations'] == 1
    assert all(response.json()['events'] == [] for response in responses)
    assert len(env.store.events(session['session_id'])) == 1


def test_process_restart_restores_events_but_invalidates_old_capture_ticket(setup):
    env = setup
    registration(env.model)
    session = start(env)
    confirm(env, session)
    replacement = LiveStore(env.store.path, clock=env.clock, wall_clock=env.clock)
    assert len(replacement.events(session['session_id'])) == 1
    with pytest.raises(LiveStateError, match='유효 시간'):
        replacement.begin_frame(session['session_id'], 'publisher', session['segment_id'],
                                3, session['ticket'])
    resumed = replacement.resume(session['session_id'], 'publisher')
    assert resumed['segment_id'] != session['segment_id'] and resumed['sequence'] == -1


def test_explicit_new_session_allows_a_new_monitoring_notification(setup):
    env = setup
    registration(env.model)
    session = start(env)
    confirm(env, session)
    assert env.client.delete(f"/live/sessions/{session['session_id']}").status_code == 200
    new = start(env)
    assert new['session_id'] != session['session_id']
    responses = confirm(env, new)
    assert len(responses[-1].json()['events']) == 1


@pytest.mark.parametrize('raw', [b'broken', image_bytes(fmt='PNG'), b'x' * (1024 * 1024 + 1)])
def test_invalid_nonjpeg_or_oversized_frames_are_not_inferred(setup, raw):
    env = setup
    session = start(env)
    response = frame(env, session, raw=raw)
    assert response.status_code in (413, 422)
    assert env.model.calls == 0


def test_protected_original_frame_rejected_before_crop_or_inference(setup):
    env = setup
    raw = image_bytes()
    env.app.state.protection = ProtectedImagePolicy([hashlib.sha256(raw).hexdigest()], [])
    session = start(env)
    result = frame(env, session, raw=raw)
    assert result.status_code == 422 and result.json()['reason'] == 'protected_image'
    assert env.model.calls == 0


def test_frame_resolution_change_resets_track_evidence(setup):
    env = setup
    registration(env.model)
    session = start(env)
    frame(env, session)
    frame(env, session)
    result = frame(env, session, raw=image_bytes(size=(256, 192))).json()
    assert result['events'] == [] and result['detections'][0]['confirming_observations'] == 1


def test_websocket_replays_saved_event_and_marks_deleted_gallery_stale(setup):
    env = setup
    carrier = registration(env.model)
    session = start(env)
    confirm(env, session)
    db.delete_carrier(carrier['carrier_id'])
    with env.client.websocket_connect(f"/live/sessions/{session['session_id']}/events?after_event_id=0") as ws:
        message = ws.receive_json()
        assert message['type'] == 'event'
        event = message['event']
        assert event['replayed'] is True and event['is_stale'] is True
        assert event['notification_recommended'] is False and event['push_sent'] is False


def test_websocket_target_filter_and_authentication(setup):
    env = setup
    registration(env.model)
    session = start(env)
    confirm(env, session)
    with env.client.websocket_connect(f"/live/sessions/{session['session_id']}/events?carrier_id=999") as ws:
        assert ws.receive_json()['type'] == 'heartbeat'
    env.auth.allowed = False
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with env.client.websocket_connect(f"/live/sessions/{session['session_id']}/events"):
            pytest.fail('Unauthorized websocket was accepted')


def test_store_one_inflight_claim_is_exclusive(setup):
    env = setup
    session = start(env)
    claim = env.store.begin_frame(session['session_id'], 'publisher', session['segment_id'], 0, session['ticket'])
    with pytest.raises(LiveStateError) as error:
        env.store.begin_frame(session['session_id'], 'publisher', session['segment_id'], 1, session['ticket'])
    assert error.value.reason == 'frame_in_flight'
    env.store.abort_frame(claim)


def test_event_identity_covers_more_than_version_name(setup):
    env = setup
    before = model_identity(env.model.metadata)
    env.model.metadata['preprocessing_sha256'] = '9' * 64
    assert model_identity(env.model.metadata) != before


def test_abandoned_publisher_lease_allows_only_explicit_new_camera(setup):
    env = setup
    registration(env.model)
    session = start(env)
    confirm(env, session)
    env.clock.advance(31.)
    # Merely observing status does not destroy session history or auto-capture.
    assert env.store.session(session['session_id'])['status'] == 'active'
    assert env.store.session(session['session_id'])['publisher_lease_expired'] is True
    response = env.client.post('/live/sessions', headers={'X-Demo-Client': 'another-publisher'})
    assert response.status_code == 200
    assert response.json()['session_id'] != session['session_id']
    assert env.store.session(session['session_id'])['status'] == 'ended'
    assert len(env.store.events(session['session_id'])) == 1


def test_explicit_resume_renews_the_publisher_lease(setup):
    env = setup
    session = start(env)
    env.clock.advance(20.)
    assert env.client.post(f"/live/sessions/{session['session_id']}/resume").status_code == 200
    env.clock.advance(20.)
    assert env.client.post('/live/sessions', headers={'X-Demo-Client': 'other'}).status_code == 409


def test_missing_observation_breaks_consecutive_votes_even_if_track_id_returns(setup):
    env = setup
    registration(env.model)
    session = start(env)
    frame(env, session)
    frame(env, session)
    boxes = env.detector.boxes
    env.detector.boxes = []
    assert frame(env, session).json()['detections'] == []
    env.detector.boxes = boxes
    result = frame(env, session).json()
    assert result['events'] == [] and result['detections'][0]['confirming_observations'] == 1


def test_two_previous_tracks_cannot_be_combined_by_one_new_detection(setup):
    env = setup
    registration(env.model)
    env.detector.boxes = [Detection((20., 30., 100., 170.), .9),
                          Detection((92., 30., 172., 170.), .9)]
    session = start(env)
    assert frame(env, session).json()['status'] == 'processed'
    env.detector.boxes = [Detection((40., 30., 152., 170.), .9)]
    result = frame(env, session).json()
    assert result['status'] == 'ambiguous_tracking' and result['events'] == []
    assert env.model.calls == 2  # Neither previous object authorizes the new box.


def test_gallery_revision_change_resets_accumulated_evidence(setup):
    env = setup
    registration(env.model)
    session = start(env)
    frame(env, session)
    frame(env, session)
    registration(env.model, index=1)
    result = frame(env, session).json()
    assert result['events'] == [] and result['detections'][0]['confirming_observations'] == 1


@pytest.mark.parametrize('disabled', ['flag', 'detector'])
def test_live_writes_fail_closed_when_disabled(setup, disabled):
    env = setup
    session = start(env)
    if disabled == 'flag':
        env.app.state.live_enabled = False
    else:
        env.app.state.detector = None
    assert env.client.post('/live/sessions').status_code == 503
    assert env.client.post(f"/live/sessions/{session['session_id']}/resume").status_code == 503
    assert env.client.delete(f"/live/sessions/{session['session_id']}").status_code == 503
    assert frame(env, session).status_code == 503


def test_open_websocket_closes_after_authentication_is_revoked(setup):
    env = setup
    session = start(env)
    from starlette.websockets import WebSocketDisconnect
    with env.client.websocket_connect(f"/live/sessions/{session['session_id']}/events") as ws:
        assert ws.receive_json()['type'] == 'heartbeat'
        env.auth.allowed = False
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
        assert closed.value.code == 4401


def test_failed_frame_cleanup_does_not_block_the_event_loop(setup, monkeypatch):
    env = setup
    session = start(env)
    cleanup_started = threading.Event()
    abort = env.store.abort_frame

    def slow_cleanup(claim):
        cleanup_started.set()
        time.sleep(.2)
        abort(claim)

    def fail_job(fn, live=False):
        raise LiveStateError('Synthetic scheduler failure')

    monkeypatch.setattr(env.store, 'abort_frame', slow_cleanup)
    monkeypatch.setattr(env.app.state.scheduler, 'run', fail_job)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=env.app),
                                     base_url='http://testserver') as client:
            task = asyncio.create_task(client.post(f"/live/sessions/{session['session_id']}/frames",
                data={'segment_id': session['segment_id'], 'sequence': 0, 'ticket': session['ticket']},
                files={'file': ('frame.jpg', image_bytes(), 'image/jpeg')}))
            while not cleanup_started.is_set():
                await asyncio.sleep(.001)
            assert not task.done(), 'Cleanup blocked the ASGI event loop'
            response = await asyncio.wait_for(client.get('/live/sessions'), timeout=.15)
            assert response.status_code == 200 and not task.done()
            assert (await task).status_code == 409

    asyncio.run(scenario())


def test_gallery_revision_change_never_realerts_same_carrier_in_session(setup):
    env = setup
    red = registration(env.model)
    session = start(env)
    assert len(confirm(env, session)[-1].json()['events']) == 1
    green = registration(env.model, index=1)
    responses = confirm(env, session)
    assert all(response.json()['events'] == [] for response in responses)
    for _ in range(2):
        assert frame(env, session, color=(10, 220, 20)).json()['events'] == []
    result = frame(env, session, color=(10, 220, 20)).json()
    assert [event['carrier_id'] for event in result['events']] == [green['carrier_id']]
    assert frame(env, session, color=(10, 220, 20)).json()['events'] == []
    assert [event['carrier_id'] for event in env.store.events(session['session_id'])] == [
        red['carrier_id'], green['carrier_id']]


def test_old_event_migrates_to_session_key_without_rewriting_event(setup):
    env = setup
    registration(env.model)
    session = start(env)
    confirm(env, session)
    before = env.store.events(session['session_id'])
    # Simulate the previous sidecar schema on this isolated synthetic fixture.
    with env.store._connection(write=True) as conn:
        conn.execute('DROP TABLE live_notification_keys')
    replacement = LiveStore(env.store.path, clock=env.clock, wall_clock=env.clock)
    assert replacement.events(session['session_id']) == before
    env.store = env.app.state.live_store = replacement
    registration(env.model, index=1)  # Gallery and model evidence may change.
    resumed = env.client.post(f"/live/sessions/{session['session_id']}/resume").json()
    assert all(response.json()['events'] == [] for response in confirm(env, resumed))
    assert replacement.events(session['session_id']) == before
    with replacement._connection() as conn:
        assert conn.execute('SELECT COUNT(*) FROM live_notification_keys').fetchone()[0] == 1


def test_notification_key_is_rolled_back_if_event_serialization_fails(setup):
    env = setup
    carrier = registration(env.model)
    session = start(env)
    candidate = {'carrier_id': carrier['carrier_id'], 'top1_id': carrier['carrier_id'],
        'model_version': env.model.metadata['model_version'],
        'model_identity_sha256': model_identity(env.model.metadata),
        'gallery_version': db.gallery_version(), 'roi_policy_sha256': ROI_POLICY_SHA256,
        'similarity': float('nan')}
    claim = env.store.begin_frame(session['session_id'], 'publisher', session['segment_id'],
                                  0, session['ticket'])
    with pytest.raises(ValueError):
        env.store.finish_frame(claim, [candidate], gallery_path=db.DB_PATH,
                                gallery_version=db.gallery_version())
    with env.store._connection() as conn:
        assert conn.execute('SELECT COUNT(*) FROM live_notification_keys').fetchone()[0] == 0
    assert env.store.events(session['session_id']) == []
    env.store.abort_frame(claim)
    resumed = env.store.resume(session['session_id'], 'publisher')
    claim = env.store.begin_frame(session['session_id'], 'publisher', resumed['segment_id'],
                                  0, resumed['ticket'])
    result = env.store.finish_frame(claim, [candidate | {'similarity': .9}],
        gallery_path=db.DB_PATH, gallery_version=db.gallery_version())
    assert len(result['events']) == 1
