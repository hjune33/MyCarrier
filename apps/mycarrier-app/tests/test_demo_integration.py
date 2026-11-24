"""Synthetic HTTP/auth/ROI regression; no model, camera, or evaluation media."""
import hashlib
import json
from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_api import api, FakeEmbedder, png, application, register, search


PASSWORD = 'synthetic-demo-password-only'


def spec(raw):
    return {'source_sha256': hashlib.sha256(raw).hexdigest(), 'box': [2, 2, 62, 62]}


def roi_register(http, *, rois=None):
    a, b = png((210, 20, 10)), png((230, 25, 15))
    return http.post('/register', data={'different_angles_confirmed': 'true',
        'rois': json.dumps(rois if rois is not None else [spec(a), spec(b)])}, files=[
            ('files', ('first.png', a, 'image/png')),
            ('files', ('second.png', b, 'image/png'))])


def test_auth_protects_existing_api_docs_and_websocket(tmp_path):
    fake = FakeEmbedder()
    app = api.create_app(embedder_factory=lambda: fake,
        protection_policy=api.ProtectedImagePolicy([], []), database_path=tmp_path/'auth.db',
        demo_password=PASSWORD)
    with TestClient(app, base_url='https://testserver') as http:
        for path in ['/carriers', '/health', '/docs', '/openapi.json', '/flight?flight_no=KE1']:
            assert http.get(path).status_code == 401
        assert http.get('/').status_code == 200
        with pytest.raises(WebSocketDisconnect) as exc:
            with http.websocket_connect('/live/sessions/nonexistent/events'):
                pass
        assert exc.value.code == 4401
        assert http.post('/demo/login', json={'password': 'bad'}).status_code == 401
        response = http.post('/demo/login', json={'password': PASSWORD})
        assert response.status_code == 200
        assert 'Secure' in response.headers['set-cookie'] and 'HttpOnly' in response.headers['set-cookie']
        csrf = response.json()['csrf_token']
        assert http.get('/health').status_code == 200
        http.headers['x-csrf-token']=csrf
        enrolled=roi_register(http)
        assert enrolled.status_code==200
        assert 'embedding' not in enrolled.json()
        assert all('embedding' not in r for r in http.get('/carriers').json())
        http.headers.pop('x-csrf-token')
        assert http.delete('/carriers/9').status_code == 403
        assert http.delete('/carriers/9', headers={'x-csrf-token': csrf, 'origin': 'https://evil.invalid'}).status_code == 403
        assert http.delete('/carriers/9', headers={'x-csrf-token': csrf, 'origin': 'https://testserver'}).status_code == 404
        token = http.cookies.get('mycarrier_demo')
        assert http.post('/demo/logout', headers={'x-csrf-token': csrf}).status_code == 200
        assert http.get('/health', headers={'cookie': 'mycarrier_demo='+token}).status_code == 401
        assert fake.calls == 2


def test_auth_sessions_survive_process_recreation_and_expire(tmp_path):
    from demo_auth import DemoAuth
    from starlette.requests import Request
    path = tmp_path/'secret'
    now = [1000.]
    first = DemoAuth(PASSWORD, secret_path=path, clock=lambda: now[0])
    client, expires = 'a'*48, '1100'
    import sqlite3
    with sqlite3.connect(first.session_path) as conn:
        conn.execute('INSERT INTO demo_logins VALUES(?,?)', (client, int(expires)))
    cookie = client+'.'+expires+'.'+first._sign(client+'.'+expires)
    second = DemoAuth(PASSWORD, secret_path=path, clock=lambda: now[0])
    assert second._identity({'mycarrier_demo': cookie}) == client
    rotated = DemoAuth(PASSWORD+'-rotated',secret_path=path,clock=lambda:now[0])
    assert rotated._identity({'mycarrier_demo':cookie}) is None
    now[0] = 1100
    assert second._identity({'mycarrier_demo': cookie}) is None
    assert second._identity({'mycarrier_demo': cookie+'tamper'}) is None
    assert path.stat().st_mode & 0o777 == 0o600


def test_authenticated_websocket_rejects_foreign_origin(tmp_path):
    fake=FakeEmbedder()
    app=api.create_app(embedder_factory=lambda:fake,protection_policy=api.ProtectedImagePolicy([],[]),
                       database_path=tmp_path/'origin.db',demo_password=PASSWORD)
    with TestClient(app,base_url='https://testserver') as http:
        assert http.post('/demo/login',json={'password':PASSWORD},headers={'origin':'https://evil.invalid'}).status_code==403
        login=http.post('/demo/login',json={'password':PASSWORD});assert login.status_code==200
        with pytest.raises(WebSocketDisconnect) as caught:
            with http.websocket_connect('wss://testserver/live/sessions/missing/events',headers={'origin':'https://evil.invalid'}):
                pass
        assert caught.value.code==4403


def test_login_rate_and_size_are_bounded(tmp_path):
    fake = FakeEmbedder()
    app = api.create_app(embedder_factory=lambda: fake,
        protection_policy=api.ProtectedImagePolicy([], []), database_path=tmp_path/'auth.db', demo_password=PASSWORD)
    with TestClient(app, base_url='https://testserver') as http:
        assert http.post('/demo/login', content=b'x'*4097).status_code == 413
        for _ in range(10):
            assert http.post('/demo/login', json={'password': 'bad'}).status_code == 401
        assert http.post('/demo/login', json={'password': PASSWORD}).status_code == 429


def test_roi_registration_and_search_do_not_mix_full_frame_gallery(tmp_path):
    app, fake = application(tmp_path/'roi.db')
    with TestClient(app) as http:
        legacy = register(http).json()
        assert legacy['live_compatible'] is False
        response = roi_register(http)
        assert response.status_code == 200, response.text
        roi = response.json()
        assert roi['live_compatible'] is True
        assert all('roi' in meta for meta in roi['image_metadata'])
        # Legacy request still searches only the preserved full-frame record.
        old = search(http).json()
        assert old['gallery_size'] == 1 and old['top1_id'] == legacy['carrier_id']
        raw = png((240, 10, 5))
        result = http.post('/search', data={'roi': json.dumps(spec(raw))},
                           files={'file': ('query.png', raw, 'image/png')})
        assert result.status_code == 200, result.text
        assert result.json()['gallery_size'] == 1 and result.json()['top1_id'] == roi['carrier_id']
        wrong = http.post('/search', data={'roi': json.dumps(spec(raw)), 'target_carrier_id': legacy['carrier_id']},
                          files={'file': ('query.png', raw, 'image/png')})
        assert wrong.status_code == 422


def test_roi_source_binding_and_original_protection_before_inference(tmp_path):
    app, fake = application(tmp_path/'roi.db')
    with TestClient(app) as http:
        response = roi_register(http, rois=[{'source_sha256': '0'*64, 'box': [2,2,62,62]}]*2)
        assert response.status_code == 422 and fake.calls == 0
        assert http.post('/register', data={'rois': '{bad'}, files=[
            ('files', ('a.png', png((210,20,10)), 'image/png')),
            ('files', ('b.png', png((230,25,15)), 'image/png'))]).status_code == 422
        assert http.get('/carriers').json() == []
    raw = png()
    app, fake = application(tmp_path/'protected.db', protection=api.ProtectedImagePolicy([hashlib.sha256(raw).hexdigest()], []))
    with TestClient(app) as http:
        assert http.post('/roi/proposals', files={'file': ('photo.png', raw, 'image/png')}).status_code == 422
        assert fake.calls == 0


def test_manual_roi_proposals_work_without_detector_and_do_not_embed(tmp_path):
    app, fake = application(tmp_path/'manual.db')
    with TestClient(app) as http:
        response = http.post('/roi/proposals', files={'file': ('photo.png', png(), 'image/png')})
        assert response.status_code == 200, response.text
        data = response.json()
        assert data['preview'].startswith('data:image/jpeg;base64,')
        assert data['width'] == data['height'] == 64 and data['candidates'] == []
        assert fake.calls == 0


def test_internet_live_mode_requires_login_configuration(tmp_path):
    with pytest.raises(RuntimeError, match='password'):
        api.create_app(live_enabled=True, demo_password='', database_path=tmp_path/'must-not-start.db')


def test_live_upload_rejected_before_multipart_parser_and_detector(tmp_path):
    app, fake = application(tmp_path/'body.db')
    with TestClient(app) as http:
        result = http.post('/live/sessions/fake/frames', content=b'x'*(1024*1024+64*1024+1))
        assert result.status_code == 413 and fake.calls == 0


def test_old_roi_policy_does_not_enter_legacy_full_frame_gallery(tmp_path):
    from carrier_ops import roi_gallery
    from carrier_service.roi import ROI_POLICY_SHA256, ROI_POLICY_VERSION
    images=[{'raw_sha256': c*64, 'roi': {'source_sha256':c*64,
        'policy_version':'old-roi-v0','policy_sha256':'0'*64,
        'crop_pixel_sha256':'1'*64,'input_pixel_sha256':'2'*64}} for c in ('a','b')]
    old={'carrier_id':1,'compatible_model':True,'image_metadata':images}
    legacy={'carrier_id':2,'compatible_model':True,'image_metadata':[{'raw_sha256':'c'*64},{'raw_sha256':'d'*64}]}
    snapshot={'carriers':[old,legacy],'excluded_carriers':[]}
    assert [r['carrier_id'] for r in roi_gallery(snapshot,False)['carriers']]==[2]
    assert roi_gallery(snapshot,True)['carriers']==[]
