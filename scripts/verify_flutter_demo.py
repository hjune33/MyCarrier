"""Read-only HTTPS, compiled Flutter, auth and WSS release verification.

Never uploads research/Test images, changes a Gallery or generates notifications.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from websockets.sync.client import connect

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--release-manifest',type=Path,default=ROOT/'experiments/flutter-live-2026-11-23/web-build-release.json')
    args=p.parse_args()
    parsed=urlsplit(args.url)
    if (parsed.scheme!='https' or not parsed.hostname or not parsed.hostname.endswith('.trycloudflare.com')
            or parsed.path not in ('','/') or parsed.query or parsed.fragment or parsed.username):
        p.error('Use the already approved temporary HTTPS demo origin')
    if args.output.exists():p.error('Use a new receipt path')
    origin=args.url.rstrip('/')
    release=json.loads(args.release_manifest.read_text())
    report={'schema':'flutter-live-HTTPS-release-verification-v1','url':origin,
            'research_Test_images_uploaded':False,'frames_uploaded':0,
            'model_Gallery_threshold_changes':False,'actual_iPhone_camera_test':False}
    with httpx.Client(base_url=origin,timeout=30) as client:
        home=client.get('/');home.raise_for_status()
        assert 'flutter_bootstrap.js' in home.text and '<base href="/static/app/">' in home.text
        protected={path:client.get(path).status_code for path in
                   ['/health','/carriers','/notifications','/docs','/openapi.json']}
        assert set(protected.values())=={401}
        code=client.get('/static/app/main.dart.js');code.raise_for_status()
        assert hashlib.sha256(code.content).hexdigest()==release['files']['main.dart.js']['sha256']
        assert client.get('/static/app/flutter.js.map').status_code==404
        login=client.post('/demo/login',json={'password':(ROOT/'service-data/live-demo-2026-11-23/demo-password.txt').read_text().strip()},headers={'Origin':origin})
        login.raise_for_status()
        cookie=login.headers['set-cookie']
        assert all(flag in cookie for flag in ['Secure','HttpOnly','SameSite=strict'])
        client.headers.update({'X-CSRF-Token':login.json()['csrf_token'],'Origin':origin})
        health=client.get('/health',params={'verify_model':'true'}).raise_for_status().json()
        assert health['model']['device']=='mps' and health['detector']['device']=='mps'
        assert health['model']['checkpoint_sha256']=='97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973'
        assert health['model_integrity']['model_state_unchanged']
        assert health['threshold_policy']['threshold']==.7254211227258719
        gallery=client.get('/carriers').raise_for_status().json()
        assert all('embedding' not in row for row in gallery)
        history=client.get('/notifications').raise_for_status().json()
        assert all(not {'embedding','prototype','vector','publisher','ticket'}&set(row) for row in history)
        assert client.post('/live/sessions',headers={'Origin':'https://evil.invalid'}).status_code==403
        assert client.get('/carriers.db').status_code==404
        active=[s for s in client.get('/live/sessions').raise_for_status().json()['sessions'] if s['status']=='active']
        created=False
        if active:session=active[0]
        else:
            session=client.post('/live/sessions').raise_for_status().json();created=True
        try:
            cookies='; '.join(name+'='+value for name,value in client.cookies.items())
            with connect(origin.replace('https:','wss:')+'/live/sessions/'+session['session_id']+'/events',origin=origin,
                         additional_headers={'Cookie':cookies},open_timeout=30) as websocket:
                for _ in range(101):
                    message=json.loads(websocket.recv(timeout=10))
                    if message['type']=='heartbeat':break
                assert message['type']=='heartbeat' and message['status']=='active'
                report['WSS_authenticated_heartbeat']=True
        finally:
            if created:client.delete('/live/sessions/'+session['session_id']).raise_for_status()
        client.post('/demo/logout').raise_for_status()
        assert client.get('/health').status_code==401
        report.update(status='passed',compiled_Flutter_SHA_verified=True,public_source_maps_absent=True,
            protected_routes=protected,secure_cookie_and_CSRF=True,wrong_origin_rejected=True,
            logout_revoked=True,model_state_unchanged=True,model_sha256=health['model']['checkpoint_sha256'],
            fixed_threshold=health['threshold_policy']['threshold'],gallery_count=len(gallery),
            saved_history_count=len(history),existing_camera_session_untouched=not created,
            no_raw_embeddings_in_web_API=True)
    with args.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps({'url':origin,'status':'passed','Flutter_SHA':'matched','HTTPS_login':'passed','WSS':'passed'}))


if __name__=='__main__':main()
