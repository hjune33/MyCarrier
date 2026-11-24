"""Verify the explicitly approved HTTPS/WSS demo with a generated blank JPEG.

No research/Test photograph or vector is sent to the public address. Demo login
credentials are read locally and are never printed or written to the receipt.
"""
from __future__ import annotations
import argparse
import io
import json
from pathlib import Path
import time
from urllib.parse import urlsplit

import httpx
from PIL import Image
from websockets.sync.client import connect

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();url=args.url.rstrip('/')
    parsed=urlsplit(url)
    if (parsed.scheme!='https' or not parsed.hostname or not parsed.hostname.endswith('.trycloudflare.com')
            or parsed.username or parsed.password or parsed.port not in (None,443)
            or parsed.path or parsed.query or parsed.fragment):
        parser.error('Only the approved temporary Cloudflare HTTPS origin is supported')
    if args.output.exists():parser.error('Use a new receipt')
    approval=json.loads((ROOT/'experiments/live-demo-2026-11-23/external-approval.json').read_text())
    assert approval['user_answer']=='Cloudflare 임시 HTTPS 공개 허용'
    report={'schema':'live-demo-approved-external-HTTPS-WSS-v1','url':url,
        'provider':'Cloudflare Quick Tunnel','explicit_approval':'external-approval.json',
        'TLS_certificate_validation_enabled':True,'research_or_Test_media_uploaded':False,
        'raw_embedding_vectors_uploaded':False,'actual_iPhone_test':False}
    # Preserve inherited proxy/CA settings and ordinary TLS verification.
    with httpx.Client(base_url=url,timeout=30) as client:
        home=client.get('/');home.raise_for_status();assert '내캐리어' in home.text
        denied={path:client.get(path).status_code for path in ['/health','/carriers','/docs','/openapi.json']}
        assert all(status==401 for status in denied.values()),denied
        password=(ROOT/'service-data/live-demo-2026-11-23/demo-password.txt').read_text().strip()
        wrong=client.post('/demo/login',json={'password':'synthetic-invalid-password'},headers={'Origin':url})
        assert wrong.status_code==401
        login=client.post('/demo/login',json={'password':password},headers={'Origin':url});login.raise_for_status()
        cookie=login.headers.get('set-cookie','')
        assert 'Secure' in cookie and 'HttpOnly' in cookie and 'SameSite=strict' in cookie
        client.headers.update({'X-CSRF-Token':login.json()['csrf_token'],'Origin':url})
        health=client.get('/health',params={'verify_model':'true'}).raise_for_status().json()
        assert health['model']['device']=='mps' and health['model_integrity']['model_state_unchanged']
        gallery=client.get('/carriers').raise_for_status().json()
        assert all('embedding' not in row for row in gallery)
        assert client.get('/carriers.db').status_code==404
        assert client.post('/live/sessions',headers={'Origin':'https://evil.invalid'}).status_code==403
        report.update(home_status=200,unauthenticated_private_routes=denied,
            secure_login_verified=True,origin_rejection_verified=True,
            gallery_count=len(gallery),raw_vectors_absent=True,model=health['model'],
            model_integrity=health['model_integrity'])
        active=client.get('/live/sessions').raise_for_status().json()['sessions']
        if any(s['status']=='active' for s in active):
            report['frame_and_WS_probe']={'status':'skipped_existing_camera_preserved'}
        else:
            session=client.post('/live/sessions').raise_for_status().json()
            try:
                cookies='; '.join(name+'='+value for name,value in client.cookies.items())
                with connect(url.replace('https:','wss:')+'/live/sessions/'+session['session_id']+'/events',
                        origin=url,additional_headers={'Cookie':cookies},open_timeout=30) as websocket:
                    heartbeat=json.loads(websocket.recv(timeout=10))
                    assert heartbeat['type']=='heartbeat' and heartbeat['status']=='active'
                    session=client.post('/live/sessions/'+session['session_id']+'/resume').raise_for_status().json()
                    with Image.new('RGB',(192,192),(255,255,255)) as image:
                        stream=io.BytesIO();image.save(stream,format='JPEG',quality=80)
                    started=time.perf_counter()
                    response=client.post('/live/sessions/'+session['session_id']+'/frames',
                        data={'segment_id':session['segment_id'],'sequence':0,'ticket':session['ticket']},
                        files={'file':('generated-blank.jpg',stream.getvalue(),'image/jpeg')})
                    response.raise_for_status();frame=response.json()
                    assert frame['events']==[]
                    report['frame_and_WS_probe']={'status':'passed','wss_authenticated_heartbeat':True,
                        'generated_blank_JPEG_only':True,'frame_status':frame['status'],
                        'detections':len(frame['detections']),'new_notifications':0,
                        'external_frame_HTTP_ms':(time.perf_counter()-started)*1000}
            finally:
                client.delete('/live/sessions/'+session['session_id']).raise_for_status()
        client.post('/demo/logout').raise_for_status()
        assert client.get('/health').status_code==401
        report.update(logout_revoked=True,status='passed')
    with args.output.open('x') as stream:json.dump(report,stream,indent=2,ensure_ascii=False);stream.write('\n')
    print(json.dumps({'status':report['status'],'url':url,'unauthenticated_apis_blocked':True,
        'HTTPS_login_verified':True,'WSS':report.get('frame_and_WS_probe')}))


if __name__=='__main__':main()
