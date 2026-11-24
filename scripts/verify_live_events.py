"""Verify actual YOLO/Last2 HTTP-to-WebSocket delivery with a repeated Train photo.

The JPEG intentionally reuses a registration photo. This is an event-protocol
smoke only and must never be reported as independent Re-ID/video accuracy.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import time

import httpx
from PIL import Image
from websockets.sync.client import connect

from verify_live_demo import ROOT, stats, decode_image, ProtectedImagePolicy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--expected-new-events',type=int,choices=[0,1],default=1)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new output receipt')
    folder=ROOT/'service-data/live-demo-smoke-2026-11-23'
    private=folder/'verification-private.json'
    secret=json.loads(private.read_text())
    plan=json.loads((ROOT/'experiments/phase11-service-2026-11-18/service-smoke-plan-v2.json').read_text())
    row=plan['registered_carriers'][1]['registration'][1]
    assert row['partition']==row['role']=='train'
    raw=(ROOT/'datasets/phase7-v2-source'/row['relative_path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row['raw_sha256']
    protection=ProtectedImagePolicy.load(ROOT)
    with decode_image(raw,forbidden_raw_sha256=protection.forbidden_raw_sha256,
                      forbidden_pixel_sha256=protection.forbidden_pixel_sha256) as decoded:
        assert decoded.pixel_sha256==row['pixel_sha256']
        with decoded.image.copy() as image:
            image.thumbnail((1280,1280),Image.Resampling.BICUBIC)
            buffer=io.BytesIO();image.save(buffer,format='JPEG',quality=80);jpeg=buffer.getvalue()
    base='http://127.0.0.1:8034'
    with httpx.Client(base_url=base,headers={'Cookie':secret['cookie'],'X-CSRF-Token':secret['csrf']},
                      timeout=30,trust_env=False) as client:
        state=client.post('/live/sessions/'+secret['session_id']+'/resume').raise_for_status().json()
        frames=[];emitted=[];received=[];started=time.perf_counter()
        with connect(base.replace('http:','ws:')+'/live/sessions/'+state['session_id']+'/events?after_event_id='+str(max(secret['event_ids'],default=0)),
                     origin=base,additional_headers={'Cookie':secret['cookie']},proxy=None) as ws:
            # Read the initial heartbeat so the live subscriber is attached first.
            first=json.loads(ws.recv(timeout=3))
            if first['type']=='event':received.append(first['event'])
            for sequence in range(6):
                began=time.perf_counter()
                response=client.post('/live/sessions/'+state['session_id']+'/frames',
                    data={'sequence':sequence,'segment_id':state['segment_id'],'ticket':state['ticket']},
                    files={'file':('registration-reused.jpg',jpeg,'image/jpeg')})
                response.raise_for_status();value=response.json();state.update(value)
                frames.append({'sequence':sequence,'http_ms':(time.perf_counter()-began)*1000,
                    'elapsed_ms':(time.perf_counter()-started)*1000,'status':value['status'],'detections':value['detections']})
                emitted.extend(value['events']);time.sleep(.51)
            until=time.monotonic()+3
            while time.monotonic()<until and len(received)<len(emitted):
                try:message=json.loads(ws.recv(timeout=.5))
                except TimeoutError:continue
                if message['type']=='event':received.append(message['event'])
        assert len(emitted)==args.expected_new_events and len(received)==args.expected_new_events,'Unexpected deduplicated web event count'
        for sent,delivered in zip(emitted,received):
            assert sent['event_id']==delivered['event_id']
            assert not delivered['is_stale'] and not delivered['replayed']
            assert delivered['push_sent'] is False
        confirmed=[f for f in frames if any(d.get('confirmed') for d in f['detections'])]
        assert confirmed,'Actual detector/re-ID did not confirm: preserve result and inspect, do not change threshold'
        event_delay=confirmed[0]['elapsed_ms']
        report={'schema':'live-demo-real-YOLO-Last2-web-event-smoke-v1','status':'passed',
            'input_source_sha256':row['raw_sha256'],'input_partition':'train',
            'registration_photo_reused_for_repeated_frames':True,'independent_accuracy_claim':False,
            'actual_iPhone_or_live_camera_test':False,'model_or_threshold_tuning':False,
            'expected_new_events':args.expected_new_events,
            'scope':'Exact registration-photo reuse checks actual detector, embedding, voting, event persistence and live WebSocket transport only',
            'frames':frames,'frame_http_latency':stats([f['http_ms'] for f in frames]),
            'first_confirmation_elapsed_ms':event_delay,'events_created':emitted,'websocket_events_received':received,
            'duplicate_events':0,'final_model_integrity':client.get('/health',params={'verify_model':'true'}).raise_for_status().json()['model_integrity']}
    if emitted:secret['event_ids']=[event['event_id'] for event in emitted]
    private.write_text(json.dumps(secret));private.chmod(0o600)
    with args.output.open('x') as f:json.dump(report,f,indent=2,ensure_ascii=False);f.write('\n')
    print(json.dumps({'status':'passed','events':len(emitted),'duplicate_events':0,
        'frame_http_latency':report['frame_http_latency'],'confirmation_ms':event_delay}))


if __name__=='__main__':main()
