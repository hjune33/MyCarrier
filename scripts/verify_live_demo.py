"""Real MPS/HTTP smoke using the already approved Phase 11 Train photographs.

Repeated JPEGs test the frame/event protocol, not live-video accuracy, view
independence, Unknown generalization or airport performance. No Test is read.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import httpx
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'services'))
from carrier_service.images import decode_image
from carrier_service.protection import ProtectedImagePolicy
from websockets.sync.client import connect


def stats(values):
    return {'samples':len(values),'p50_ms':float(np.quantile(values,.5)),
            'p95_ms':float(np.quantile(values,.95)),'maximum_ms':float(max(values))}


def snapshot(client):
    rows=client.get('/carriers').raise_for_status().json()
    return [{'carrier_id':r['carrier_id'],'prototype_sha256':r['prototype_sha256'],
             'live_compatible':r['live_compatible'],'gallery_version':r['gallery_version']} for r in rows]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['initial','restart'])
    p.add_argument('--base',default='http://127.0.0.1:8034')
    p.add_argument('--data-dir',type=Path,default=ROOT/'service-data/live-demo-smoke-2026-11-23')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--roi-plan',type=Path,default=ROOT/'experiments/live-demo-2026-11-23/manual-smoke-roi-plan.json')
    args=p.parse_args()
    if not args.base.startswith('http://127.0.0.1:'):
        p.error('Functional fixtures are restricted to loopback; never send research photos to the tunnel')
    if args.output.exists():p.error('Use a new output receipt')
    private=args.data_dir/'verification-private.json'
    protection=ProtectedImagePolicy.load(ROOT)
    def raw(row):
        assert row['partition']=='train' and row['role']=='train'
        data=(ROOT/'datasets/phase7-v2-source'/row['relative_path']).read_bytes()
        assert hashlib.sha256(data).hexdigest()==row['raw_sha256']
        with decode_image(data,forbidden_raw_sha256=protection.forbidden_raw_sha256,
                          forbidden_pixel_sha256=protection.forbidden_pixel_sha256) as decoded:
            assert decoded.pixel_sha256==row['pixel_sha256']
        return data
    with httpx.Client(base_url=args.base,timeout=30,trust_env=False) as client:
        assert client.get('/health').status_code==401
        if args.phase=='initial':
            login=client.post('/demo/login',json={'password':(args.data_dir/'demo-password.txt').read_text().strip()})
            login.raise_for_status()
            secret={'cookie':'mycarrier_demo='+login.cookies.get('mycarrier_demo'),
                    'csrf':login.json()['csrf_token']}
        else:
            secret=json.loads(private.read_text())
        client.headers.update({'Cookie':secret['cookie'],'X-CSRF-Token':secret['csrf']})
        health=client.get('/health',params={'verify_model':'true'}).raise_for_status().json()
        assert health['model']['device']=='mps' and health['detector']['device']=='mps'
        assert health['model_integrity']['model_state_unchanged'] is True
        assert health['threshold_policy']['threshold']==.7254211227258719
        report={'schema':'live-demo-real-local-functional-v1','phase':args.phase,
            'fixed_model':health['model'],'detector':health['detector'],
            'additional_training':False,'Test_inference':False,
            'independent_or_iPhone_video_accuracy_evaluation':False,
            'original_research_photographs_sent_only_to_loopback':True,
            'scope':'Train still-photo ROI and repeated-JPEG frame/event protocol smoke'}
        if args.phase=='initial':
            assert health['carriers']==0,'Use a fresh isolated DB, never clear an existing one'
            plan=json.loads((ROOT/'experiments/phase11-service-2026-11-18/service-smoke-plan-v2.json').read_text())
            reviewed=json.loads(args.roi_plan.read_text())
            assert reviewed['fixed_before_new_Last2_matching_scores'] is True
            reviewed={r['source_sha256']:r for r in reviewed['rows']}
            prepared=[]
            for case in plan['registered_carriers']:
                specs=[];proposal_rows=[]
                for row in case['registration']+[case['query']]:
                    data=raw(row);start=time.perf_counter()
                    response=client.post('/roi/proposals',files={'file':('fixture.jpg',data,'image/jpeg')})
                    response.raise_for_status();proposal=response.json()
                    chosen=reviewed[row['raw_sha256']]
                    assert (chosen['width'],chosen['height'])==(proposal['width'],proposal['height'])
                    specs.append({'source_sha256':proposal['source_sha256'],'box':chosen['box']})
                    proposal_rows.append({'source_sha256':row['raw_sha256'],'candidates':proposal['candidates'],
                        'chosen_rule':'preselected assistant-visual manual fixture ROI, independent of model score',
                        'human_roi_acceptance':False,'http_ms':(time.perf_counter()-start)*1000})
                prepared.append((case,specs,proposal_rows))
            # Seal all fixture ROIs before the first new Last2 matching score.
            selection=args.output.with_name('real-smoke-input-selection.json')
            with selection.open('x') as f:json.dump({'selection_before_matching':True,
                'cases':[{'source_label':c['source_label'],'roi_specs':s,'proposals':r}
                         for c,s,r in prepared]},f,ensure_ascii=False,indent=2)
            registered=[];queries=[]
            for case,specs,proposals in prepared:
                response=client.post('/register',data={'different_angles_confirmed':'true',
                    'display_name':'점검 '+case['source_label'],'rois':json.dumps(specs[:2])},files=[
                        ('files',('fixture.jpg',raw(row),'image/jpeg')) for row in case['registration']])
                response.raise_for_status();record=response.json()
                assert record['live_compatible'] is True
                registered.append({'carrier_id':record['carrier_id'],'prototype_sha256':record['prototype_sha256']})
                start=time.perf_counter()
                query=client.post('/search',data={'roi':json.dumps(specs[2]),'target_carrier_id':record['carrier_id']},
                    files={'file':('query.jpg',raw(case['query']),'image/jpeg')}).raise_for_status().json()
                queries.append({k:v for k,v in query.items() if k not in ('embedding','thumbnail')})
                queries[-1]['http_ms']=(time.perf_counter()-start)*1000
            case=prepared[0][0];data=raw(case['query']);roi=prepared[0][1][2]
            timings=[]
            for _ in range(10):
                start=time.perf_counter()
                client.post('/search',data={'roi':json.dumps(roi)},files={'file':('query.jpg',data,'image/jpeg')}).raise_for_status()
                timings.append((time.perf_counter()-start)*1000)
            def concurrent_search(_):
                started=time.perf_counter()
                result=client.post('/search',data={'roi':json.dumps(roi)},files={'file':('query.jpg',data,'image/jpeg')})
                result.raise_for_status();return (time.perf_counter()-started)*1000
            with ThreadPoolExecutor(max_workers=4) as pool:
                concurrent=list(pool.map(concurrent_search,range(4)))
            with decode_image(data) as decoded:
                with decoded.image.copy() as image:
                    image.thumbnail((1280,1280),Image.Resampling.BICUBIC)
                    buffer=io.BytesIO();image.save(buffer,format='JPEG',quality=80);jpeg=buffer.getvalue()
            state=client.post('/live/sessions').raise_for_status().json()
            frame_rows=[];events=[]
            for i in range(6):
                start=time.perf_counter()
                response=client.post('/live/sessions/'+state['session_id']+'/frames',
                    data={'segment_id':state['segment_id'],'sequence':i,'ticket':state['ticket']},
                    files={'file':('frame.jpg',jpeg,'image/jpeg')})
                response.raise_for_status();value=response.json();state.update(value)
                frame_rows.append({'sequence':i,'http_ms':(time.perf_counter()-start)*1000,
                                   'detections':value['detections'],'status':value['status']})
                events.extend(value['events'])
                time.sleep(.51)
            assert len({e['event_id'] for e in events})==len(events)
            assert len(events)<=len(registered),'Repeated JPEG must not duplicate events'
            websocket_events=[]
            with connect(args.base.replace('http:','ws:')+'/live/sessions/'+state['session_id']+'/events',
                    origin=args.base,additional_headers={'Cookie':secret['cookie']},proxy=None) as websocket:
                until=time.monotonic()+2
                while time.monotonic()<until:
                    try:value=json.loads(websocket.recv(timeout=.5))
                    except TimeoutError:continue
                    if value['type']=='event':websocket_events.append(value['event'])
                    if len(websocket_events)==len(events):break
            assert {e['event_id'] for e in websocket_events}=={e['event_id'] for e in events}
            time.sleep(2.05)
            expired=client.post('/live/sessions/'+state['session_id']+'/frames',
                data={'segment_id':state['segment_id'],'sequence':6,'ticket':state['ticket']},
                files={'file':('frame.jpg',jpeg,'image/jpeg')})
            assert expired.status_code==409 and expired.json()['reason']=='frame_expired'
            report.update(registrations=registered,queries=queries,photo_http_latency=stats(timings),
                concurrent_4_http_latency=stats(concurrent),frame_http_latency=stats([r['http_ms'] for r in frame_rows]),
                repeated_still_frame_results=frame_rows,events=events,websocket_replay=websocket_events,
                expired_frame_rejected=True,gallery_snapshot=snapshot(client))
            secret.update(session_id=state['session_id'],gallery_snapshot=report['gallery_snapshot'],
                          event_ids=[event['event_id'] for event in events])
            with private.open('x') as f:json.dump(secret,f)
            private.chmod(0o600)
        else:
            restored=snapshot(client)
            assert restored==secret['gallery_snapshot']
            state=client.post('/live/sessions/'+secret['session_id']+'/resume').raise_for_status().json()
            rows=[]
            if secret['event_ids']:
                with connect(args.base.replace('http:','ws:')+'/live/sessions/'+state['session_id']+'/events',
                        origin=args.base,additional_headers={'Cookie':secret['cookie']},proxy=None) as websocket:
                    until=time.monotonic()+3
                    while time.monotonic()<until and len(rows)<len(secret['event_ids']):
                        value=json.loads(websocket.recv(timeout=2))
                        if value['type']=='event':rows.append(value['event'])
                assert [event['event_id'] for event in rows]==secret['event_ids']
                assert all(event['replayed'] and not event['is_stale'] for event in rows)
            report.update(gallery_snapshot_restored=True,prototype_hashes_identical=True,
                browser_login_restored=True,session_resumed=True,persisted_events_replayed=rows)
        report['final_model_integrity']=client.get('/health',params={'verify_model':'true'}).raise_for_status().json()['model_integrity']
    with args.output.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({'phase':args.phase,'output':str(args.output),'status':'passed',
        'event_count':len(report.get('events',report.get('persisted_events_replayed',[]))),
        'photo_http_latency':report.get('photo_http_latency'),'frame_http_latency':report.get('frame_http_latency')}))


if __name__=='__main__':main()
