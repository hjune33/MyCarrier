"""Timed loopback load check; repeated registration JPEG, never accuracy data."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import time

import httpx
import psutil
from PIL import Image
from verify_live_demo import ROOT, decode_image, stats, ProtectedImagePolicy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds',type=int,default=900)
    p.add_argument('--server-pid',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists() or not 1<=args.seconds<=3600:p.error('Use a new receipt and duration <=3600 seconds')
    private=ROOT/'service-data/live-demo-smoke-2026-11-23/verification-private.json'
    secret=json.loads(private.read_text())
    plan=json.loads((ROOT/'experiments/phase11-service-2026-11-18/service-smoke-plan-v2.json').read_text())
    row=plan['registered_carriers'][1]['registration'][1]
    assert row['partition']==row['role']=='train'
    raw=(ROOT/'datasets/phase7-v2-source'/row['relative_path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row['raw_sha256']
    protection=ProtectedImagePolicy.load(ROOT)
    with decode_image(raw,forbidden_raw_sha256=protection.forbidden_raw_sha256,
                      forbidden_pixel_sha256=protection.forbidden_pixel_sha256) as decoded:
        image=decoded.image.copy()
    with image:
        image.thumbnail((1280,1280),Image.Resampling.BICUBIC)
        out=io.BytesIO();image.save(out,format='JPEG',quality=80);jpeg=out.getvalue()
    process=psutil.Process(args.server_pid)
    with httpx.Client(base_url='http://127.0.0.1:8034',timeout=10,trust_env=False,
                      headers={'Cookie':secret['cookie'],'X-CSRF-Token':secret['csrf']}) as client:
        client.delete('/live/sessions/'+secret['session_id']).raise_for_status()
        state=client.post('/live/sessions').raise_for_status().json()
        sequence=0;timings=[];events=[];errors=[];memory=[];resumes=0
        started=time.monotonic();next_sample=started;next_frame=started
        partial=args.output.with_suffix('.progress.json')
        while time.monotonic()-started<args.seconds:
            now=time.monotonic()
            if now<next_frame:time.sleep(min(next_frame-now,.5));continue
            began=time.perf_counter()
            try:
                result=client.post('/live/sessions/'+state['session_id']+'/frames',
                    data={'segment_id':state['segment_id'],'sequence':sequence,'ticket':state['ticket']},
                    files={'file':('registration-repeat.jpg',jpeg,'image/jpeg')})
                if result.status_code==200:
                    data=result.json();state.update(data);sequence+=1
                    timings.append((time.perf_counter()-began)*1000);events.extend(data['events'])
                elif result.status_code==429 and result.json().get('reason')=='frame_rate_limit':
                    next_frame=time.monotonic()+.1;continue
                else:
                    errors.append({'elapsed_seconds':time.monotonic()-started,'status':result.status_code,
                                   'reason':result.json().get('reason')})
                    state=client.post('/live/sessions/'+state['session_id']+'/resume').raise_for_status().json()
                    sequence=0;resumes+=1
            except httpx.HTTPError as error:
                errors.append({'elapsed_seconds':time.monotonic()-started,'type':type(error).__name__})
                state=client.post('/live/sessions/'+state['session_id']+'/resume').raise_for_status().json()
                sequence=0;resumes+=1
            now=time.monotonic();next_frame=max(next_frame+.52,now)
            if now>=next_sample:
                memory.append({'elapsed_seconds':now-started,'rss_bytes':process.memory_info().rss,
                               'threads':process.num_threads()})
                partial.write_text(json.dumps({'elapsed_seconds':now-started,'frames':len(timings),
                    'events':len(events),'errors':len(errors),'rss_bytes':memory[-1]['rss_bytes']}))
                next_sample=now+15
        elapsed=time.monotonic()-started
        integrity=client.get('/health',params={'verify_model':'true'}).raise_for_status().json()['model_integrity']
    assert len(events)==1,'Continuous registered-photo smoke must produce exactly one event'
    report={'schema':'live-demo-15-minute-local-MPS-soak-v1','status':'passed' if not errors else 'completed_with_errors',
        'elapsed_seconds':elapsed,'requested_seconds':args.seconds,'successful_frames':len(timings),
        'actual_frame_rate':len(timings)/elapsed,'frame_http_latency':stats(timings),'events_created':len(events),
        'duplicate_events':len(events)-len({e['event_id'] for e in events}),'recoveries':resumes,'errors':errors,
        'memory_samples':memory,'rss_max_bytes':max(row['rss_bytes'] for row in memory),
        'rss_growth_first_to_last_bytes':memory[-1]['rss_bytes']-memory[0]['rss_bytes'],
        'scope':'Repeated Train registration JPEG, single camera loopback protocol/load check; no iPhone, external network or independent accuracy',
        'Test_inference':False,'new_training':False,'final_model_integrity':integrity}
    with args.output.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    secret.update(session_id=state['session_id'],event_ids=[event['event_id'] for event in events])
    private.write_text(json.dumps(secret));private.chmod(0o600)
    print(json.dumps({key:report[key] for key in ['status','elapsed_seconds','successful_frames','events_created','duplicate_events','rss_max_bytes']}))


if __name__=='__main__':main()
