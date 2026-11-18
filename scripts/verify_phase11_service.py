"""Real loopback HTTP smoke/latency/restart checks using preselected Train media.

This checks service behavior, not independent recognition accuracy. It never
reads Phase5/v2 Test images/features/results and never changes thresholds.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import httpx
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments/phase11-service-2026-11-18'
BASE='http://127.0.0.1:8011'
PLAN=EXP/'service-smoke-plan-v2.json'
sys.path.insert(0,str(ROOT/'services'))
from carrier_service.protection import ProtectedImagePolicy


def safe(value):
    if isinstance(value,dict):return {k:safe(v) for k,v in value.items() if k not in {'embedding','thumbnail'}}
    if isinstance(value,list):return [safe(v) for v in value]
    return value


def image(row,policy):
    if row['partition']!='train':raise ValueError('Functional smoke accepts Train only')
    raw=(ROOT/'datasets/phase7-v2-source'/row['relative_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row['raw_sha256'] or row['raw_sha256'] in policy.forbidden_raw_sha256 or row['pixel_sha256'] in policy.forbidden_pixel_sha256:
        raise ValueError('Unexpected/protected smoke photo')
    return (Path(row['relative_path']).name,raw,'application/octet-stream')


def health(client):
    result=client.get(BASE+'/health',params={'verify_model':'true'});result.raise_for_status();value=result.json()
    assert value['status']=='ready' and value['model']['device']=='mps'
    assert value['model']['checkpoint_sha256']=='97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973'
    assert value['model_integrity']['model_state_unchanged'] is True
    return value


def search(client,row,policy,target=None):
    start=time.perf_counter()
    response=client.post(BASE+'/search',files={'file':image(row,policy)},
        data={} if target is None else {'target_carrier_id':str(target)})
    response.raise_for_status();result=response.json()
    assert result['push_sent'] is False and result['development_only'] is True
    assert result['threshold']==.7254211227258719
    return result,(time.perf_counter()-start)*1000


def snapshot(client):
    response=client.get(BASE+'/carriers');response.raise_for_status();rows=response.json();result=[]
    for row in rows:
        assert row['compatible_model'] is True and row['dimension']==128 and row['image_count']==2
        vector=np.asarray(row['embedding'],dtype='<f4')
        result.append({**safe(row),'saved_prototype_bytes_sha256':hashlib.sha256(vector.tobytes()).hexdigest()})
    return sorted(result,key=lambda r:r['carrier_id'])


def register(client,case,policy):
    response=client.post(BASE+'/register',files=[('files',image(row,policy)) for row in case['registration']],
        data={'different_angles_confirmed':'true','display_name':'로컬 점검 '+case['source_label'],'flight_no':''})
    response.raise_for_status();value=response.json()
    assert value['success'] and value['dimension']==128 and value['image_count']==2
    assert value['angle_validation']['camera_angle_automatically_verified'] is False
    return value


def stats(values):
    return {'samples':len(values),'mean_ms':float(np.mean(values)),'p50_ms':float(np.quantile(values,.5)),
            'p95_ms':float(np.quantile(values,.95)),'minimum_ms':float(min(values)),'maximum_ms':float(max(values))}


def run_initial(plan,policy):
    with httpx.Client(timeout=30,trust_env=False) as client:
        initial=health(client);assert initial['carriers']==0,'Use a fresh isolated demo DB; never delete existing registrations'
        empty,_=search(client,plan['registered_carriers'][0]['query'],policy)
        assert empty['top1_id'] is None and not empty['accepted'] and empty['timings_ms']['inference_ms']==0
        row=plan['registered_carriers'][0]['registration'][0]
        one=client.post(BASE+'/register',files=[('files',image(row,policy))],data={'different_angles_confirmed':'true'})
        dup=client.post(BASE+'/register',files=[('files',image(row,policy))]*2,data={'different_angles_confirmed':'true'})
        unconfirmed=client.post(BASE+'/register',files=[('files',image(r,policy)) for r in plan['registered_carriers'][0]['registration']],data={'different_angles_confirmed':'false'})
        bad=client.post(BASE+'/search',files={'file':('invalid.png',b'not an image','image/png')})
        forged=client.post(BASE+'/notify',data={'carrier_id':'1','similarity':'1','confidence':'high'})
        assert all(response.status_code==422 for response in [one,dup,unconfirmed,bad,forged])
        registered=[register(client,case,policy) for case in plan['registered_carriers']]
        known=[]
        for case,carrier in zip(plan['registered_carriers'],registered):
            result,elapsed=search(client,case['query'],policy,carrier['carrier_id'])
            known.append({'source_label':case['source_label'],'expected_carrier_id':carrier['carrier_id'],
                'top1_matches_input_source':result['top1_id']==carrier['carrier_id'],
                'http_total_ms':elapsed,'result':safe(result)})
        unknown,unknown_ms=search(client,plan['gallery_unknown_query'],policy)
        serial=[];timings=[]
        for i in range(20):
            case=plan['registered_carriers'][i%2];cid=registered[i%2]['carrier_id']
            result,elapsed=search(client,case['query'],policy,cid)
            serial.append(elapsed);timings.append(result['timings_ms'])
        def concurrent_search(i):
            with httpx.Client(timeout=30,trust_env=False) as worker:
                return search(worker,plan['registered_carriers'][i%2]['query'],policy,registered[i%2]['carrier_id'])
        start=time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:concurrent=list(pool.map(concurrent_search,range(8)))
        concurrent_wall=(time.perf_counter()-start)*1000
        decision=client.post(BASE+'/notify',data={'search_id':known[0]['result']['search_id']});decision.raise_for_status()
        assert not decision.json()['push_sent'] and not decision.json()['notified']
        final=health(client);saved=snapshot(client)
    return {'schema':'phase11-real-loopback-smoke-v1','phase':'initial','device':'mps','model_batch_size':1,
        'scope':'Train functional/latency demonstration only, not independent accuracy',
        'plan_sha256':hashlib.sha256(PLAN.read_bytes()).hexdigest(),'initial_health':initial,
        'registration':safe(registered),'known_queries':known,'gallery_unknown_query':safe(unknown),
        'gallery_unknown_http_total_ms':unknown_ms,'negative_statuses':{'one_photo':one.status_code,'duplicate':dup.status_code,'angles_unconfirmed':unconfirmed.status_code,'invalid_image':bad.status_code,'forged_confidence':forged.status_code},
        'sequential_http_ms':stats(serial),
        'sequential_model_inference_ms':stats([t['inference_ms'] for t in timings]),
        'sequential_preprocessing_ms':stats([t['preprocessing_ms'] for t in timings]),
        'concurrent_requests':8,'concurrent_workers':4,'concurrent_wall_ms':concurrent_wall,
        'concurrent_http_ms':stats([elapsed for _,elapsed in concurrent]),
        'concurrent_inference_queue_ms':stats([v['timings_ms']['queue_wait_ms'] for v,_ in concurrent]),
        'concurrent_all_responses_valid':True,'notify':decision.json(),'final_health':final,
        'pre_restart_gallery_snapshot':saved,'test_images_or_features_used':0,'model_training_steps':0}


def verify_restart(plan,policy,baseline):
    with httpx.Client(timeout=30,trust_env=False) as client:
        current=health(client)
        assert current['instance_id']!=baseline['final_health']['instance_id'],'Actually restart server before this check'
        assert current['model']==baseline['final_health']['model']
        restored=snapshot(client);assert restored==baseline['pre_restart_gallery_snapshot']
        assert current['gallery_version']==baseline['final_health']['gallery_version']
        checks=[]
        for case,old in zip(plan['registered_carriers'],baseline['known_queries']):
            result,_=search(client,case['query'],policy,old['expected_carrier_id']);expected=old['result']
            assert all(result[k]==expected[k] for k in ['top1_id','accepted','threshold','model_version','gallery_version','notification_recommended'])
            delta=abs(result['similarity']-expected['similarity']);assert delta<=2e-5
            checks.append({'source_label':case['source_label'],'predictions_and_decisions_equal':True,'similarity_absolute_error':delta})
        previous=baseline['known_queries'][1]['result']['search_id']
        recovered=client.post(BASE+'/notify',data={'search_id':previous});recovered.raise_for_status();assert recovered.json()['is_stale'] is False
        cid=baseline['known_queries'][1]['expected_carrier_id']
        deleted=client.delete(BASE+f'/carriers/{cid}');deleted.raise_for_status()
        assert client.get(BASE+f'/carriers/{cid}').status_code==404
        stale=client.post(BASE+'/notify',data={'search_id':previous});stale.raise_for_status()
        assert stale.json()['is_stale'] is True and not stale.json()['notification_recommended']
        replacement=register(client,plan['registered_carriers'][1],policy)
        assert replacement['carrier_id']!=cid
        final=health(client)
    return {'schema':'phase11-real-loopback-restart-v1','phase':'restart','new_server_instance':True,
        'model_metadata_restored_exactly':True,'gallery_prototypes_and_versions_restored_exactly':True,
        'query_checks':checks,'saved_server_decision_survived_restart':True,
        'delete_result':deleted.json(),'stale_notification_after_delete':stale.json(),
        'replacement_registration':safe(replacement),'final_health':final,
        'test_images_or_features_used':0,'model_training_steps':0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['initial','restart']);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--baseline',type=Path)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a new receipt; preserve existing service state')
    plan=json.loads(PLAN.read_text());policy=ProtectedImagePolicy.load(ROOT)
    result=run_initial(plan,policy) if args.phase=='initial' else verify_restart(plan,policy,json.loads(args.baseline.read_text()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k in ['phase','sequential_http_ms','sequential_model_inference_ms','concurrent_http_ms','query_checks','gallery_prototypes_and_versions_restored_exactly','concurrent_all_responses_valid']},indent=2))


if __name__=='__main__':main()
