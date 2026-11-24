"""FastAPI integration with synthetic photos and an injected 128D fake model.

No real model, MPS, research image, Test vector or external flight API is used.
"""
import asyncio
import concurrent.futures
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import sys
import threading

import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

APP_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP_ROOT))
spec=importlib.util.spec_from_file_location('carrier_api_under_test',APP_ROOT/'main.py')
api=importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)
from carrier_service.model import EmbeddingResult
from carrier_service.images import ImageLimits


def png(color=(210,20,10),*,compression=6):
    with Image.new('RGB',(64,64),color) as image:
        buffer=io.BytesIO();image.save(buffer,format='PNG',compress_level=compression)
        return buffer.getvalue()


class FakeEmbedder:
    def __init__(self):
        self.calls=0;self.busy=False;self.checked=0;self._lock=threading.Lock()
        self._metadata={'model_version':'last2-seed42-epoch3-97ad652a78d76bfa',
            'dimension':128,'embedding_dimension':128,'preprocessing_sha256':'1'*64,
            'checkpoint_sha256':'97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973',
            'model_state_sha256':'2'*64,'device':'synthetic-test','dtype':'float32'}

    @property
    def metadata(self):return dict(self._metadata)

    def embed(self,image):
        with self._lock:
            if self.busy:raise api.ModelBusyError('synthetic queue full')
            self.calls+=1
        channel=int(np.argmax(np.asarray(image,dtype=np.float32).mean(axis=(0,1))))
        vector=np.zeros(128,dtype=np.float32);vector[channel]=1
        return EmbeddingResult(vector,{'queue_wait_ms':0.1,'preprocessing_ms':0.2,
            'inference_ms':0.3,'total_ms':0.6},{})

    def verify_unchanged(self):
        self.checked+=1
        return {'verified':True,'model_inference_calls':0}


def application(path,fake=None,protection=None,operating_point='fpir5'):
    fake=fake or FakeEmbedder()
    protection=protection or api.ProtectedImagePolicy([],[],summary={'synthetic_fixture':True})
    return api.create_app(embedder_factory=lambda:fake,protection_policy=protection,
                          database_path=path,operating_point=operating_point),fake


@pytest.fixture
def client(tmp_path,monkeypatch):
    # Any accidental flight request fails locally, without touching credentials.
    monkeypatch.setattr(api.requests,'get',lambda *a,**kw:pytest.fail('external flight request forbidden in these tests'))
    app,fake=application(tmp_path/'app.sqlite3')
    with TestClient(app) as value:
        yield value,fake,tmp_path/'app.sqlite3'
    assert fake.checked==1


def register(client,*,base=(210,20,10),other=(230,25,15),confirmed=True,name='내 캐리어'):
    return client.post('/register',data={'flight_no':'KE123','display_name':name,
                         'different_angles_confirmed':str(confirmed).lower()},
        files=[('files',('first.png',png(base),'image/png')),
               ('files',('second.png',png(other),'image/png'))])


def search(client,*,color=(240,10,5),target=None):
    data={} if target is None else {'target_carrier_id':str(target)}
    return client.post('/search',data=data,files={'file':('query.png',png(color),'image/png')})


def test_health_and_home_do_not_trigger_fake_image_inference(client):
    http,fake,_=client
    response=http.get('/health');assert response.status_code==200
    body=response.json()
    assert body['status']=='ready' and body['development_only'] is True
    assert body['model']['dimension']==128 and body['gallery_version']==0
    assert body['threshold_policy']['similarity_is_probability'] is False
    assert body['threshold_policy']['current_gallery_fpir_guaranteed'] is False
    assert body['push_integration_enabled'] is False
    assert http.get('/').headers['content-type'].startswith('text/html')
    assert fake.calls==0


def test_exact_two_photo_registration_list_detail_and_delete(client):
    http,fake,_=client;response=register(http)
    assert response.status_code==200,response.text
    body=response.json();cid=body['carrier_id']
    assert body['success'] is True and body['image_count']==body['used_frames']==2
    assert body['dimension']==128 and body['development_only'] is True
    assert body['gallery_version']==1 and body['thumbnail'].startswith('data:image/jpeg;base64,')
    np.testing.assert_array_equal(np.asarray(body['embedding']),np.eye(128)[0])
    assert fake.calls==2
    listing=http.get('/carriers').json()
    assert len(listing)==1 and listing[0]['compatible_model'] is True
    detail=http.get(f'/carriers/{cid}').json()
    assert detail['image_count']==2 and detail['display_name']=='내 캐리어'
    assert 'embedding' not in detail
    deletion=http.delete(f'/carriers/{cid}')
    assert deletion.status_code==200 and deletion.json()['gallery_version']==2
    assert http.get('/carriers').json()==[]
    assert http.get(f'/carriers/{cid}').status_code==404
    assert http.delete(f'/carriers/{cid}').status_code==404


@pytest.mark.parametrize('count',[0,1,3])
def test_registration_count_errors_do_not_infer_or_write(client,count):
    http,fake,_=client
    photos=[('files',(f'{i}.png',png((200+i,20,10)),'image/png')) for i in range(count)]
    response=http.post('/register',data={'different_angles_confirmed':'true'},files=photos)
    assert response.status_code==422
    if count:assert response.json()['reason']=='two_photos_required'
    assert fake.calls==0 and http.get('/carriers').json()==[]


def test_angle_confirmation_required_before_embedding(client):
    http,fake,_=client;response=register(http,confirmed=False)
    assert response.status_code==422
    assert response.json()['reason']=='different_angles_confirmation_required'
    assert fake.calls==0 and http.get('/carriers').json()==[]


@pytest.mark.parametrize('same_pixels_only',[False,True])
def test_duplicate_raw_or_rgb_photos_rejected_before_inference(client,same_pixels_only):
    http,fake,_=client
    first=png(compression=0);second=png(compression=9) if same_pixels_only else first
    if same_pixels_only:assert first!=second
    response=http.post('/register',data={'different_angles_confirmed':'true'},files=[
        ('files',('a.png',first,'image/png')),('files',('b.png',second,'image/png'))])
    assert response.status_code==422 and response.json()['reason']=='duplicate_registration_photos'
    assert fake.calls==0


def test_invalid_and_oversized_image_rejected(client,monkeypatch):
    http,fake,_=client
    response=http.post('/register',data={'different_angles_confirmed':'true'},files=[
        ('files',('a.png',b'not an image','image/png')),('files',('b.png',png(),'image/png'))])
    assert response.status_code==422 and fake.calls==0
    monkeypatch.setattr(api,'DEFAULT_LIMITS',ImageLimits(max_bytes=128))
    response=http.post('/search',files={'file':('huge.png',b'x'*129,'image/png')})
    assert response.status_code==413 and response.json()['reason']=='image_too_large'
    assert fake.calls==0


def test_protected_synthetic_photo_is_denied_before_model(tmp_path):
    raw=png();policy=api.ProtectedImagePolicy([hashlib.sha256(raw).hexdigest()],[])
    app,fake=application(tmp_path/'protected.sqlite3',protection=policy)
    with TestClient(app) as http:
        response=search(http,color=(210,20,10))
        assert response.status_code==422 and response.json()['reason']=='protected_image'
        assert fake.calls==0


def test_empty_gallery_has_no_inference_and_no_similarity(client):
    http,fake,_=client;response=search(http)
    assert response.status_code==200
    body=response.json()
    assert body['top1_id'] is None and body['similarity'] is None
    assert body['accepted'] is False and body['notification_recommended'] is False
    assert body['push_sent'] is False and body['reason']=='gallery_empty'
    assert body['gallery_size']==0 and fake.calls==0
    assert http.post('/notify',data={'search_id':body['search_id']}).json()['notified'] is False


def test_top1_acceptance_is_score_only_and_notification_requires_target(client):
    http,fake,_=client;cid=register(http).json()['carrier_id']
    unaddressed=search(http).json()
    assert unaddressed['accepted'] is True and unaddressed['top1_id']==cid
    assert unaddressed['similarity']==pytest.approx(1.)
    assert unaddressed['notification_recommended'] is False
    assert unaddressed['notification_reason']=='target_not_specified'
    addressed=search(http,target=cid).json()
    assert addressed['notification_recommended'] is True and addressed['push_sent'] is False
    assert addressed['threshold']==.7254211227258719
    assert addressed['operating_point']=='fpir5' and addressed['development_only'] is True
    assert 'confidence' not in addressed and addressed['threshold_policy']['similarity_is_probability'] is False
    notification=http.post('/notify',data={'search_id':addressed['search_id']}).json()
    assert notification['notification_recommended'] is True
    assert notification['notified'] is notification['push_sent'] is False
    assert fake.calls==4


def test_wrong_target_and_low_score_do_not_recommend_notification(client):
    http,_,_=client;red=register(http).json()['carrier_id']
    green=register(http,base=(15,210,20),other=(20,240,15),name='초록 캐리어').json()['carrier_id']
    match=search(http,color=(10,250,15),target=red).json()
    assert match['top1_id']==green and match['accepted'] is True
    assert match['notification_recommended'] is False
    assert match['notification_reason']=='accepted_different_carrier'
    rejected=search(http,color=(10,15,250),target=red).json()
    assert rejected['top1_id']==red  # Exact cosine tie uses ascending carrier ID.
    assert rejected['similarity']==0 and rejected['accepted'] is False
    assert rejected['notification_recommended'] is False
    assert http.post('/notify',data={'search_id':rejected['search_id'],'confidence':'high','similarity':1}).json()['notification_recommended'] is False


def test_notification_cannot_be_forged_with_client_confidence_and_becomes_stale(client):
    http,_,_=client;cid=register(http).json()['carrier_id']
    assert http.post('/notify',data={'carrier_id':cid,'similarity':1.,'confidence':'high'}).status_code==422
    assert http.post('/notify',data={'search_id':'made-up','confidence':'high'}).status_code==404
    result=search(http,target=cid).json()
    http.delete(f'/carriers/{cid}')
    response=http.post('/notify',data={'search_id':result['search_id']})
    assert response.status_code==200
    body=response.json();assert body['is_stale'] is True
    assert body['notification_recommended'] is body['push_sent'] is body['notified'] is False


def test_target_missing_legacy_or_invalid_id_has_clear_error(client):
    http,fake,_=client
    assert search(http,target=999).status_code==404
    assert search(http,target=-1).status_code==404
    uid=api.db.save_user('KE999');legacy=api.db.save_carrier(uid,np.ones(512)/np.sqrt(512))
    response=search(http,target=legacy)
    assert response.status_code==422
    assert fake.calls==0
    empty=search(http).json()
    assert empty['gallery_size']==0 and empty['excluded_legacy_or_incompatible_count']==1


def test_second_development_operating_point_is_configuration_not_test_tuning(tmp_path):
    app,_=application(tmp_path/'fpir10.sqlite3',operating_point='fpir10')
    with TestClient(app) as http:
        register(http)
        body=search(http).json()
        assert body['threshold']==.7070059653125683 and body['operating_point']=='fpir10'
        assert body['development_only'] is True


def test_model_busy_does_not_commit_partial_registration(client):
    http,fake,path=client;fake.busy=True
    response=register(http)
    assert response.status_code==503 and response.json()['reason']=='model_busy'
    assert http.get('/carriers').json()==[]
    with sqlite3.connect(path) as conn:
        assert conn.execute('SELECT COUNT(*) FROM users').fetchone()[0]==0


def test_corrupt_prototype_returns_service_error_instead_of_match(client):
    http,_,path=client;register(http)
    with sqlite3.connect(path) as conn:conn.execute("UPDATE carriers SET prototype_sha256=?",('0'*64,))
    response=search(http)
    assert response.status_code==503 and response.json()['reason']=='storage_integrity'
    assert http.get('/carriers').status_code==503


def test_gallery_change_during_inference_returns_conflict_without_stale_decision(client,monkeypatch):
    http,fake,path=client;cid=register(http).json()['carrier_id']
    original=fake.embed
    def changed(image):
        result=original(image)
        api.db.delete_carrier(cid)
        return result
    monkeypatch.setattr(fake,'embed',changed)
    response=search(http,target=cid)
    assert response.status_code==409 and response.json()['reason']=='gallery_changed'
    with sqlite3.connect(path) as conn:
        assert conn.execute('SELECT COUNT(*) FROM search_decisions').fetchone()[0]==0


def test_resource_error_is_reported_as_unavailable_without_notification(client,monkeypatch):
    http,fake,path=client;register(http)
    def exhausted(image):raise api.ModelResourceError('synthetic memory guard')
    monkeypatch.setattr(fake,'embed',exhausted)
    response=search(http)
    assert response.status_code==503 and response.json()['reason']=='model_resource_limit'
    with sqlite3.connect(path) as conn:
        assert conn.execute('SELECT COUNT(*) FROM search_decisions').fetchone()[0]==0


def test_restarting_lifespan_restores_same_gallery_and_search_results(tmp_path):
    path=tmp_path/'restart.sqlite3';first_app,first=application(path)
    with TestClient(first_app) as http:
        row=register(http).json();original=search(http,target=row['carrier_id']).json()
        instance=http.get('/health').json()['instance_id']
    assert first.checked==1
    second_app,second=application(path)
    with TestClient(second_app) as http:
        detail=http.get(f"/carriers/{row['carrier_id']}").json()
        restored=search(http,target=row['carrier_id']).json()
        assert http.get('/health').json()['instance_id']!=instance
        assert detail['prototype_sha256']==row['prototype_sha256']
        assert detail['gallery_version']==original['gallery_version']==restored['gallery_version']
        assert (restored['top1_id'],restored['similarity'],restored['accepted'])==(original['top1_id'],original['similarity'],original['accepted'])
    assert second.checked==1


def test_model_restart_cannot_reuse_old_model_notification_decision(tmp_path):
    path=tmp_path/'model-change.sqlite3';first_app,_=application(path)
    with TestClient(first_app) as http:
        cid=register(http).json()['carrier_id']
        original=search(http,target=cid).json()
        assert original['notification_recommended'] is True
    replacement=FakeEmbedder()
    replacement._metadata.update(model_version='replacement-model',checkpoint_sha256='3'*64,
                                  model_state_sha256='4'*64)
    second_app,_=application(path,fake=replacement)
    with TestClient(second_app) as http:
        assert http.get('/health').json()['gallery_version']==original['gallery_version']
        response=http.post('/notify',data={'search_id':original['search_id']})
        assert response.status_code==200
        body=response.json()
        assert body['is_stale'] is True and body['reason']=='model_changed'
        assert body['notification_recommended'] is body['notified'] is body['push_sent'] is False
        assert replacement.calls==0


def test_concurrent_registrations_and_searches_use_consistent_versions(client):
    http,_,_=client
    def add(index):return register(http,base=(180+index,15,10),other=(210+index,20,15)).json()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        registered=list(pool.map(add,range(8)))
    assert sorted(item['registered_gallery_version'] for item in registered)==list(range(1,9))
    assert http.get('/health').json()['gallery_version']==8
    target=min(item['carrier_id'] for item in registered)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        responses=list(pool.map(lambda _:search(http,target=target),range(8)))
    assert all(response.status_code==200 for response in responses)
    assert all(response.json()['top1_id']==target and response.json()['gallery_version']==8 for response in responses)


def test_video_and_bulk_delete_are_not_enabled(client):
    http,_,_=client
    assert http.post('/register_video').status_code==501
    assert http.delete('/carriers').status_code==405


@pytest.mark.parametrize('length',['nope','-1','3,4'])
def test_malformed_content_length_rejected_before_image_or_model(client,length):
    http,fake,_=client
    response=http.post('/search',content=b'x',headers={'content-length':length,'content-type':'application/octet-stream'})
    assert response.status_code==400 and response.json()['reason']=='invalid_content_length'
    assert fake.calls==0


def test_body_limit_handles_chunked_streams_before_downstream_parser():
    async def exercise():
        messages=[];chunks=iter([{'type':'http.request','body':b'a'*10,'more_body':True},
                                 {'type':'http.request','body':b'b'*10,'more_body':False}])
        async def receive():return next(chunks)
        async def send(message):messages.append(message)
        async def forbidden(scope,receive,send):pytest.fail('oversized chunks reached multipart parser')
        middleware=api.UploadBodyLimit(forbidden,maximum=16)
        await middleware({'type':'http','method':'POST','path':'/register','headers':[]},receive,send)
        assert messages[0]['status']==413
        assert json.loads(messages[1]['body'])['reason']=='request_too_large'
    asyncio.run(exercise())


def test_declared_oversize_and_duplicate_lengths_rejected(client):
    http,fake,_=client
    response=http.post('/register',content=b'x',headers={'content-length':str(api.MAX_REQUEST_BYTES+1)})
    assert response.status_code==413
    response=http.post('/search',content=b'x',headers=[('Content-Length','1'),('Content-Length','2')])
    assert response.status_code==400
    assert fake.calls==0
