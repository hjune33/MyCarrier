"""Synthetic five-view capture, persistence, quality and compatibility checks.

No real model, camera, Test image or evaluation metric is used here.
"""
import hashlib
import io
import json
import sqlite3

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pytest
from fastapi.testclient import TestClient

from test_api import api, FakeEmbedder, register
from carrier_service.protection import ProtectedImagePolicy
from video_reid.detection import Detection
import db
from guided_registration import mean_five, QUALITY_SHA
from registration_policy import VIEWS, gallery_compatible


class Detector:
    def __init__(self):
        self.boxes = [Detection((64., 48., 576., 592.), .9)]

    def detect(self, image):
        return self.boxes


def photo(index=0, *, blur=False, dark=False, over=False):
    image = Image.new('RGB', (640, 640), (145, 150, 155))
    draw = ImageDraw.Draw(image)
    draw.rectangle((64, 48, 576, 592), fill=(160+index*8, 75+index*3, 60))
    for x in range(80+index, 560, 14+index):
        draw.line((x, 70, x, 570), fill=(50, 35, 30), width=4)
    draw.rectangle((95+index*13, 100, 185+index*13, 190), fill=(215, 180, 125))
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(18))
    if dark or over:
        values = np.asarray(image, dtype=np.float32)
        values = values*.15 if dark else 238+values*.06
        image = Image.fromarray(values.astype(np.uint8))
    buffer = io.BytesIO();image.save(buffer, format='JPEG', quality=90);image.close()
    return buffer.getvalue()


def application(path, password=''):
    model = FakeEmbedder(); detector = Detector()
    app = api.create_app(embedder_factory=lambda:model, detector_factory=lambda:detector,
        database_path=path, live_enabled=True, demo_password=password,
        protection_policy=ProtectedImagePolicy([], [], summary={'synthetic':True}))
    return app, model, detector


def guided(client, raws=None, regions=None, confirmed=True, headers=None):
    raws = raws if raws is not None else [photo(i) for i in range(5)]
    return client.post('/register/guided',headers=headers or {},
        data={'regions':json.dumps(regions if regions is not None else [None]*5),
              'views_confirmed':str(confirmed).lower(),'display_name':'다섯 방향 캐리어'},
        files=[('files',(f'{i}.jpg',raw,'image/jpeg')) for i,raw in enumerate(raws)])


def test_quality_check_does_not_embed_and_rejects_blur_exposure_small_and_clipped(tmp_path):
    app,model,detector=application(tmp_path/'test.db')
    with TestClient(app) as client:
        check=lambda raw:client.post('/registration/guided/check',files={'file':('frame.jpg',raw,'image/jpeg')})
        good=check(photo()).json()
        assert good['acceptable'] and good['quality_policy_sha256']==QUALITY_SHA
        assert good['angle_automatically_verified'] is False
        for raw in [photo(blur=True),photo(dark=True),photo(over=True)]:
            result=check(raw).json();assert not result['acceptable'] and '다시 촬영' in result['message']
        detector.boxes=[Detection((0.,48.,576.,592.),.9)]
        assert check(photo()).json()['reason']=='edge_contact'
        detector.boxes=[Detection((200.,200.,280.,300.),.9)]
        assert check(photo()).json()['reason']=='too_small'
        detector.boxes=[]
        assert check(photo()).json()['reason']=='no_suitcase'
        detector.boxes=[Detection((64.,48.,576.,592.),.9)]*2
        assert check(photo()).json()['reason']=='multiple_suitcases'
        assert model.calls==0 and db.count_carriers()==0


def test_explicit_manual_region_supports_undetected_top_and_bottom(tmp_path):
    app,model,detector=application(tmp_path/'test.db');detector.boxes=[]
    with TestClient(app) as client:
        result=client.post('/registration/guided/check',data={'region':json.dumps([.1,.075,.9,.925])},
            files={'file':('frame.jpg',photo(),'image/jpeg')})
        assert result.status_code==200
        assert result.json()['acceptable'] and result.json()['region_source']=='user_region'
        assert result.json()['angle_automatically_verified'] is False
        assert model.calls==0


@pytest.mark.parametrize('region',['null','[0,0,2,1]','[0,0,true,1]','{}','not json'])
def test_invalid_manual_regions_cannot_bypass_server_validation(tmp_path,region):
    app,_,_=application(tmp_path/'test.db')
    with TestClient(app) as client:
        result=client.post('/registration/guided/check',data={'region':region},
            files={'file':('frame.jpg',photo(),'image/jpeg')})
        # Explicit JSON null means normal automatic detection; all other malformed values fail.
        assert result.status_code==(200 if region=='null' else 422)


def test_five_originals_and_unit_prototype_restore_search_and_delete_with_old_pair(tmp_path):
    path=tmp_path/'test.db';app,model,_=application(path);raws=[photo(i) for i in range(5)]
    with TestClient(app) as client:
        old=register(client);assert old.status_code==200
        response=guided(client,raws);assert response.status_code==200,response.text
        body=response.json();carrier=body['carrier_id']
        assert body['image_count']==body['used_frames']==5 and body['live_compatible']
        assert 'embedding' not in body and body['camera_angle_automatically_verified'] is False
        assert [item['view'] for item in body['image_metadata']]==list(VIEWS)
        assert model.calls==7
        for view,raw in zip(VIEWS,raws):
            saved=client.get(f'/carriers/{carrier}/photos/{view}')
            assert saved.status_code==200 and saved.content==raw
            assert saved.headers['cache-control']=='no-store'
        snapshot=db.get_gallery_snapshot(model.metadata)
        vector=next(row['embedding'] for row in snapshot['carriers'] if row['carrier_id']==carrier)
        assert np.asarray(vector).shape==(128,) and np.isclose(np.linalg.norm(vector),1)
        assert client.get(f'/carriers/{old.json()["carrier_id"]}').json()['image_count']==2
    restored,model2,_=application(path)
    with TestClient(restored) as client:
        assert db.count_carriers()==2
        for view,raw in zip(VIEWS,raws):assert client.get(f'/carriers/{carrier}/photos/{view}').content==raw
        raw=photo(3)
        result=client.post('/search',data={'target_carrier_id':carrier,'roi':json.dumps({
            'source_sha256':hashlib.sha256(raw).hexdigest(),'box':[64,48,576,592]})},
            files={'file':('query.jpg',raw,'image/jpeg')})
        assert result.status_code==200 and result.json()['gallery_version']==2
        assert model2.calls==1
        assert client.delete(f'/carriers/{carrier}').status_code==200
        assert client.get(f'/carriers/{carrier}/photos/front').status_code==404
        with sqlite3.connect(path) as conn:assert conn.execute('SELECT COUNT(*) FROM carrier_photos').fetchone()[0]==0


@pytest.mark.parametrize('case',['count','unconfirmed','duplicate','blurred','bad_regions'])
def test_failed_guided_registration_never_creates_partial_record(tmp_path,case):
    path=tmp_path/'test.db';app,model,_=application(path);raws=[photo(i) for i in range(5)]
    if case=='count':raws=raws[:4]
    if case=='duplicate':raws[4]=raws[0]
    if case=='blurred':raws[2]=photo(2,blur=True)
    with TestClient(app) as client:
        response=guided(client,raws,regions=[] if case=='bad_regions' else None,confirmed=case!='unconfirmed')
        assert response.status_code==422,response.text
        assert db.gallery_version()==0 and db.count_carriers()==0 and model.calls==0
        with sqlite3.connect(path) as conn:
            assert conn.execute('SELECT COUNT(*) FROM carrier_photos').fetchone()[0]==0
            assert conn.execute('SELECT COUNT(*) FROM users').fetchone()[0]==0


def test_quality_and_saved_photos_require_existing_demo_auth_and_csrf(tmp_path):
    app,_,_=application(tmp_path/'test.db','synthetic-guided-password')
    with TestClient(app,base_url='https://testserver') as client:
        assert client.get('/carriers/1/photos/front').status_code==401
        assert client.post('/registration/guided/check').status_code==401
        login=client.post('/demo/login',json={'password':'synthetic-guided-password'}).json()
        assert guided(client).status_code==403
        result=guided(client,headers={'X-CSRF-Token':login['csrf_token']})
        assert result.status_code==200,result.text
        carrier=result.json()['carrier_id']
        assert client.get(f'/carriers/{carrier}/photos/front').status_code==200
        assert client.get(f'/carriers/{carrier}/photos/unknown').status_code==404


def test_corrupted_saved_photo_is_not_served(tmp_path):
    path=tmp_path/'test.db';app,_,_=application(path)
    with TestClient(app) as client:
        response=guided(client);assert response.status_code==200,response.text
        carrier=response.json()['carrier_id']
        with sqlite3.connect(path) as conn:
            conn.execute("UPDATE carrier_photos SET content=? WHERE carrier_id=? AND view='front'",(b'corrupt',carrier))
        assert client.get(f'/carriers/{carrier}/photos/front').status_code==503


def test_five_view_mean_normalizes_each_photo_before_averaging():
    vectors=np.zeros((5,128));vectors[:3,0]=[1,100,2];vectors[3:,1]=[1,20]
    expected=np.zeros(128);expected[:2]=[3,2];expected/=np.linalg.norm(expected)
    assert np.allclose(mean_five(vectors),expected)
    with pytest.raises(ValueError):mean_five(np.zeros((5,128)))
