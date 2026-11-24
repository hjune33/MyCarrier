"""Five uploaded photos: formats, ordered views, ROI and legacy preservation."""
import hashlib
import io
import json

import pytest
from PIL import Image
from fastapi.testclient import TestClient

from test_api import application, png, register
from registration_policy import VIEWS, PHOTO_VERSION


def photos():
    return [png((170+i*9,25+i*4,10)) for i in range(5)]


def upload(client,raws=None,views=None,confirmed=True,rois=True):
    raws=photos() if raws is None else raws
    fields={'views':json.dumps(list(VIEWS) if views is None else views),
            'different_angles_confirmed':str(confirmed).lower(),'display_name':'다섯 방향 사진'}
    if rois:
        fields['rois']=json.dumps([{'source_sha256':hashlib.sha256(raw).hexdigest(),'box':[5,5,59,59]} for raw in raws])
    return client.post('/register',data=fields,files=[('files',(f'{i}.png',raw,'image/png')) for i,raw in enumerate(raws)])


def test_five_photo_upload_preserves_png_originals_and_provides_jpeg_previews(tmp_path):
    app,model=application(tmp_path/'photo.db')
    with TestClient(app) as client:
        old=register(client);assert old.status_code==200
        result=upload(client);assert result.status_code==200,result.text
        record=result.json();cid=record['carrier_id']
        assert record['image_count']==5 and record['registration_policy']==PHOTO_VERSION
        assert record['live_compatible'] and record['camera_angle_automatically_verified'] is False
        assert [item['view'] for item in record['image_metadata']]==list(VIEWS)
        assert all(item['registration_policy']==PHOTO_VERSION for item in record['image_metadata'])
        for view,raw in zip(VIEWS,photos()):
            original=client.get(f'/carriers/{cid}/photos/{view}')
            assert original.content==raw and original.headers['content-type']=='image/png'
            preview=client.get(f'/carriers/{cid}/photos/{view}?preview=true')
            assert preview.headers['content-type']=='image/jpeg'
            with Image.open(io.BytesIO(preview.content)) as image:assert image.format=='JPEG'
            assert client.get(f'/carriers/{cid}/photos/{view}').content==raw
        assert client.get(f'/carriers/{old.json()["carrier_id"]}').json()['image_count']==2
        assert model.calls==7


@pytest.mark.parametrize('case',['four','unconfirmed','missing_roi','wrong_views','duplicate'])
def test_invalid_photo_five_requests_do_not_write_or_embed(tmp_path,case):
    app,model=application(tmp_path/'photo.db');raws=photos()
    if case=='four':raws=raws[:4]
    if case=='duplicate':raws[-1]=raws[0]
    with TestClient(app) as client:
        result=upload(client,raws,views=list(reversed(VIEWS)) if case=='wrong_views' else None,
                      confirmed=case!='unconfirmed',rois=case!='missing_roi')
        assert result.status_code==422,result.text
        assert model.calls==0 and client.get('/carriers').json()==[]
