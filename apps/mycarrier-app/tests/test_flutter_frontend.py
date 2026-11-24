"""Original Flutter shell integration, auth and metadata-only history.

All models/images here are synthetic. No real Last2 or Test image is loaded.
"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_api import api, FakeEmbedder
from carrier_service.protection import ProtectedImagePolicy


def build(folder):
    for name in ('index.html','flutter_bootstrap.js','main.dart.js','assets/AssetManifest.bin'):
        path=folder/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b'<html>original-flutter-test-build</html>' if name=='index.html' else b'{}')
    return folder


def app(folder, database):
    return api.create_app(embedder_factory=FakeEmbedder,
        protection_policy=ProtectedImagePolicy([],[],summary={'synthetic':True}),
        database_path=database, demo_password='synthetic-demo-password',
        frontend_path=folder,live_enabled=False)


def test_flutter_root_and_assets_public_but_gallery_history_and_sources_private(tmp_path):
    folder=build(tmp_path/'web')
    with TestClient(app(folder,tmp_path/'gallery.db'),base_url='https://testserver') as client:
        assert 'original-flutter-test-build' in client.get('/').text
        assert client.get('/static/app/main.dart.js').status_code==200
        assert client.get('/static/flutter-camera.html').status_code==200
        assert client.get('/notifications').status_code==401
        assert client.get('/carriers').status_code==401
        assert client.get('/static/app/../../gallery.db').status_code!=200
        result=client.post('/demo/login',json={'password':'synthetic-demo-password'})
        assert result.status_code==200
        assert client.get('/notifications').json()==[]
        assert client.delete('/notifications',headers={'X-CSRF-Token':result.json()['csrf_token']}).status_code==405


@pytest.mark.parametrize('filename',['model.pt','data.npz','carriers.db','source.py','.env','main.dart.js.map'])
def test_public_build_rejects_private_source_or_weight_files(tmp_path,filename):
    folder=build(tmp_path/'web');(folder/filename).write_text('must-not-be-public')
    with pytest.raises(ValueError,match='private or source'):
        app(folder,tmp_path/'gallery.db')


def test_source_folder_cannot_be_mounted_as_public_flutter_build(tmp_path):
    folder=tmp_path/'source';folder.mkdir();(folder/'index.html').write_text('source-only')
    with pytest.raises(ValueError,match='completed Flutter'):
        app(folder,tmp_path/'gallery.db')


def test_public_build_rejects_symlinks(tmp_path):
    folder=build(tmp_path/'web');secret=tmp_path/'private';secret.write_text('private')
    (folder/'leak').symlink_to(secret)
    with pytest.raises(ValueError,match='private or source'):
        app(folder,tmp_path/'gallery.db')


def test_history_restores_events_without_vectors_and_marks_deleted_gallery_stale(tmp_path):
    import hashlib,json
    from test_api import png
    import db
    from carrier_service.roi import ROI_POLICY_SHA256
    from live_store import model_identity
    application=app(build(tmp_path/'web'),tmp_path/'gallery.db')
    with TestClient(application,base_url='https://testserver') as client:
        login=client.post('/demo/login',json={'password':'synthetic-demo-password'}).json()
        headers={'X-CSRF-Token':login['csrf_token']}
        photos=[png((210,20,10)),png((230,25,15))]
        registered=client.post('/register',headers=headers,data={'different_angles_confirmed':'true',
            'rois':json.dumps([{'source_sha256':hashlib.sha256(raw).hexdigest(),'box':[5,5,59,59]} for raw in photos])},
            files=[('files',('photo.png',raw,'image/png')) for raw in photos])
        assert registered.status_code==200,registered.text
        carrier_id=registered.json()['carrier_id']
        store=application.state.live_store
        session=store.create('synthetic-publisher')
        claim=store.begin_frame(session['session_id'],'synthetic-publisher',session['segment_id'],0,session['ticket'])
        candidate={'carrier_id':carrier_id,'top1_id':carrier_id,'similarity':.9,
                   'threshold':.7254211227258719,'operating_point':'fpir5','track_id':1,
                   'confirmation_count':3,'score_aggregation':'minimum_of_three_confirming_cosines',
                   'model_version':application.state.model.metadata['model_version'],
                   'model_identity_sha256':model_identity(application.state.model.metadata),
                   'gallery_version':db.gallery_version(),'roi_policy_sha256':ROI_POLICY_SHA256}
        store.finish_frame(claim,[candidate],gallery_path=db.DB_PATH,gallery_version=db.gallery_version())
        history=client.get('/notifications').json()
        assert len(history)==1 and history[0]['carrier_id']==carrier_id
        assert history[0]['replayed'] and not history[0]['is_stale'] and history[0]['push_sent'] is False
        assert not any(key in history[0] for key in ['embedding','prototype','vector','ticket','publisher'])
        event_id=history[0]['event_id']
        assert client.get('/notifications').json()[0]['event_id']==event_id
        assert client.delete(f'/carriers/{carrier_id}',headers=headers).status_code==200
        stale=client.get('/notifications').json()[0]
        assert stale['event_id']==event_id and stale['is_stale'] and not stale['notification_recommended']
        assert stale['thumbnail'] is None
