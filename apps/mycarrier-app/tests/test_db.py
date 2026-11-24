"""Synthetic SQLite migrations/snapshots; no model or research image reads."""
import concurrent.futures
import copy
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'db.py'
spec=importlib.util.spec_from_file_location('carrier_storage_test',SCRIPT)
db=importlib.util.module_from_spec(spec)
spec.loader.exec_module(db)


def model(version='model-a'):
    return {'model_version':version,'preprocessing_sha256':'1'*64,'dimension':128,
            'checkpoint_sha256':'2'*64,'device':'mps'}


def vector(seed=5):
    value=np.random.default_rng(seed).normal(size=128).astype(np.float32)
    return value/np.linalg.norm(value)


def images(seed=1):
    return [{'raw_sha256':f'{seed:064x}','pixel_sha256':f'{seed+100:064x}'},
            {'raw_sha256':f'{seed+1:064x}','pixel_sha256':f'{seed+101:064x}'}]


@pytest.fixture
def storage(tmp_path,monkeypatch):
    path=tmp_path/'gallery.sqlite3'
    monkeypatch.setattr(db,'DB_PATH',str(path))
    db.init_db(model_metadata=model())
    return path


def add(seed=1,metadata=None):
    return db.register_carrier_record('KE123',vector(seed),metadata or model(),images(seed),
                                      display_name='내 캐리어',different_angles_confirmed=True)


def test_registration_is_versioned_checksum_verified_and_persistent(storage):
    row=add()
    assert row['carrier_id']==row['user_id']==1
    assert row['gallery_version']==row['registered_gallery_version']==1
    assert row['compatible_model'] is True and row['image_count']==2
    assert row['dimension']==128 and row['different_angles_confirmed'] is True
    assert row['flight_no']=='KE123' and row['display_name']=='내 캐리어'
    original=np.asarray(row['embedding'],dtype=np.float32)
    db.init_db(storage,model())
    again=db.get_carrier(row['carrier_id'],model())
    np.testing.assert_array_equal(original,np.asarray(again['embedding'],dtype=np.float32))
    assert again['prototype_sha256']==row['prototype_sha256']
    assert db.gallery_version()==1
    assert 'embedding' not in db.get_carriers(model(),False)[0]


def test_old_schema_and_512_values_remain_byte_identical(tmp_path,monkeypatch):
    path=tmp_path/'old.sqlite3';old=json.dumps([1/np.sqrt(512)]*512)
    with sqlite3.connect(path) as conn:
        conn.executescript('CREATE TABLE users(user_id INTEGER PRIMARY KEY,flight_no TEXT,created_at TEXT);'
                          'CREATE TABLE carriers(carrier_id INTEGER PRIMARY KEY,user_id INTEGER,embedding TEXT,created_at TEXT);')
        conn.execute('INSERT INTO users VALUES(?,?,?)',(7,'KE77','old-user'))
        conn.execute('INSERT INTO carriers VALUES(?,?,?,?)',(9,7,old,'old-carrier'))
    monkeypatch.setattr(db,'DB_PATH',str(path));db.init_db(model_metadata=model())
    row=db.get_carrier(9,model())
    assert row['compatible_model'] is False and row['status']=='legacy_model_unknown'
    assert len(row['embedding'])==512 and row['image_count'] is None
    with sqlite3.connect(path) as conn:
        assert conn.execute('SELECT embedding FROM carriers WHERE carrier_id=9').fetchone()[0]==old
        assert conn.execute('SELECT flight_no,created_at FROM users WHERE user_id=7').fetchone()==('KE77','old-user')
    assert db.get_gallery_snapshot(model())['carriers']==[]
    assert db.get_gallery_snapshot(model())['excluded_carriers']==[{'carrier_id':9,'reason':'legacy_model_unknown'}]


def test_legacy_functions_are_preserved_but_not_implicitly_searchable(storage):
    uid=db.save_user('KE456');cid=db.save_carrier(uid,np.ones(512)/np.sqrt(512))
    assert db.get_user(uid)['flight_no']=='KE456'
    assert db.get_user_by_carrier(cid)=={'user_id':uid,'flight_no':'KE456'}
    assert db.count_carriers()==1
    assert db.get_gallery_snapshot(model())['carriers']==[]
    assert db.get_carriers()[0]['compatible_model'] is False
    assert db.get_user(999) is None and db.get_user_by_carrier(999) is None


def test_model_changes_do_not_mix_embeddings(storage):
    a=add(metadata=model('a'));b=add(3,model('b'))
    snapshot=db.get_gallery_snapshot(model('b'))
    assert [r['carrier_id'] for r in snapshot['carriers']]==[b['carrier_id']]
    assert snapshot['excluded_carriers']==[{'carrier_id':a['carrier_id'],'reason':'incompatible_model'}]
    assert db.get_carrier(a['carrier_id'],model('b'))['compatible_model'] is False
    assert db.get_carriers()[0]['compatible_model'] is None


def test_changed_operational_metadata_with_same_version_fails(storage):
    add();bad=model();bad['preprocessing_sha256']='3'*64
    with pytest.raises(db.StorageIntegrityError):add(3,bad)
    assert db.count_carriers()==1 and db.gallery_version()==1
    with pytest.raises(db.StorageIntegrityError):db.init_db(model_metadata=bad)


def test_nonoperational_runtime_metadata_does_not_relabel_the_model(storage):
    add();other=model();other['device']='other-local-process';other['startup_seconds']=2
    second=add(3,other)
    assert second['compatible_model'] is True
    assert len(db.get_gallery_snapshot(model())['carriers'])==2


@pytest.mark.parametrize('kind',['one_image','duplicate_raw','duplicate_pixel','bad_hash','bad_angle',
                                 'nan','wrong_dim','unnormalized','complex','bad_metadata','name_too_long'])
def test_invalid_registration_never_creates_user_or_changes_gallery(storage,kind):
    emb=vector();meta=model();photo=images();kwargs={}
    if kind=='one_image':photo.pop()
    elif kind=='duplicate_raw':photo[1]['raw_sha256']=photo[0]['raw_sha256']
    elif kind=='duplicate_pixel':photo[1]['pixel_sha256']=photo[0]['pixel_sha256']
    elif kind=='bad_hash':photo[0]['raw_sha256']='bad'
    elif kind=='bad_angle':kwargs['different_angles_confirmed']=False
    elif kind=='nan':emb[0]=np.nan
    elif kind=='wrong_dim':emb=np.ones(512)/np.sqrt(512)
    elif kind=='unnormalized':emb=np.ones(128)
    elif kind=='complex':emb=emb.astype(complex)
    elif kind=='bad_metadata':meta['dimension']=512
    else:kwargs['display_name']='x'*101
    with pytest.raises(ValueError):db.register_carrier_record('',emb,meta,photo,**kwargs)
    assert db.gallery_version()==0 and db.count_carriers()==0
    with sqlite3.connect(storage) as conn:assert conn.execute('SELECT COUNT(*) FROM users').fetchone()[0]==0


def test_insert_failure_rolls_back_user_revision_and_model(storage):
    with sqlite3.connect(storage) as conn:
        conn.execute("CREATE TRIGGER fail_carrier BEFORE INSERT ON carriers BEGIN SELECT RAISE(ABORT,'synthetic failure'); END")
    with pytest.raises(sqlite3.IntegrityError):add(metadata=model('new-version'))
    assert db.gallery_version()==0 and db.count_carriers()==0
    with sqlite3.connect(storage) as conn:
        assert conn.execute('SELECT COUNT(*) FROM users').fetchone()[0]==0
        assert conn.execute("SELECT COUNT(*) FROM model_registry WHERE model_version='new-version'").fetchone()[0]==0


def test_concurrent_registrations_have_no_lost_revisions_or_orphans(storage):
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(lambda n:add(2*n+1),range(24)))
    assert sorted(row['registered_gallery_version'] for row in rows)==list(range(1,25))
    assert len({row['carrier_id'] for row in rows})==24
    snapshot=db.get_gallery_snapshot(model())
    assert len(snapshot['carriers'])==snapshot['gallery_version']==24
    assert {r['gallery_version'] for r in snapshot['carriers']}=={24}
    with sqlite3.connect(storage) as conn:
        assert conn.execute('SELECT COUNT(*) FROM users').fetchone()[0]==24
        assert conn.execute('PRAGMA journal_mode').fetchone()[0]=='wal'


def test_deletion_increments_once_preserves_users_and_missing_is_noop(storage):
    first=add();second=add(3)
    assert db.delete_carrier(first['carrier_id'])==1 and db.gallery_version()==3
    assert db.delete_carrier(first['carrier_id'])==0 and db.gallery_version()==3
    assert db.get_carrier(first['carrier_id']) is None
    assert db.get_user(first['user_id']) is not None
    assert db.delete_all_carriers()==1 and db.gallery_version()==4
    assert db.delete_all_carriers()==0 and db.gallery_version()==4
    assert db.get_gallery_snapshot(model())['carriers']==[]


@pytest.mark.parametrize('field,value',[('embedding','[NaN]'),('embedding','[]'),('dimension',512),
    ('prototype_sha256','0'*64),('image_count',1),('different_angles_confirmed',0),
    ('preprocessing_sha256','0'*64),('image_meta_json','[]'),('registered_gallery_version',100)])
def test_corrupt_versioned_data_fails_closed_on_restart_and_read(storage,field,value):
    row=add()
    with sqlite3.connect(storage) as conn:conn.execute(f'UPDATE carriers SET {field}=? WHERE carrier_id=?',(value,row['carrier_id']))
    with pytest.raises(db.StorageIntegrityError):db.init_db(model_metadata=model())
    with pytest.raises(db.StorageIntegrityError):db.get_gallery_snapshot(model())


def test_registry_corruption_does_not_make_mislabeled_vectors_compatible(storage):
    add()
    wrong=model('other')
    with sqlite3.connect(storage) as conn:
        conn.execute('UPDATE model_registry SET identity_json=?',(json.dumps({k:v for k,v in wrong.items() if k!='device'}),))
    with pytest.raises(db.StorageIntegrityError):db.get_gallery_snapshot(wrong)


def test_forward_schema_is_not_downgraded(tmp_path,monkeypatch):
    path=tmp_path/'future.sqlite3'
    with sqlite3.connect(path) as conn:conn.execute('PRAGMA user_version=99')
    monkeypatch.setattr(db,'DB_PATH',str(path))
    with pytest.raises(db.StorageIntegrityError):db.init_db()
    with sqlite3.connect(path) as conn:assert conn.execute('PRAGMA user_version').fetchone()[0]==99


def test_search_decision_is_persistent_and_deletion_makes_it_stale(storage):
    row=add();revision=db.gallery_version()
    search=db.store_search_decision(row['carrier_id'],True,model()['model_version'],revision,True,'score_met',similarity=.9,target_carrier_id=row['carrier_id'])
    db.init_db(storage,model())
    result=db.get_search_decision(search,model())
    assert result['accepted'] is True and result['notification_recommended'] is True
    assert result['is_stale'] is False and result['push_sent'] is False
    db.delete_carrier(row['carrier_id'])
    result=db.get_search_decision(search,model())
    assert result['is_stale'] is True and result['notification_recommended'] is False
    assert result['original_notification_recommended'] is True
    assert db.get_search_decision('missing',model()) is None


def test_model_switch_invalidates_old_notification_without_gallery_mutation(storage):
    row=add();revision=db.gallery_version()
    search=db.store_search_decision(row['carrier_id'],True,model()['model_version'],revision,
                                    True,'score_met',similarity=.9,target_carrier_id=row['carrier_id'])
    replacement=model('model-b');replacement['checkpoint_sha256']='3'*64
    db.init_db(storage,replacement)
    assert db.gallery_version()==revision
    result=db.get_search_decision(search,replacement)
    assert result['is_stale'] is True and result['is_model_stale'] is True
    assert result['is_gallery_stale'] is False and result['stale_reason']=='model_changed'
    assert result['notification_recommended'] is False and result['original_notification_recommended'] is True
    assert result['current_model_version']=='model-b'


def test_notification_without_active_model_context_fails_closed(storage):
    row=add()
    search=db.store_search_decision(row['carrier_id'],True,model()['model_version'],db.gallery_version(),
                                    True,'score_met',similarity=.9,target_carrier_id=row['carrier_id'])
    result=db.get_search_decision(search)
    assert result['notification_recommended'] is False
    assert result['is_model_stale'] is True and result['stale_reason']=='model_changed'


def test_same_model_name_but_changed_operational_identity_invalidates_notification(storage):
    row=add()
    search=db.store_search_decision(row['carrier_id'],True,model()['model_version'],db.gallery_version(),
                                    True,'score_met',similarity=.9,target_carrier_id=row['carrier_id'])
    changed=model();changed['preprocessing_sha256']='4'*64
    result=db.get_search_decision(search,changed)
    assert result['notification_recommended'] is False
    assert result['is_model_stale'] is True and result['is_gallery_stale'] is False


def test_changed_gallery_rejects_storing_old_decision(storage):
    first=add();version=db.gallery_version();add(3)
    with pytest.raises(db.GalleryChangedError):
        db.store_search_decision(first['carrier_id'],True,model()['model_version'],version,True,'score_met',similarity=.9)


def test_empty_gallery_decision_and_non_target_match_never_notify(storage):
    search=db.store_search_decision(None,False,model()['model_version'],0,False,'empty_gallery')
    assert db.get_search_decision(search,model())['notification_recommended'] is False
    first=add();other=add(3)
    search=db.store_search_decision(first['carrier_id'],True,model()['model_version'],db.gallery_version(),False,'other_carrier',similarity=.9,target_carrier_id=other['carrier_id'])
    assert db.get_search_decision(search,model())['accepted'] is True
    assert db.get_search_decision(search,model())['notification_recommended'] is False
    with pytest.raises(ValueError):
        db.store_search_decision(first['carrier_id'],True,model()['model_version'],db.gallery_version(),True,'other_carrier',similarity=.9,target_carrier_id=other['carrier_id'])


@pytest.mark.parametrize('kind',['missing_candidate','wrong_model','bad_similarity','notify_rejected'])
def test_inconsistent_search_decisions_are_rejected(storage,kind):
    row=add();candidate=row['carrier_id'];version=model()['model_version'];accepted=True;notify=True;score=.9
    if kind=='missing_candidate':candidate=999
    elif kind=='wrong_model':version='other'
    elif kind=='bad_similarity':score=np.nan
    else:accepted=False
    with pytest.raises((ValueError,db.GalleryChangedError)):
        db.store_search_decision(candidate,accepted,version,db.gallery_version(),notify,'test',similarity=score)
