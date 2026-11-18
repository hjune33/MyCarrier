"""Synthetic model ZIP/readback tests; no research files or remote writes."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import zipfile

import pytest

spec=importlib.util.spec_from_file_location('phase8_backup',Path(__file__).resolve().parents[1]/'phase8_backup.py')
backup=importlib.util.module_from_spec(spec);spec.loader.exec_module(backup)


def make_archive(tmp_path, *, member='models/adapter.pt'):
    content=b'synthetic checkpoint bytes'*32
    manifest={member:{'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}}
    archive=tmp_path/'models.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr(member,content)
        bundle.writestr(backup.MANIFEST,json.dumps(manifest))
    return archive


def package(tmp_path):
    source=make_archive(tmp_path)
    value=backup.inspect_archive(source)
    path=tmp_path/'package.json';backup.write_json(path,value)
    return source,path,value


def test_inspection_and_fresh_readback(tmp_path):
    source,path,value=package(tmp_path)
    readback=tmp_path/'remote-readback.zip';shutil.copyfile(source,readback)
    result=backup.verify_external(path,readback,file_id='grounded123',location='https://drive.google.com/file/d/grounded123/view',folder_id='folder456')
    assert result['external_backup_verified']
    assert result['archive_sha256']==value['archive_sha256']==result['readback_sha256']
    assert result['all_entries_sha256_verified'] and result['archive_crc_verified']
    assert result['provider_checksum_returned'] is False


def test_reject_wrong_expected_sha(tmp_path):
    archive=make_archive(tmp_path)
    with pytest.raises(ValueError,match='independent expected'):
        backup.inspect_archive(archive,expected_sha='0'*64)


@pytest.mark.parametrize('member',['../weights.pt','/weights.pt','data/carrier.jpg','.env','secrets/config.json'])
def test_reject_unsafe_or_raw_member(tmp_path,member):
    with pytest.raises(ValueError,match='Unsafe or out-of-scope'):
        backup.inspect_archive(make_archive(tmp_path,member=member))


def test_split_assemble_matches_exact_original(tmp_path):
    source,path,value=package(tmp_path)
    parts=tmp_path/'parts';result=backup.split_archive(path,parts,part_bytes=53)
    assert result['parts']>1
    readback=tmp_path/'new-backup.zip'
    checked=backup.assemble(parts/'parts-index.json',parts,readback)
    assert checked['reassembled_sha256_verified']
    assert readback.read_bytes()==source.read_bytes()
    assert backup.inspect_archive(readback)['archive_sha256']==value['archive_sha256']
    with pytest.raises(FileExistsError):backup.assemble(parts/'parts-index.json',parts,readback)


def test_corrupt_part_never_publishes_readback(tmp_path):
    _,path,_=package(tmp_path)
    parts=tmp_path/'parts';backup.split_archive(path,parts,part_bytes=53)
    index=json.loads((parts/'parts-index.json').read_text())
    (parts/index['parts'][0]['name']).write_bytes(b'corrupt')
    target=tmp_path/'invalid.zip'
    with pytest.raises(ValueError,match='part size or SHA'):
        backup.assemble(parts/'parts-index.json',parts,target)
    assert not target.exists()


def test_materialize_consumes_private_manifest_without_url_in_receipt(tmp_path,monkeypatch):
    content=b'connector bytes';target=tmp_path/'readback.zip';transfer=tmp_path/'secret.json'
    value={'download_url':'https://test.oaiusercontent.com/raw?sig=private-secret','destination':str(target),'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}
    transfer.write_text(json.dumps(value))
    monkeypatch.setattr(backup,'urlopen',lambda *args,**kwargs:io.BytesIO(content))
    result=backup.materialize(transfer)
    assert target.read_bytes()==content and not transfer.exists()
    assert 'private-secret' not in json.dumps(result)


def test_materialize_failed_digest_removes_secret_and_partial(tmp_path,monkeypatch):
    transfer=tmp_path/'secret.json';target=tmp_path/'failed.zip'
    transfer.write_text(json.dumps({'download_url':'https://test.oaiusercontent.com/raw?sig=private','destination':str(target),'bytes':3,'sha256':'0'*64}))
    monkeypatch.setattr(backup,'urlopen',lambda *args,**kwargs:io.BytesIO(b'bad'))
    with pytest.raises(ValueError,match='SHA differs'):
        backup.materialize(transfer)
    assert not transfer.exists() and not target.exists()
    assert not list(tmp_path.glob('.readback-*'))


def test_location_must_match_grounded_external_id(tmp_path):
    source,path,_=package(tmp_path)
    with pytest.raises(ValueError,match='location differs'):
        backup.verify_external(path,source,file_id='one',location='https://drive.google.com/file/d/two/view',folder_id='folder')
