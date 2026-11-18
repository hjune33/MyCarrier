"""Synthetic pinned-metadata protection tests; no research image/Test I/O."""
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from carrier_service import protection as mod


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def row(label,name):
    return {'source_label':label,'sha256':sha('raw-'+name),'pixel_sha256':sha('pixel-'+name)}


@pytest.fixture
def metadata(tmp_path,monkeypatch):
    protocol={'reserved_source_labels':['C02','C09','C10'],
        'reserved_leakage_groups':['reserved-group'],
        'leakage_groups':{'C02':'legacy-group','C22':'legacy-group','C09':'physical9',
                         'C10':'physical10','C300':'test-group','C301':'test-group',
                         'C777':'reserved-group','C01':'train-group','C555':'other-group'},
        'reserved_raw_sha256':[sha('explicit-reserved-raw')],
        'reserved_pixel_sha256':[sha('explicit-reserved-pixels')]}
    inventory_rows=[row('C02','old-test-original'),row('C02','old-test-extra'),
                    row('C22','old-test-source-linked'),row('C09','physical9'),
                    row('C10','physical10'),row('C300','test-original'),
                    row('C301','test-source-linked'),row('C777','reserved-group-linked'),
                    row('C01','train-allowed'),row('C555','other-allowed')]
    test_rows=[{'source_label':'C300','raw_sha256':sha('canonical-test-raw'),
                'pixel_sha256':sha('canonical-test-pixel')}]
    def rows_for(partition):
        assert partition=='test'
        return copy.deepcopy(test_rows)
    dataset=SimpleNamespace(protocol=protocol,rows_for=rows_for)
    calls=[]
    def load(bundle,source,**kwargs):
        calls.append({'bundle':bundle,'source':source,**kwargs})
        return dataset
    monkeypatch.setattr(mod,'load_v2_dataset',load)
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=['source_label','sha256','pixel_sha256'],lineterminator='\n')
    writer.writeheader();writer.writerows(inventory_rows)
    # BOM is intentional: without utf-8-sig, source_label would not match.
    content=('\ufeff'+stream.getvalue()).encode('utf-8')
    inventory=tmp_path/'audits/2026-11-18/media-v1/inventory.csv'
    inventory.parent.mkdir(parents=True);inventory.write_bytes(content)
    digest=hashlib.sha256(content).hexdigest()
    lock_path=tmp_path/'audits/2026-11-18/v2-finalization/dataset-lock.json'
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text(json.dumps({'external_files':{
        'audits/2026-11-18/media-v1/inventory.csv':digest}}))
    monkeypatch.setattr(mod,'LOCK',hashlib.sha256(lock_path.read_bytes()).hexdigest())
    return SimpleNamespace(root=tmp_path,protocol=protocol,inventory_rows=inventory_rows,
        test_rows=test_rows,inventory=inventory,lock=lock_path,digest=digest,calls=calls)


def test_known_reservations_and_full_test_source_closure_are_blocked(metadata,monkeypatch):
    # The dataset source folder deliberately does not exist. No image loader
    # may be needed for this metadata policy.
    from PIL import Image
    monkeypatch.setattr(Image,'open',lambda *a,**k:pytest.fail('Image reads are prohibited'))
    policy=mod.ProtectedImagePolicy.load(metadata.root)
    protected_labels={'C02','C22','C09','C10','C300','C301','C777'}
    for record in metadata.inventory_rows:
        expected=record['source_label'] in protected_labels
        assert (record['sha256'] in policy.forbidden_raw_sha256)==expected
        assert (record['pixel_sha256'] in policy.forbidden_pixel_sha256)==expected
    assert sha('explicit-reserved-raw') in policy.forbidden_raw_sha256
    assert sha('explicit-reserved-pixels') in policy.forbidden_pixel_sha256
    # Canonical locked Test hashes are protected even if an inventory row was
    # recorded under another original-byte identity.
    assert metadata.test_rows[0]['raw_sha256'] in policy.forbidden_raw_sha256
    assert metadata.test_rows[0]['pixel_sha256'] in policy.forbidden_pixel_sha256
    assert len(policy.forbidden_raw_sha256)==10
    assert len(policy.forbidden_pixel_sha256)==10


def test_loader_is_called_with_trusted_lock_and_images_disabled(metadata):
    mod.ProtectedImagePolicy.load(metadata.root)
    assert len(metadata.calls)==1
    call=metadata.calls[0]
    assert call['expected_lock_sha256']==mod.LOCK
    assert call['repository_root']==metadata.root.resolve()
    assert call['verify_images'] is False
    assert call['bundle']==metadata.root/'audits/2026-11-18/v2-finalization'
    assert call['source']==metadata.root/'datasets/phase7-v2-source'


def test_summary_reports_scope_and_unmapped_physical_limit(metadata):
    result=mod.ProtectedImagePolicy.load(metadata.root)
    assert result.summary['dataset_lock_sha256']==mod.LOCK
    assert result.summary['source_metadata_sha256']==metadata.digest
    assert result.summary['protected_raw_hashes']==len(result.forbidden_raw_sha256)
    assert result.summary['protected_pixel_hashes']==len(result.forbidden_pixel_sha256)
    assert result.summary['metadata_only_no_image_reads'] is True
    assert result.summary['physical_reservations']==5
    assert result.summary['unmapped_physical_slots']==3
    assert 'not automatically proven excluded' in result.summary['limitation']
    json.dumps(result.summary,allow_nan=False)


@pytest.mark.parametrize('tamper',['append','replace','missing_inventory','wrong_pin'])
def test_inventory_tampering_or_missing_metadata_fails_closed(metadata,tamper):
    if tamper=='append':
        metadata.inventory.write_bytes(metadata.inventory.read_bytes()+b'C02,changed,changed\n')
    elif tamper=='replace':
        metadata.inventory.write_bytes(metadata.inventory.read_bytes().replace(b'C02',b'C01'))
    elif tamper=='missing_inventory':metadata.inventory.unlink()
    else:
        value=json.loads(metadata.lock.read_text())
        value['external_files']['audits/2026-11-18/media-v1/inventory.csv']='0'*64
        metadata.lock.write_text(json.dumps(value))
    with pytest.raises((ValueError,FileNotFoundError)):
        mod.ProtectedImagePolicy.load(metadata.root)


def test_loader_rejection_is_propagated_without_empty_fallback(metadata,monkeypatch):
    def reject(*args,**kwargs):raise ValueError('Synthetic invalid v2 lock')
    monkeypatch.setattr(mod,'load_v2_dataset',reject)
    with pytest.raises(ValueError,match='invalid v2 lock'):
        mod.ProtectedImagePolicy.load(metadata.root)


def test_missing_pin_or_protection_inputs_do_not_create_allow_all_policy(metadata):
    metadata.lock.write_text('{"external_files":{}}')
    with pytest.raises(ValueError,match='Protection lock changed'):mod.ProtectedImagePolicy.load(metadata.root)
    metadata.lock.write_text(json.dumps({'external_files':{
        'audits/2026-11-18/media-v1/inventory.csv':metadata.digest}}))
    metadata.protocol['reserved_source_labels']=[]
    metadata.protocol['reserved_leakage_groups']=[]
    metadata.protocol['reserved_raw_sha256']=[]
    metadata.protocol['reserved_pixel_sha256']=[]
    metadata.test_rows.clear()
    with pytest.raises(ValueError,match='Missing known'):
        mod.ProtectedImagePolicy.load(metadata.root)


def test_lock_change_between_loader_verification_and_inventory_use_fails_closed(metadata):
    metadata.lock.write_bytes(metadata.lock.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='Protection lock changed'):
        mod.ProtectedImagePolicy.load(metadata.root)


def test_invalid_explicit_reserved_hash_is_not_silently_accepted(metadata):
    metadata.protocol['reserved_raw_sha256']=['invalid']
    with pytest.raises(ValueError,match='Invalid protection digest'):
        mod.ProtectedImagePolicy.load(metadata.root)


def test_constructor_freezes_digest_collections_and_deduplicates_inputs():
    raw=[sha('one'),sha('one')];pixels={sha('pixels')}
    policy=mod.ProtectedImagePolicy(raw,pixels)
    raw.append(sha('later'));pixels.add(sha('later-pixels'))
    assert policy.forbidden_raw_sha256==frozenset({sha('one')})
    assert policy.forbidden_pixel_sha256==frozenset({sha('pixels')})
    assert isinstance(policy.forbidden_raw_sha256,frozenset)
    assert isinstance(policy.forbidden_pixel_sha256,frozenset)


@pytest.mark.parametrize('value',['','a'*63,'A'*64,'g'*64,None,True,1])
@pytest.mark.parametrize('which',['raw','pixel'])
def test_invalid_constructor_digests_fail_closed(value,which):
    raw=[value] if which=='raw' else [sha('valid-raw')]
    pixels=[value] if which=='pixel' else [sha('valid-pixel')]
    with pytest.raises(ValueError,match='Invalid protection digest'):
        mod.ProtectedImagePolicy(raw,pixels)
