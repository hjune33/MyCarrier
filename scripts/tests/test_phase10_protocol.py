"""Synthetic metadata-only protocol tests; no model/image/feature execution."""
import copy
import hashlib
import importlib.util
from pathlib import Path
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'phase10_protocol.py'
spec = importlib.util.spec_from_file_location('phase10_protocol', SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def row(label, role, view, partition='test', group=None):
    return {'partition': partition, 'source_label': label, 'role': role,
            'relative_path': f'{label}/session01/{view}.png',
            'raw_sha256': hashlib.sha256(f'raw:{label}:{view}'.encode()).hexdigest(),
            'pixel_sha256': hashlib.sha256(f'pixel:{label}:{view}'.encode()).hexdigest(),
            'view_group': f'{label}:{view}', 'leakage_group': group or label}


def small_rows():
    return [row('A','gallery','g'),row('B','gallery','g'),
            row('A','query_known','q1'),row('A','query_known','q2'),row('A','query_known','q3'),
            row('B','query_known','q1'),
            row('C','query_unknown','q1'),row('D','query_unknown','q1')]


def full_rows():
    rows=[]
    for i in range(64):
        label=f'C{600+i}'
        rows.append(row(label,'gallery','g'))
        for j in range(3 if i<38 else 2):
            rows.append(row(label,'query_known',f'q{j}'))
    for i in range(17):
        for j in range(4 if i<8 else 3):
            rows.append(row(f'C{700+i}','query_unknown',f'q{j}'))
    assert len(rows)==289
    return rows


def data_protocol(rows):
    return {'leakage_groups': {r['source_label']:r['leakage_group'] for r in rows},
            'reserved_source_labels': sorted(set(mod.LEGACY_TEST_LABELS)|{'C09','C10'}),
            'reserved_leakage_groups':[], 'reserved_raw_sha256':[], 'reserved_pixel_sha256':[],
            'auxiliary_physical_instances_reserved':5, 'auxiliary_unmapped_reservation_slots':3,
            'preprocessing':{'version':'synthetic-test-only'}}


class FakeDataset:
    def __init__(self):
        self.rows=full_rows()+[row('X','train','x','train'),row('Y','gallery','y','validation')]
        self.protocol=data_protocol(self.rows)
        self.lock_sha256=mod.LOCK_SHA256

    def rows_for(self,partition):
        return [copy.deepcopy(r) for r in self.rows if r['partition']==partition]


def bindings():
    return {'checkpoint_sha256':mod.CHECKPOINT_SHA256,'config_sha256':mod.CONFIG_SHA256,
            'inference':{'device':'mps','batch_size':8,'automatic_fallback':False}}


def test_overlay_is_score_free_deterministic_matched_and_nonmutating():
    rows=small_rows(); before=copy.deepcopy(rows)
    p=mod.build_test_overlays(rows,fixed_counts=False)
    a,b=p['reduced_single'],p['reduced_mean2']
    assert rows==before
    assert a['query_indices']==b['query_indices']
    assert a['cohort_id']==b['cohort_id']!=p['locked_single']['cohort_id']
    assert a['counts']['gallery_images']==2 and b['counts']['gallery_images']==4
    assert a['counts']['known_queries']==2 and a['counts']['unknown_queries']==2
    for index in a['promoted_indices']:
        peers=[r for r in rows if r['source_label']==rows[index]['source_label'] and r['role']=='query_known']
        assert rows[index]['raw_sha256']==min(r['raw_sha256'] for r in peers)
    assert all(p[mode]['enrollment_selection_uses_scores'] is False for mode in mod.MODES)


def test_insufficient_id_retained_as_distractor_and_reason_recorded():
    p=mod.build_test_overlays(small_rows(),fixed_counts=False)
    for mode in ('reduced_single','reduced_mean2'):
        assert p[mode]['counts']['gallery_identities']==2
        exclusions=p[mode]['id_exclusion_reasons']
        assert len(exclusions)==1 and exclusions[0]['source_label']=='B'
        assert exclusions[0]['retained_as_gallery_identity'] is True
        assert exclusions[0]['excluded_from_known_query_metrics'] is True
        assert exclusions[0]['supplemented_images']==0


def test_promoted_view_group_removed_from_both_query_cohorts():
    rows=small_rows();p=mod.build_test_overlays(rows,fixed_counts=False)
    promote=next(i for i in p['reduced_mean2']['promoted_indices'] if rows[i]['source_label']=='A')
    peer=next(i for i,r in enumerate(rows) if r['source_label']=='A' and r['role']=='query_known' and i!=promote)
    rows[peer]['view_group']=rows[promote]['view_group']
    p=mod.build_test_overlays(rows,fixed_counts=False)
    for mode in ('reduced_single','reduced_mean2'):
        assert promote in p[mode]['excluded_query_indices'] and peer in p[mode]['excluded_query_indices']
        assert peer not in p[mode]['query_indices']


@pytest.mark.parametrize('bad',['partition','role','raw_duplicate','pixel_duplicate','path_duplicate','gallery_view','unknown_source','enrollment','missing_known'])
def test_bad_test_metadata_and_leakage_rejected(bad):
    rows=small_rows()
    if bad=='partition':rows[-1]['partition']='validation'
    elif bad=='role':rows[-1]['role']='train'
    elif bad=='raw_duplicate':rows[-1]['raw_sha256']=rows[0]['raw_sha256']
    elif bad=='pixel_duplicate':rows[-1]['pixel_sha256']=rows[0]['pixel_sha256']
    elif bad=='path_duplicate':rows[-1]['relative_path']=rows[0]['relative_path']
    elif bad=='gallery_view':rows[2]['view_group']=rows[0]['view_group']
    elif bad=='unknown_source':rows[-1]['leakage_group']=rows[0]['leakage_group']
    elif bad=='enrollment':rows[-1]['source_label']='A'
    else:rows=[r for r in rows if not(r['source_label']=='B' and r['role']=='query_known')]
    with pytest.raises(ValueError):mod.build_test_overlays(rows,fixed_counts=False)


def test_actual_count_gate_and_all_known_consumed_gate():
    with pytest.raises(ValueError,match='289'):mod.build_test_overlays(small_rows())
    rows=[row('A','gallery','g'),row('B','gallery','g'),row('A','query_known','q'),
          row('B','query_known','q'),row('C','query_unknown','q')]
    with pytest.raises(ValueError,match='No Known Query'):mod.build_test_overlays(rows,fixed_counts=False)
    p=mod.build_test_overlays(full_rows())
    assert p['reduced_mean2']['counts']['known_queries']==102
    assert p['reduced_mean2']['counts']['unknown_queries']==59
    assert p['reduced_mean2']['counts']['gallery_images']==128


def test_threshold_evidence_is_only_existing_validation_and_immutable():
    v=mod.validate_validation_thresholds()
    assert v['policy_file_sha256']==mod.VALIDATION_POLICY_SHA256
    assert v['test_threshold_adjustment_allowed'] is False
    p=mod.threshold_spec()
    assert p['reduced_mean2'][0]['score_threshold']==.7254211227258719
    assert p['reduced_single'][1]['score_threshold']==.6890006260622897
    assert p['locked_single']==p['reduced_single']
    assert all(v['margin_threshold']==0 and v['method']=='score_only' for values in p.values() for v in values)
    p['reduced_single'][0]['score_threshold']=0.
    assert mod.threshold_spec()['reduced_single'][0]['score_threshold']!=0


def test_tampered_validation_evidence_refused(tmp_path):
    path=tmp_path/'policy.json';path.write_text('{}')
    with pytest.raises(ValueError,match='policy SHA'):mod.validate_validation_thresholds(path)
    csvpath=tmp_path/'rows.csv';csvpath.write_text('changed')
    with pytest.raises(ValueError,match='CSV pin'):mod.validate_validation_thresholds(operating_path=csvpath)


@pytest.mark.parametrize('key',['source_label','relative_path','raw_sha256','pixel_sha256','view_group','leakage_group'])
def test_cross_partition_leakage_rejected(key):
    rows=small_rows()+[row('X','train','x','train'),row('Y','gallery','y','validation')]
    rows[-1][key]=rows[0][key]
    with pytest.raises(ValueError,match='leakage'):mod.audit_split_leakage(rows,data_protocol(rows))


def test_reservations_and_declared_graph_checked():
    d=FakeDataset();ok=mod.audit_split_leakage(d.rows,d.protocol)
    assert ok['physical_carriers_reserved']==5 and ok['unmapped_physical_reservation_slots']==3
    assert ok['all_five_physical_exclusion_proven'] is False
    assert ok['source_independence_globally_verified'] is False
    p=copy.deepcopy(d.protocol);p['reserved_source_labels'].remove('C09')
    with pytest.raises(ValueError,match='reservations'):mod.audit_split_leakage(d.rows,p)
    p=copy.deepcopy(d.protocol);p['reserved_raw_sha256']=[d.rows[0]['raw_sha256']]
    with pytest.raises(ValueError,match='Reserved'):mod.audit_split_leakage(d.rows,p)
    p=copy.deepcopy(d.protocol);p['leakage_groups'][d.rows[0]['source_label']]='undeclared'
    with pytest.raises(ValueError,match='undeclared'):mod.audit_split_leakage(d.rows,p)


def test_normative_protocol_binds_all_rows_and_nested_inference_settings():
    d=FakeDataset();p=mod.build_evaluation_protocol(d,bindings(),{'script.py':'a'*64})
    assert p['prepared_without_test_inference'] is True
    assert p['test_rows_sha256']==mod.json_digest(d.rows_for('test'))
    assert p['model']['artifacts']['inference']['batch_size']==8
    assert p['thresholds']==mod.threshold_spec()
    assert mod.validate_evaluation_protocol(p,d)['normative_conditions_verified']
    assert 'test_threshold_sweep' in p['prohibited']


@pytest.mark.parametrize('bad',['threshold','query','mode','preprocessing','extra','model','rows'])
def test_frozen_protocol_mutation_rejected(bad):
    d=FakeDataset();p=mod.build_evaluation_protocol(d,bindings(),{'script.py':'a'*64})
    if bad=='threshold':p['thresholds']['reduced_mean2'][0]['score_threshold']=.1
    elif bad=='query':p['gallery_protocols']['reduced_single']['query_indices'].reverse()
    elif bad=='mode':p['primary_modes'].reverse()
    elif bad=='preprocessing':p['preprocessing']={'changed':True}
    elif bad=='extra':p['refit_threshold_on_test']=True
    elif bad=='model':p['model_checkpoint_sha256']='b'*64
    else:p['test_rows'][0]['source_label']='changed'
    with pytest.raises(ValueError):mod.validate_evaluation_protocol(p,d)


@pytest.mark.parametrize('bad',['checkpoint','config','code','lock','nonfinite','physical','preprocessing'])
def test_missing_or_changed_model_dataset_runtime_binding_rejected(bad):
    d=FakeDataset();pins=bindings();code={'script.py':'a'*64}
    if bad=='checkpoint':pins['checkpoint_sha256']='b'*64
    elif bad=='config':pins['config_sha256']='b'*64
    elif bad=='code':code={}
    elif bad=='lock':d.lock_sha256='b'*64
    elif bad=='nonfinite':pins['inference']['batch_size']=float('nan')
    elif bad=='physical':d.protocol['auxiliary_unmapped_reservation_slots']=0
    else:pins['preprocessing']={'changed':True}
    with pytest.raises(ValueError):mod.build_evaluation_protocol(d,pins,code)
