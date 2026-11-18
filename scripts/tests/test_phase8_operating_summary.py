"""Saved-analysis aggregation and matched-cohort safety on synthetic counts."""
import copy
import csv
import importlib.util
import itertools
import json
from pathlib import Path
import sys

import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'phase8_operating_summary.py'
spec=importlib.util.spec_from_file_location('phase8_operating_summary',SCRIPT)
mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)


def read_csv(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def counts(known,tp,wrong,ua):
    fp=wrong+ua;fn=known-tp
    return dict(tp=tp,fp=fp,fn=fn,tn=60-ua,known_correct_accepted=tp,known_misidentified=wrong,
                known_rejected=known-tp-wrong,unknown_accepted=ua,unknown_rejected=60-ua,
                known_query_count=known,unknown_query_count=60,query_count=known+60,
                precision=tp/(tp+fp),recall=tp/known,f1=2*tp/(2*tp+fp+fn),fpir=ua/60,fnir=fn/known)


@pytest.fixture
def analysis(tmp_path):
    folder=tmp_path/'analysis';folder.mkdir()
    entries=[dict(name=f'{family}-seed{seed}',family=family,seed=seed) for family,seed in itertools.product(mod.FAMILIES,mod.SEEDS)]
    (folder/'analysis-input-manifest.json').write_text(json.dumps({'dataset_lock_sha256':mod.LOCK,'manifest':{'models':entries}}))
    (folder/'analysis-context.json').write_text(json.dumps({'dataset_lock_sha256':mod.LOCK,'test_used':False,'original_media_reads':0,'model_inference_calls':0}))
    overlays={}
    for mode in mod.MODES:
        known=158 if mode=='locked_single' else 94;gallery=128 if mode=='reduced_mean2' else 64
        overlays[mode]={'mode':mode,'locked_roles_modified':False,'enrollment_selection_uses_scores':False,
                        'cohort_id':'original' if mode=='locked_single' else 'matched',
                        'gallery_indices':list(range(gallery)),
                        'query_indices':list(range(64 if mode=='locked_single' else 128,282)),
                        'counts':{'gallery_identities':64,'gallery_images':gallery,'known_queries':known,'unknown_queries':60,'queries':known+60}}
    (folder/'gallery-overlays.json').write_text(json.dumps(overlays))
    models=[];dev=[];oof=[]
    for entry,mode in itertools.product(entries,mod.MODES):
        known=158 if mode=='locked_single' else 94;cohort=overlays[mode]['cohort_id']
        common={'model':entry['name'],'family':entry['family'],'seed':entry['seed'],'gallery_protocol':mode,'cohort_id':cohort}
        models.append({**common,'known_query_count':known,'unknown_query_count':60,'gallery_identity_count':64,'top1':.8,'mAP':.9})
        for method,limit in itertools.product(mod.METHODS,mod.LIMITS):
            family_index=mod.FAMILIES.index(entry['family']);seed_index=mod.SEEDS.index(entry['seed']);cap=3 if limit==.05 else 6
            tp=known//2+family_index+seed_index*2+(10 if mode=='reduced_mean2' else 0)
            devtp=tp+(2 if method=='score_and_margin' else 0)
            ooftp=tp-(3 if method=='score_and_margin' else 0)
            ua=cap+(seed_index-1)+(2 if method=='score_and_margin' else 0)+(1 if mode=='reduced_mean2' else 0)
            dev.append({**common,'method':method,'fpir_limit':limit,'maximum_unknown_accept_count':cap,**counts(known,devtp,2,cap-seed_index%2)})
            oof.append({**common,'method':method,'calibration_fpir_limit':limit,'deployment_single_threshold':False,**counts(known,ooftp,2,ua)})
    write_csv(folder/'model-comparison.csv',models)
    write_csv(folder/'constrained-operating-points.csv',dev)
    write_csv(folder/'oof-operating-points.csv',oof)
    return folder


def test_complete_nine_model_summary_is_paired_and_uses_sample_sd(analysis):
    rows,_=mod.validate_sources(analysis)
    grouped,margin,gallery=mod.summarize_rows(rows)
    assert (len(grouped),len(margin),len(gallery))==(72,36,24)
    value=next(r for r in margin if r['population']=='query_oof' and r['family']=='last2' and r['gallery_protocol']=='locked_single' and r['fpir_limit']==.05)
    assert value['margin_constraint_met_seeds']==0
    assert value['score_constraint_met_seeds']==2
    assert value['margin_fnir_improved_seeds']==0
    assert value['delta_fnir_margin_minus_score_mean']==pytest.approx(3/158)
    assert value['delta_fpir_margin_minus_score_mean']==pytest.approx(2/60)
    paired=next(r for r in gallery if r['population']=='query_oof' and r['family']=='last2' and r['method']=='score_only' and r['fpir_limit']==.05)
    assert paired['known_queries']==94 and paired['identical_reduced_query_cohort'] is True
    assert paired['fnir_improved_seeds']==3
    assert paired['delta_fnir_mean2_minus_single_mean']==pytest.approx(-10/94)
    assert paired['delta_fpir_mean2_minus_single_mean']==pytest.approx(1/60)
    assert mod.describe([.1,.2,.3])['sample_sd']==pytest.approx(.1)


def test_partial_nine_model_manifest_refused(analysis):
    path=analysis/'analysis-input-manifest.json';value=json.loads(path.read_text());value['manifest']['models'].pop();path.write_text(json.dumps(value))
    with pytest.raises(ValueError):mod.validate_sources(analysis)


def test_missing_or_duplicate_operating_seed_refused(analysis):
    path=analysis/'constrained-operating-points.csv';rows=read_csv(path)
    write_csv(path,rows[:-1])
    with pytest.raises(ValueError):mod.validate_sources(analysis)
    write_csv(path,rows+[rows[0]])
    with pytest.raises(ValueError):mod.validate_sources(analysis)


def test_missing_rank_row_refused(analysis):
    path=analysis/'model-comparison.csv';rows=read_csv(path);write_csv(path,rows[:-1])
    with pytest.raises(ValueError):mod.validate_sources(analysis)


def test_gallery_cohort_changes_and_full_query_substitution_refused(analysis):
    path=analysis/'gallery-overlays.json';value=json.loads(path.read_text())
    value['reduced_mean2']['query_indices'][-1]=127
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):mod.validate_sources(analysis)


def test_cross_cohort_operating_row_refused(analysis):
    path=analysis/'constrained-operating-points.csv';rows=read_csv(path);rows[0]['cohort_id']='wrong';write_csv(path,rows)
    with pytest.raises(ValueError):mod.validate_sources(analysis)


def test_manually_corrupted_event_metrics_refused(analysis):
    path=analysis/'oof-operating-points.csv';rows=read_csv(path);rows[0]['f1']='.99';write_csv(path,rows)
    with pytest.raises(ValueError):mod.validate_sources(analysis)


def test_oof_fpir_may_exceed_cap_but_development_cannot(analysis):
    rows,_=mod.validate_sources(analysis)
    assert any(not r['constraint_met'] for r in rows['query_oof'].values())
    path=analysis/'constrained-operating-points.csv';values=read_csv(path)
    values[0].update(counts(158,79,2,4));write_csv(path,values)
    with pytest.raises(ValueError):mod.validate_sources(analysis)


def test_protected_data_use_marker_refused(analysis):
    path=analysis/'analysis-context.json';value=json.loads(path.read_text());value['test_used']=True;path.write_text(json.dumps(value))
    with pytest.raises(ValueError):mod.validate_sources(analysis)


def test_gallery_delta_cannot_be_replaced_with_original158_cohort(analysis):
    rows,_=mod.validate_sources(analysis)
    row=rows['development']['head_only',42,'reduced_single','score_only',.05]
    row['known_query_count']=158
    with pytest.raises(ValueError):mod.summarize_rows(rows)


def test_run_creates_csv_figures_and_caveats_without_input_modification(analysis,tmp_path,monkeypatch):
    monkeypatch.setenv('MPLCONFIGDIR',str(tmp_path/'mpl'))
    before={p.name:p.read_bytes() for p in analysis.iterdir()}
    output=tmp_path/'summary'
    result=mod.run(analysis,output)
    assert result['complete_models']==9 and result['test_used'] is False
    for stem in ('main-margin-dev-vs-oof','matched-gallery-deltas'):
        assert (output/(stem+'.png')).read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
        assert '<svg' in (output/(stem+'.svg')).read_text()
    report=json.loads((output/'interpretation.json').read_text())
    assert report['OOF_is_independent_model_evaluation'] is False
    assert report['same_calibration_fpir_cap_does_not_mean_equal_observed_fpir'] is True
    assert report['matched_gallery_query_cohort']['known']==94
    assert report['source_image_reads']==0 and report['model_inference_calls']==0
    assert {p.name:p.read_bytes() for p in analysis.iterdir()}==before
    with pytest.raises(FileExistsError):mod.run(analysis,output)


@pytest.mark.parametrize('values',[[.1,.2],[.1,.2,.3,.4],[.1,float('nan'),.3]])
def test_mean_requires_exactly_three_finite_seeds(values):
    with pytest.raises(ValueError):mod.describe(values)
