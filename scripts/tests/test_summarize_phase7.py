"""Independent Validation verification on synthetic vectors; no media/models."""
import copy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'summarize_phase7.py'
spec=importlib.util.spec_from_file_location('summarize_phase7',SCRIPT)
summary=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=summary
spec.loader.exec_module(summary)


def example():
    roles=['gallery','gallery','query_known','query_known','query_unknown','query_unknown']
    labels=['A','B','A','B','C','D']
    rows=[dict(relative_path=f'{label}/session01/{i}.png',source_label=label,
               partition='validation',role=role) for i,(label,role) in enumerate(zip(labels,roles))]
    vectors=np.array([[1,0],[0,1],[1,0],[1,0],[1,0],[-1,0]],dtype=np.float32)
    predictions=[dict(relative_path=rows[i]['relative_path'],true_id=rows[i]['source_label'],
                      predicted_id=pred,score=score,known=known,correct=correct)
                 for i,pred,score,known,correct in [(2,'A',1.,True,True),(3,'A',1.,True,False),
                                                  (4,'A',1.,False,False),(5,'B',0.,False,False)]]
    # Wrong known acceptance contributes to both FP and FN.
    metrics=dict(top1=.5,mAP=.75,threshold=.5,tp=1,fp=2,fn=1,tn=1,f1=.4,fpir=.5,fnir=.5)
    return rows,vectors,predictions,metrics


def test_independent_wrong_known_and_unknown_events():
    _,_,predictions,metrics=example()
    actual=summary.independent_counts([p['score'] for p in predictions],
                                      [p['correct'] for p in predictions],
                                      [p['known'] for p in predictions],.5)
    assert actual=={k:metrics[k] for k in actual}
    rejected=summary.independent_counts([1,1,1,0],[True,False,False,False],
                                       [True,True,False,False],1.00001)
    assert rejected==dict(tp=0,fp=0,fn=2,tn=2,f1=0.,fpir=0.,fnir=1.)


def test_vectors_bind_exact_rows_predictions_and_independent_map():
    rows,vectors,predictions,metrics=example()
    scores,correct,known=summary.verify_validation_vectors(rows,copy.deepcopy(rows),vectors,predictions,metrics)
    assert scores.tolist()==[1,1,1,0]
    assert correct.tolist()==[True,False,False,False]
    assert known.tolist()==[True,True,False,False]


@pytest.mark.parametrize('change',['order','test_partition','missing_gallery'])
def test_rejects_membership_drift(change):
    rows,vectors,predictions,metrics=example()
    actual=copy.deepcopy(rows)
    if change=='order':actual[0],actual[1]=actual[1],actual[0]
    elif change=='test_partition':actual[2]['partition']='test'
    else:actual[0]['role']='query_known'
    with pytest.raises(ValueError,match='canonical locked Validation'):
        summary.verify_validation_vectors(rows,actual,vectors,predictions,metrics)


@pytest.mark.parametrize('field,value',[('predicted_id','B'),('true_id','B'),('known',False),
                                       ('correct',False),('score',.8)])
def test_rejects_forged_prediction_metadata_or_score(field,value):
    rows,vectors,predictions,metrics=example()
    predictions[0][field]=value
    with pytest.raises(ValueError,match='Saved'):
        summary.verify_validation_vectors(rows,rows,vectors,predictions,metrics)


def test_rejects_saved_metric_mismatch():
    rows,vectors,predictions,metrics=example()
    with pytest.raises(ValueError,match='Independent mAP'):
        summary.verify_validation_vectors(rows,rows,vectors,predictions,{**metrics,'mAP':.8})
    with pytest.raises(ValueError,match='Independent saved metric'):
        summary.verify_validation_vectors(rows,rows,vectors,predictions,{**metrics,'fp':1})


def test_allows_small_score_rounding_after_full_vector_verification():
    rows,vectors,predictions,metrics=example()
    predictions[0]['score']+=1e-6
    summary.verify_validation_vectors(rows,rows,vectors,predictions,metrics)
