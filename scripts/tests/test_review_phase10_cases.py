"""Synthetic deterministic post-hoc selection; no real media/model calls."""
import copy
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'review_phase10_cases.py'
spec = importlib.util.spec_from_file_location('review_phase10_cases', SCRIPT)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)


def record(index, label, mode, known=True, correct=True, a5=True, a10=True):
    return {'gallery_protocol': mode, 'query_row_index': str(index), 'source_label': label,
            'relative_path': f'{label}/{index}.png', 'role': 'query_known' if known else 'query_unknown',
            'cohort_id': 'fixed', 'is_known': str(known), 'top1_correct': str(correct),
            'accepted_target5': str(a5), 'accepted_target10': str(a10)}


def example():
    states = [(1,'U1',False,False,True,True,False,True,True),
              (2,'U2',False,False,True,True,False,True,True),
              (3,'U3',False,False,False,True,False,False,False),
              (4,'K1',True,True,False,False,True,True,True),
              (5,'K2',True,False,True,True,True,True,True),
              (6,'K3',True,True,False,False,True,False,True),
              (7,'L1',True,True,True,True,True,False,True),
              (8,'L2',True,True,True,True,True,False,False),
              (9,'M1',True,False,True,True,False,True,True)]
    rows=[]
    for i,label,k,lc,l5,l10,rc,r5,r10 in states:
        rows += [record(i,label,'reduced_single',k,lc,l5,l10),
                 record(i,label,'reduced_mean2',k,rc,r5,r10)]
    return rows


def test_selection_quotas_lexical_order_and_no_duplicate_query():
    rows=example(); before=copy.deepcopy(rows)
    selected,strata=mod.select_cases(list(reversed(rows)))
    assert rows==before and len(selected)==9
    assert len({r['query_row_index'] for r in selected})==9
    assert [r['mean2']['source_label'] for r in selected[:3]]==['U1','U2','U3']
    assert [r['category'] for r in selected][-1]=='persistent_known_misidentification_5'
    assert sum(len(r['selected_queries']) for r in strata)==9


def test_first_lexical_distinct_id_examples_not_highest_score():
    rows=example()
    rows += [record(10,'K0','reduced_single',a5=False,a10=False),
             record(10,'K0','reduced_mean2')]
    selected,_=mod.select_cases(rows)
    chosen=[r['mean2']['source_label'] for r in selected if r['category']=='known_rescued_5']
    assert chosen==['K0','K1']


@pytest.mark.parametrize('bad',['duplicate','missing','cohort','identity'])
def test_malformed_or_unmatched_saved_predictions_refused(bad):
    rows=example()
    if bad=='duplicate':rows.append(dict(rows[0]))
    elif bad=='missing':rows.pop()
    elif bad=='cohort':rows[1]['cohort_id']='other'
    else:rows[1]['source_label']='other'
    with pytest.raises(ValueError):mod.select_cases(rows)


@pytest.mark.parametrize('bad',['truthy','',None,1,0])
def test_noncanonical_saved_boolean_refused(bad):
    with pytest.raises(ValueError):mod._bool(bad)
