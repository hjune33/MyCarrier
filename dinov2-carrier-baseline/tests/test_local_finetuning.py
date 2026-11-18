"""Local runner contract tests; synthetic arrays and images only."""
import json

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
import pytest
import torch

from head_training import ProjectionHead, sample_masks
from image_training import load_checkpoint, save_checkpoint
from local_finetuning import (allowed_rows, cover_batches, evaluate, initialize_head,
                              pixels, read_cache, relation_inputs)
from v2_data import sha256_file


def rows(partition='train', count=4):
    return [dict(source_label=f'C{label:02}',relative_path=f'C{label:02}/{i}.png',
                 partition=partition,role='train',view_group=f'{label}-{i//2}')
            for label in range(1,count+1) for i in range(5)]


def test_exhaustive_pk_sampler_distinct_views_and_determinism():
    data=rows()
    first=cover_batches(data,1,42,p=3)
    assert first==cover_batches(data,1,42,p=3)
    assert first!=cover_batches(data,2,42,p=3)
    assert {i for batch in first for i in batch}==set(range(len(data)))
    for batch in first:
        assert len(batch)==6 and len(set(batch))==6
        for a,b in zip(batch[::2],batch[1::2]):
            assert data[a]['source_label']==data[b]['source_label']
            assert data[a]['view_group']!=data[b]['view_group']
        assert len({data[i]['source_label'] for i in batch})==3


def test_sampler_and_allowlists_reject_test_validation():
    class Data:
        def rows_for(self,partition): return rows('test')
    with pytest.raises(ValueError,match='forbidden'): allowed_rows(Data(),'test')
    with pytest.raises(ValueError,match='leakage'): allowed_rows(Data(),'train')
    for partition in ('validation','test'):
        with pytest.raises(ValueError,match='Only Train'): cover_batches(rows(partition),1,42)
        with pytest.raises(ValueError,match='forbidden'): pixels(None,rows(partition='test'))


def test_uncertain_relationship_excludes_loss_denominator():
    class Data:
        def relation(self,a,b):
            return 'masked' if a!=b else 'positive'
    data=rows(count=2)
    indices,relations,_=relation_inputs(Data(),data)
    positive,negative,allowed=sample_masks(indices,relations,[r['view_group'] for r in data])
    assert positive.any() and not negative.any()
    assert not allowed[:5,5:].any()
    with pytest.raises(ValueError,match='Non-Train'): relation_inputs(Data(),rows('test'))


def test_partial_decode_failure_closes_previously_loaded_image():
    first=Image.new('RGB',(4,4))
    class Data:
        count=0
        def read(self,row):
            self.count+=1
            if self.count==2: raise ValueError('decode failed')
            return first
    with pytest.raises(ValueError,match='decode failed'): pixels(Data(),rows()[:2])
    with pytest.raises(ValueError): first.getpixel((0,0))


def test_validation_metrics_and_test_calibration_rejection():
    data=[dict(partition='validation',role=role,source_label=label,relative_path=str(i))
          for i,(role,label) in enumerate([('gallery','A'),('gallery','B'),('query_known','A'),
                                          ('query_known','B'),('query_unknown','X')])]
    vectors=np.array([[1,0],[0,1],[1,0],[0,1],[-1,0]],dtype=np.float32)
    metrics,sweep,predictions=evaluate(data,vectors)
    assert metrics['top1']==metrics['mAP']==metrics['f1']==1
    assert metrics['fpir']==metrics['fnir']==0
    assert len(predictions)==3 and len(sweep)>1
    with pytest.raises(ValueError,match='Validation'):
        evaluate([{**r,'partition':'test'} for r in data],vectors)


def test_cached_head_checkpoint_and_initialization_contract(tmp_path):
    head=ProjectionHead(input_dim=768,output_dim=128)
    optimizer=torch.optim.AdamW(head.parameters())
    x=torch.nn.functional.normalize(torch.randn(4,768),dim=1)
    head(x)[:,0].sum().backward(); optimizer.step()
    pins={key: {'k':'v'} for key in ('model','preprocessing','versions')}
    pins.update(mode='head_only',lock_sha256='a'*64,seed=42)
    path=tmp_path/'head.pt'
    save_checkpoint(path,head,optimizer,1,pins)
    restored=ProjectionHead()
    assert initialize_head(path,restored,pins)==sha256_file(path)
    torch.testing.assert_close(head(x),restored(x),rtol=0,atol=0)
    with pytest.raises(ValueError,match='provenance'):
        initialize_head(path,restored,{**pins,'seed':43})


def test_cache_binds_rows_code_hashes_and_tensor_values(tmp_path):
    train,val=rows()[:2],rows('validation')[:1]
    pins={key:'bound' for key in ('lock_sha256','model','versions','preprocessing','code_sha256')}
    matrix=np.zeros((3,768),dtype=np.float32); matrix[:,0]=1
    np.savez(tmp_path/'embeddings.npz',train=matrix[:2],validation=matrix[2:])
    binding={'pins':pins,'rows':train+val,'npz_sha256':sha256_file(tmp_path/'embeddings.npz')}
    (tmp_path/'cache-binding.json').write_text(json.dumps(binding))
    features,validation=read_cache(tmp_path,train,val,pins)
    assert features.shape==(2,768) and validation.shape==(1,768)
    with pytest.raises(ValueError,match='provenance'):
        read_cache(tmp_path,train,val,{**pins,'code_sha256':'changed'})
    np.savez(tmp_path/'embeddings.npz',train=matrix[:2]*0,validation=matrix[2:])
    binding['npz_sha256']=sha256_file(tmp_path/'embeddings.npz')
    (tmp_path/'cache-binding.json').write_text(json.dumps(binding))
    with pytest.raises(ValueError,match='normalized CLS'):
        read_cache(tmp_path,train,val,pins)
