"""Model boundary tests with fake serialized runtime; no MPS/Test execution."""
import concurrent.futures
from contextlib import nullcontext
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from carrier_service import model as mod


class Tensor:
    def __init__(self,value):self.value=np.asarray(value,dtype=np.float32)
    def to(self,device):assert device=='mps';return self
    def __getitem__(self,index):return Tensor(self.value[index])
    def detach(self):return self
    def cpu(self):return self
    def numpy(self):return self.value


class FakeModel:
    def __init__(self):
        self.active=0;self.maximum_active=0;self.calls=0;self.changed=False
        self.parameter=SimpleNamespace(requires_grad=False,grad=None)
    def parameters(self):return [self.parameter]
    def modules(self):return [SimpleNamespace(training=False)]
    def __call__(self,tensor):
        self.active+=1;self.maximum_active=max(self.maximum_active,self.active)
        try:
            self.calls+=1;time.sleep(.008)
            return Tensor(np.ones((1,128),dtype=np.float32))
        finally:self.active-=1


def config():
    return {'preprocessing':{'mean':[.485,.456,.406],'augmentation':False},
            'versions':{'numpy':'synthetic'}}


def runtime():
    model=FakeModel()
    def normalize(tensor,dim):
        value=tensor.value
        return Tensor(value/np.linalg.norm(value,axis=dim,keepdims=True))
    torch=SimpleNamespace(mps=SimpleNamespace(synchronize=lambda:None),
        inference_mode=nullcontext,nn=SimpleNamespace(functional=SimpleNamespace(normalize=normalize)))
    return {'torch':torch,'model':model,
            'processor':lambda images,return_tensors:{'pixel_values':Tensor(np.zeros((1,3,224,224)))},
            'state_digest':lambda model:('b' if model.changed else 'a')*64,
            'memory':lambda device:{'process_peak_rss_bytes':1024,'mps_driver_bytes':1024},
            'swap_bytes':lambda:0,'start_swap':0}


@pytest.fixture
def embedder(monkeypatch):
    rt=runtime()
    monkeypatch.setattr(mod,'verify_artifacts',lambda root:config())
    monkeypatch.setattr(mod,'_restore_runtime',lambda root,pins:rt)
    return mod.FixedLast2Embedder()


def test_embedding_is_normalized_float32_and_has_explicit_timing_fields(embedder):
    with Image.new('RGB',(64,48)) as image:
        result=embedder.embed(image)
    assert result.vector.shape==(128,) and result.vector.dtype==np.float32
    assert np.linalg.norm(result.vector)==pytest.approx(1.)
    assert set(result.timings_ms)=={'queue_wait_ms','preprocessing_ms','inference_ms','total_ms'}
    assert all(value>=0 for value in result.timings_ms.values())
    assert embedder._runtime['model'].calls==1


def test_concurrent_requests_are_serialized(embedder):
    with Image.new('RGB',(64,48)) as image:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results=list(pool.map(lambda _:embedder.embed(image),range(12)))
    assert len(results)==12
    assert embedder._runtime['model'].calls==12
    assert embedder._runtime['model'].maximum_active==1


def test_busy_queue_timeout_does_not_infer(embedder):
    embedder._lock_timeout=.001
    embedder._lock.acquire()
    try:
        with Image.new('RGB',(64,48)) as image:
            with pytest.raises(mod.ModelBusyError):embedder.embed(image)
    finally:embedder._lock.release()
    assert embedder._runtime['model'].calls==0


def test_resource_limits_and_missing_measurement_block_before_inference(embedder):
    for snapshot,swap in [({'mps_driver_bytes':11*1024**3},0),({'mps_driver_bytes':1},2*1024**3),
                           ({'mps_driver_bytes':1},None)]:
        embedder._runtime['memory']=lambda device,snapshot=snapshot:snapshot
        embedder._runtime['swap_bytes']=lambda swap=swap:swap
        with Image.new('RGB',(64,48)) as image:
            with pytest.raises(mod.ModelResourceError):embedder.embed(image)
    assert embedder._runtime['model'].calls==0
    assert not embedder._lock.locked()


def test_model_freeze_and_state_fingerprint_checked(embedder):
    embedder._runtime['model'].parameter.requires_grad=True
    with Image.new('RGB',(64,48)) as image:
        with pytest.raises(mod.ModelUnavailableError):embedder.embed(image)
    embedder._runtime['model'].parameter.requires_grad=False
    assert embedder.verify_unchanged()['model_state_unchanged'] is True
    embedder._runtime['model'].changed=True
    with pytest.raises(mod.ModelUnavailableError):embedder.verify_unchanged()


def test_metadata_contains_model_identity_without_paths_or_probabilities(embedder):
    metadata=embedder.metadata
    assert metadata['checkpoint_sha256']==mod.CHECKPOINT_SHA256
    assert metadata['embedding_dimension']==128 and metadata['batch_size']==1
    assert metadata['device']=='mps' and metadata['cpu_fallback'] is False
    metadata['preprocessing']['mean'][0]=0
    assert embedder.metadata['preprocessing']['mean'][0]==.485
    assert 'probability' not in metadata
    assert not any(str(mod.ROOT) in str(value) for value in metadata.values())


def test_bad_model_output_and_processor_errors_release_queue(embedder):
    embedder._runtime['processor']=lambda *args,**kwargs:(_ for _ in ()).throw(ValueError('bad processor'))
    with Image.new('RGB',(64,48)) as image:
        with pytest.raises(ValueError,match='bad processor'):embedder.embed(image)
    assert not embedder._lock.locked()


@pytest.mark.parametrize('image',[None,Image.new('RGBA',(64,48)),Image.new('RGB',(1,1))])
def test_embed_requires_bounded_rgb_images(embedder,image):
    try:
        with pytest.raises(ValueError):embedder.embed(image)
    finally:
        if image is not None:image.close()


def test_prototype_is_mean_of_unit_vectors_not_raw_magnitudes():
    values=np.zeros((2,128));values[0,0]=100;values[1,1]=1
    result=mod.prototype_from_embeddings(values)
    np.testing.assert_allclose(result[:2],np.sqrt(.5),rtol=1e-7)
    assert result.dtype==np.float32 and np.linalg.norm(result)==pytest.approx(1.)


@pytest.mark.parametrize('kind',['count','shape','nan','zero','opposite','complex'])
def test_bad_prototypes_rejected(kind):
    values=np.eye(2,128)
    if kind=='count':values=values[:1]
    elif kind=='shape':values=values[:,:2]
    elif kind=='nan':values[0,0]=np.nan
    elif kind=='zero':values[0]=0
    elif kind=='opposite':values[1]=-values[0]
    else:values=values.astype(complex)
    with pytest.raises(ValueError):mod.prototype_from_embeddings(values)


@pytest.mark.parametrize('argument',[{'lock_timeout_seconds':0},{'max_driver_gib':float('nan')},
                                    {'max_swap_growth_gib':True}])
def test_bad_resource_configuration_rejected(argument):
    with pytest.raises(ValueError):mod.FixedLast2Embedder(**argument)


def test_mps_missing_or_fallback_never_silently_uses_cpu(monkeypatch):
    fake=SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda:False)))
    monkeypatch.setitem(sys.modules,'torch',fake)
    with pytest.raises(mod.ModelUnavailableError,match='MPS is unavailable'):
        mod._restore_runtime(mod.ROOT,{})
    fake.backends.mps.is_available=lambda:True
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK','1')
    with pytest.raises(mod.ModelUnavailableError,match='fallback must be disabled'):
        mod._restore_runtime(mod.ROOT,{})


@pytest.mark.parametrize('watermark',['0','-1','nan','bad'])
def test_disabled_or_invalid_watermark_rejected(monkeypatch,watermark):
    fake=SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda:True)))
    monkeypatch.setitem(sys.modules,'torch',fake)
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK',raising=False)
    monkeypatch.setenv('PYTORCH_MPS_HIGH_WATERMARK_RATIO',watermark)
    with pytest.raises(mod.ModelUnavailableError,match='watermark'):
        mod._restore_runtime(mod.ROOT,{})


def test_sha_failure_does_not_load_model(tmp_path):
    path=tmp_path/'checkpoint.pt';path.write_bytes(b'synthetic fixture')
    mod._require_sha(path,hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(mod.ModelUnavailableError):mod._require_sha(path,'0'*64)
    alias=tmp_path/'alias.pt';alias.symlink_to(path)
    with pytest.raises(mod.ModelUnavailableError):mod._require_sha(alias,hashlib.sha256(path.read_bytes()).hexdigest())
