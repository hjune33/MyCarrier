"""Detector adapter checks with fake tensors/devices; no model/GPU inference."""
from contextlib import nullcontext
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carrier_service import detector as mod
from carrier_service.model import ModelUnavailableError, ModelResourceError
from carrier_service.images import ImageValidationError


class Tensor:
    def __init__(self, value): self.value = np.asarray(value)
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value


class Detector:
    def __init__(self):
        self.parameter = SimpleNamespace(device=SimpleNamespace(type='mps'), requires_grad=False)
        self.model = SimpleNamespace(parameters=lambda: [self.parameter], training=False)
        self.calls = []
        self.predictions = [SimpleNamespace(boxes=SimpleNamespace(
            xyxy=Tensor([[1, 2, 63, 62], [0, 0, 20, 20], [0, 0, 99, 99]]),
            conf=Tensor([.8, .9, .9]), cls=Tensor([28, 0, 28])))]
    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return self.predictions


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    path = tmp_path/mod.DETECTOR_RELATIVE_PATH; path.parent.mkdir(parents=True)
    path.write_bytes(b'synthetic detector weight fixture')
    monkeypatch.setattr(mod, 'DETECTOR_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(mod.importlib.metadata, 'version', lambda name: mod._VERSIONS[name])
    detector = Detector()
    torch = SimpleNamespace(mps=SimpleNamespace(synchronize=lambda: None), inference_mode=nullcontext)
    monkeypatch.setattr(mod.YoloDetector, '_load', lambda self: {'detector': detector, 'torch': torch})
    return mod.YoloDetector(tmp_path), detector, path


def test_no_download_for_missing_changed_or_symlink_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(mod.YoloDetector, '_load', lambda self: pytest.fail('must verify weights first'))
    with pytest.raises(ModelUnavailableError, match='missing or changed'): mod.YoloDetector(tmp_path)
    path = tmp_path/mod.DETECTOR_RELATIVE_PATH; path.parent.mkdir(parents=True)
    path.write_bytes(b'wrong')
    with pytest.raises(ModelUnavailableError, match='missing or changed'): mod.YoloDetector(tmp_path)
    path.unlink(); target = tmp_path/'target.pt'; target.write_bytes(b'synthetic'); path.symlink_to(target)
    with pytest.raises(ModelUnavailableError, match='missing or changed'): mod.YoloDetector(tmp_path)


def test_dependency_version_mismatch_never_loads_model(tmp_path, monkeypatch):
    path = tmp_path/mod.DETECTOR_RELATIVE_PATH; path.parent.mkdir(parents=True); path.write_bytes(b'test')
    monkeypatch.setattr(mod, 'DETECTOR_SHA256', hashlib.sha256(b'test').hexdigest())
    monkeypatch.setattr(mod.importlib.metadata, 'version', lambda name: 'wrong')
    monkeypatch.setattr(mod.YoloDetector, '_load', lambda self: pytest.fail('must verify dependencies first'))
    with pytest.raises(ModelUnavailableError, match='dependency differs'): mod.YoloDetector(tmp_path)


def test_rgb_to_detector_bgr_and_only_valid_suitcase_rows(adapter):
    wrapped, detector, _ = adapter
    with Image.new('RGB', (64, 64), (230, 40, 10)) as image:
        detections = wrapped.detect(image)
        assert len(detections) == 1 and detections[0].class_id == 28
        assert detections[0].xyxy == (1., 2., 63., 62.)
        assert image.getpixel((0, 0)) == (230, 40, 10)
    kwargs = detector.calls[0]
    assert kwargs['source'][0, 0].tolist() == [10, 40, 230]
    assert kwargs['device'] == 'mps' and kwargs['quantize'] == 32 and kwargs['classes'] == [28]
    assert not any(kwargs[k] for k in ['save', 'save_crop', 'save_txt', 'augment', 'stream'])


def test_none_boxes_is_valid_empty_frame_but_wrong_result_count_fails(adapter):
    wrapped, detector, _ = adapter
    with Image.new('RGB', (64, 64)) as image:
        detector.predictions = [SimpleNamespace(boxes=None)]
        assert wrapped.detect(image) == []
        detector.predictions = []
        with pytest.raises(ModelUnavailableError, match='invalid frame'): wrapped.detect(image)


@pytest.mark.parametrize('change', ['cpu', 'gradient', 'train'])
def test_actual_device_frozen_eval_guards(adapter, change):
    wrapped, detector, _ = adapter
    if change == 'cpu': detector.parameter.device.type = 'cpu'
    elif change == 'gradient': detector.parameter.requires_grad = True
    else: detector.model.training = True
    with Image.new('RGB', (64, 64)) as image:
        with pytest.raises(ModelUnavailableError, match='frozen on MPS'): wrapped.detect(image)
    assert detector.calls == []


def test_invalid_rgb_or_small_image_never_reaches_detector(adapter):
    wrapped, detector, _ = adapter
    for mode, size in [('L', (64, 64)), ('RGB', (20, 64))]:
        with Image.new(mode, size) as image:
            with pytest.raises(ImageValidationError): wrapped.detect(image)
    assert detector.calls == []


def test_checkpoint_recheck_detects_byte_change(adapter):
    wrapped, _, path = adapter
    assert wrapped.verify_unchanged()['checkpoint_unchanged'] is True
    path.write_bytes(b'changed')
    with pytest.raises(ModelUnavailableError, match='bytes changed'): wrapped.verify_unchanged()


@pytest.mark.parametrize('message,expected', [('MPS backend out of memory', ModelResourceError),
                                            ('unsupported operator', ModelUnavailableError)])
def test_inference_failure_is_explicit_and_never_retried_on_cpu(adapter, message, expected):
    wrapped, detector, _ = adapter
    calls = []
    def fail(**kwargs):
        calls.append(kwargs['device'])
        raise RuntimeError(message)
    detector.predict = fail
    with Image.new('RGB', (64, 64)) as image:
        with pytest.raises(expected): wrapped.detect(image)
    assert calls == ['mps']


def test_missing_dependency_never_loads_model(tmp_path, monkeypatch):
    path = tmp_path/mod.DETECTOR_RELATIVE_PATH; path.parent.mkdir(parents=True); path.write_bytes(b'test')
    monkeypatch.setattr(mod, 'DETECTOR_SHA256', hashlib.sha256(b'test').hexdigest())
    def missing(name): raise mod.importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(mod.importlib.metadata, 'version', missing)
    monkeypatch.setattr(mod.YoloDetector, '_load', lambda self: pytest.fail('missing dependency must stop load'))
    with pytest.raises(ModelUnavailableError, match='dependency is missing'): mod.YoloDetector(tmp_path)
