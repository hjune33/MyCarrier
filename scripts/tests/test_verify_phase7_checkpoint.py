"""Synthetic fresh-replay guard tests; no pretrained model or media."""
import importlib.util
from pathlib import Path
import sys

import pytest
from transformers import Dinov2Config

SCRIPT = Path(__file__).resolve().parents[1] / "verify_phase7_checkpoint.py"
spec = importlib.util.spec_from_file_location("verify_phase7_checkpoint", SCRIPT)
replay = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = replay
spec.loader.exec_module(replay)


def prediction(**updates):
    return dict(relative_path="C1/session01/a.png", true_id="C1", predicted_id="C1",
                score=.75, known=True, correct=True, **updates)


def test_prediction_replay_exact_and_cross_device_tolerance():
    old = prediction()
    actual = {**old, "score": old["score"] + 1e-6}
    result = replay.compare_predictions([old], [old])
    assert result["scores_exact"] and result["maximum_absolute_score_error"] == 0
    tolerant = replay.compare_predictions([{**old, "known": "True", "correct": "True"}], [actual])
    assert not tolerant["scores_exact"] and tolerant["metadata_exact"]
    with pytest.raises(ValueError, match="exceeds tolerance"):
        replay.compare_predictions([old], [{**old, "score": .8}])


@pytest.mark.parametrize("field,value", [("relative_path", "other.png"), ("true_id", "C2"),
                                         ("predicted_id", "C2"), ("known", False), ("correct", False)])
def test_prediction_replay_rejects_metadata_drift(field, value):
    old = prediction()
    with pytest.raises(ValueError, match="metadata differs"):
        replay.compare_predictions([old], [{**old, field: value}])


def test_selected_checkpoint_rejects_sha_and_path_and_test_usage(tmp_path):
    path = tmp_path / "epoch-001.pt"
    path.write_bytes(b"synthetic checkpoint")
    config = {"mode": "lora", "lock_sha256": replay.LOCK}
    completed = {"best_checkpoint": path.name, "best_checkpoint_sha256": replay.sha256_file(path),
                 "test_inference": False, "physical_evaluation_inference": False}
    assert replay.selected_checkpoint(tmp_path, config, completed) == path
    for bad, match in [({**completed, "best_checkpoint_sha256": "bad"}, "SHA"),
                       ({**completed, "best_checkpoint": "../outside.pt"}, "Unsafe"),
                       ({**completed, "test_inference": True}, "protections")]:
        with pytest.raises(ValueError, match=match):
            replay.selected_checkpoint(tmp_path, config, bad)


def test_only_nonoperational_config_path_can_be_relocated():
    class Base:
        config = Dinov2Config()
    base = Base()
    expected = base.config.to_dict()
    expected["_name_or_path"] = "/original/verified/base"
    assert replay.relocate_base_provenance(base, {"backbone": expected}) == ["_name_or_path"]
    assert base.config._name_or_path == expected["_name_or_path"]
    with pytest.raises(ValueError, match="operational"):
        replay.relocate_base_provenance(base, {"backbone": {**expected, "hidden_size": 512}})
