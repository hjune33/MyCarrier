"""Training orchestration contract tests with fake children, no model execution."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'run_phase8_training.py'
spec = importlib.util.spec_from_file_location('run_phase8_training_tests_target', SCRIPT)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'RUNS', tmp_path / 'runs')
    monkeypatch.setattr(runner, 'META', tmp_path / 'metadata')
    monkeypatch.setattr(runner, 'CACHE', tmp_path / 'cache')
    return tmp_path


def gate():
    runner.META.mkdir(parents=True)
    (runner.META / 'input-verification.json').write_text(json.dumps({
        'train_validation_raw_and_pixel_verified': {'train': 1254, 'validation': 282}}))


def test_existing_output_rejected_before_events_or_child_start(isolated, monkeypatch):
    output = isolated / 'existing'
    output.mkdir(); checkpoint = output / 'epoch-001.pt'; checkpoint.write_bytes(b'preserve')
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not launch'))
    event = isolated / 'events.jsonl'; log = isolated / 'log.txt'
    with pytest.raises(FileExistsError, match='fresh run'):
        runner.run_child(['not-run'], output, log, event)
    assert checkpoint.read_bytes() == b'preserve' and not event.exists() and not log.exists()


def test_missing_or_wrong_input_gate_stops_before_training(isolated, monkeypatch):
    monkeypatch.setattr(runner, 'run_child', lambda *a, **k: pytest.fail('must not train'))
    with pytest.raises(FileNotFoundError):
        runner.main(['--stage', 'heads', '--seeds', '43'])
    gate()
    (runner.META / 'input-verification.json').write_text(json.dumps({
        'train_validation_raw_and_pixel_verified': {'train': 1253, 'validation': 282}}))
    with pytest.raises(ValueError, match='input gate'):
        runner.main(['--stage', 'heads', '--seeds', '43'])
    assert not runner.RUNS.exists()


@pytest.mark.parametrize('arguments', [
    ['--stage', 'heads', '--seeds', '42'],
    ['--stage', 'heads', '--seeds', '45'],
    ['--stage', 'adapters', '--families', 'head_only'],
])
def test_unregistered_seed_and_family_rejected(isolated, monkeypatch, arguments):
    monkeypatch.setattr(runner, 'run_child', lambda *a, **k: pytest.fail('must not train'))
    with pytest.raises(SystemExit) as error:
        runner.main(arguments)
    assert error.value.code == 2 and not runner.RUNS.exists()


@pytest.mark.parametrize('family,rate', [('last2', '0.00001'), ('lora', '0.0001')])
def test_adapter_uses_corresponding_seed_head_and_fixed_local_budget(isolated, monkeypatch, family, rate):
    gate()
    for seed, epoch in [(43, 97), (44, 99)]:
        head = runner.RUNS / f'head-seed{seed}-v1'; head.mkdir(parents=True)
        (head / f'epoch-{epoch:03d}.pt').write_bytes(f'head{seed}'.encode())
        (head / 'completed.json').write_text(json.dumps({'best_checkpoint': f'epoch-{epoch:03d}.pt'}))
    calls = []
    def fake_child(command, output, log, event_path, max_seconds=2700):
        calls.append(command)
        if '--mode' in command:
            seed = int(command[command.index('--seed') + 1])
            assert command[command.index('--initial-head') + 1] == str(
                runner.RUNS / f'head-seed{seed}-v1' / ('epoch-097.pt' if seed == 43 else 'epoch-099.pt'))
            assert command[command.index('--lr') + 1] == rate
            assert command[command.index('--device') + 1] == 'mps'
            assert command[command.index('--epochs') + 1] == '5'
            output.mkdir()
            (output / 'completed.json').write_text(json.dumps({
                'unique_train_images_seen': 1254, 'frozen_unchanged': True, 'metrics': {}}))
        else:
            assert '--run-dir' in command and '--vectors-output' in command
            output.write_text('{}')
    monkeypatch.setattr(runner, 'run_child', fake_child)
    runner.main(['--stage', 'adapters', '--seeds', '43', '44', '--families', family])
    assert len(calls) == 4
    assert all(command[command.index('--mode') + 1] == family for command in calls if '--mode' in command)


def test_timeout_escalates_terminate_to_kill_and_retains_epoch_checkpoint(isolated, monkeypatch):
    output = isolated / 'new-run'
    class Child:
        returncode = None
        terminated = False
        killed = False
        def poll(self): return None
        def terminate(self): self.terminated = True
        def kill(self): self.killed = True
        def wait(self, timeout=None):
            if timeout is not None: raise subprocess.TimeoutExpired('synthetic child', timeout)
            self.returncode = -9
    child = Child()
    def popen(*args, **kwargs):
        output.mkdir()
        (output / 'epoch-001.pt').write_bytes(b'completed epoch')
        return child
    monkeypatch.setattr(runner.subprocess, 'Popen', popen)
    times = iter([0., 1.])
    monkeypatch.setattr(runner.time, 'monotonic', lambda: next(times))
    monkeypatch.setattr(runner.time, 'sleep', lambda _: pytest.fail('timeout must trigger first'))
    with pytest.raises(RuntimeError, match='epoch checkpoints retained'):
        runner.run_child(['synthetic-child'], output, isolated / 'child.log', isolated / 'events.jsonl', max_seconds=.5)
    assert child.terminated and child.killed
    assert (output / 'epoch-001.pt').read_bytes() == b'completed epoch'
