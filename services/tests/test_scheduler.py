"""Bounded scheduling tests with gated synthetic jobs, never model work."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carrier_service.model import ModelBusyError
from carrier_service.scheduler import InferenceScheduler


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline, 'Synthetic scheduling condition timed out'
        threading.Event().wait(.002)


def test_jobs_are_serial_and_exceptions_propagate():
    active = maximum = 0
    mutex = threading.Lock()
    def job():
        nonlocal active, maximum
        with mutex:
            active += 1; maximum = max(active, maximum)
        threading.Event().wait(.005)
        with mutex: active -= 1
        return 7
    with InferenceScheduler() as scheduler, ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(scheduler.run, job) for _ in range(4)]
        assert [f.result() for f in futures] == [7]*4
        assert maximum == 1
        with pytest.raises(ZeroDivisionError): scheduler.run(lambda: 1/0)
        assert scheduler.run(lambda: 'healthy') == 'healthy'


def test_latest_live_replaces_pending_live_and_photos_have_priority():
    order = []
    started, release = threading.Event(), threading.Event()
    scheduler = InferenceScheduler()
    def blocking():
        started.set(); release.wait(3); order.append('running')
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            initial = pool.submit(scheduler.run, blocking)
            assert started.wait(2)
            old = pool.submit(scheduler.run, lambda: order.append('old'), True)
            wait_for(lambda: scheduler._live is not None)
            newest = pool.submit(scheduler.run, lambda: order.append('new'), True)
            with pytest.raises(ModelBusyError, match='newer live'): old.result(timeout=2)
            photo = pool.submit(scheduler.run, lambda: order.append('photo'))
            wait_for(lambda: len(scheduler._interactive) == 1)
            release.set()
            initial.result(); photo.result(); newest.result()
        assert order == ['running', 'photo', 'new']
    finally:
        release.set(); scheduler.close()


def test_cancelled_queued_timeout_never_executes():
    scheduler = InferenceScheduler(); started, release = threading.Event(), threading.Event()
    touched = []
    def blocking(): started.set(); release.wait(3)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(scheduler.run, blocking)
            assert started.wait(2)
            with pytest.raises(ModelBusyError, match='deadline'):
                scheduler.run(lambda: touched.append(True), timeout=.025)
            release.set(); first.result()
            assert scheduler.run(lambda: 'after') == 'after'
            assert touched == []
    finally:
        release.set(); scheduler.close()


def test_queue_bound_and_shutdown_reject_pending_and_future_jobs():
    scheduler = InferenceScheduler(max_interactive=1)
    started, release = threading.Event(), threading.Event()
    def blocking(): started.set(); release.wait(3)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            running = pool.submit(scheduler.run, blocking)
            assert started.wait(2)
            queued = pool.submit(scheduler.run, lambda: 'queued')
            wait_for(lambda: len(scheduler._interactive) == 1)
            with pytest.raises(ModelBusyError, match='full'): scheduler.run(lambda: None)
            closing = pool.submit(scheduler.close)
            with pytest.raises(ModelBusyError, match='shutting'): queued.result(timeout=2)
            release.set(); running.result(); closing.result()
        with pytest.raises(ModelBusyError, match='closed'): scheduler.run(lambda: None)
        scheduler.close()
    finally:
        release.set(); scheduler.close()


def test_nested_scheduler_is_rejected_instead_of_deadlocking():
    with InferenceScheduler() as scheduler:
        with pytest.raises(ModelBusyError, match='Nested'):
            scheduler.run(lambda: scheduler.run(lambda: None))


@pytest.mark.parametrize('timeout', [0, -1, True, float('inf'), float('nan'), '5'])
def test_invalid_deadlines_rejected(timeout):
    with InferenceScheduler() as scheduler:
        with pytest.raises(ValueError): scheduler.run(lambda: None, timeout=timeout)
