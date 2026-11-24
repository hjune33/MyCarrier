"""One bounded inference worker shared by photos and the latest live frame.

Queue timeouts cancel jobs that have not started. Running Python/MPS work cannot
be forcibly cancelled: callers must perform durable writes only after ``run``
returns, and live callers must recheck their server-issued frame deadline.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, InvalidStateError, TimeoutError
from dataclasses import dataclass
import math
import threading
import time

from .model import ModelBusyError


@dataclass
class _Job:
    function: object
    future: Future
    expires: float


def _fail(future, message):
    try:
        future.set_exception(ModelBusyError(message))
    except InvalidStateError:
        pass


class InferenceScheduler:
    """Photo jobs have priority; at most one live job waits behind the worker."""
    def __init__(self, max_interactive=4):
        if type(max_interactive) is not int or not 1 <= max_interactive <= 64:
            raise ValueError('Interactive queue bound must be a positive integer <=64')
        self._condition = threading.Condition()
        self._interactive = deque()
        self._live = None
        self._closed = False
        self._maximum = max_interactive
        self._worker = threading.Thread(target=self._work, name='carrier-inference', daemon=True)
        self._worker.start()

    def run(self, function, live=False, timeout=5.0):
        if (not callable(function) or type(live) is not bool or isinstance(timeout, bool)
                or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError('A callable and finite positive timeout are required')
        if threading.current_thread() is self._worker:
            raise ModelBusyError('Nested inference scheduling would deadlock')
        future = Future()
        job = _Job(function, future, time.monotonic() + timeout)
        with self._condition:
            if self._closed:
                raise ModelBusyError('Inference scheduler is closed')
            # Cancelled/expired photo entries should not consume the queue bound.
            self._interactive = deque(j for j in self._interactive if not j.future.done())
            if live:
                if self._live is not None:
                    _fail(self._live.future, 'A newer live frame replaced this queued frame')
                self._live = job
            else:
                if len(self._interactive) >= self._maximum:
                    raise ModelBusyError('Interactive inference queue is full')
                self._interactive.append(job)
            self._condition.notify()
        try:
            return future.result(timeout=timeout)
        except TimeoutError as exc:
            future.cancel()
            raise ModelBusyError('Inference request deadline expired') from exc

    def _work(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._interactive or self._live is not None)
                if self._closed:
                    return
                job = self._interactive.popleft() if self._interactive else self._live
                if job is self._live:
                    self._live = None
            if job.future.cancelled():
                continue
            if time.monotonic() >= job.expires:
                _fail(job.future, 'Queued inference request expired')
                continue
            if not job.future.set_running_or_notify_cancel():
                continue
            try:
                result = job.function()
            except BaseException as exc:
                job.future.set_exception(exc)
            else:
                job.future.set_result(result)

    def close(self):
        with self._condition:
            if not self._closed:
                self._closed = True
                for job in self._interactive:
                    _fail(job.future, 'Inference scheduler is shutting down')
                self._interactive.clear()
                if self._live is not None:
                    _fail(self._live.future, 'Inference scheduler is shutting down')
                    self._live = None
                self._condition.notify_all()
        if threading.current_thread() is not self._worker:
            self._worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
