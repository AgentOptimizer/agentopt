"""Reuse Windows threads, never proxy sessions or event loops."""

from __future__ import annotations

from contextvars import Context
import threading
from typing import Callable


class SessionJob:
    """A daemon thread runs one session at a time, with bounded idle reuse.

    Loading the CA and performing TLS handshakes on a fresh thread per
    request retains native memory on Windows. A fixed executor could block
    a nested session behind its own parent and hang interpreter shutdown.
    Only idle workers are limited here. All active jobs have their own thread.
    """

    _lock = threading.Lock()
    _idle: list[_Worker] = []
    _max_idle = 16
    _idle_seconds = 60

    def __init__(self, *, target: Callable[[], None], name: str):
        self._target = target
        self._name = name
        self._done = threading.Event()

    def start(self):
        with self._lock:
            if self._idle:
                worker = self._idle.pop()
                worker.job = self
                worker.ready.set()
            else:
                worker = _Worker(self)
                thread = threading.Thread(target=worker.run, daemon=True, name="agentopt-worker")
                Context().run(thread.start)

    def join(self, timeout):
        self._done.wait(timeout)

    def is_alive(self):
        return not self._done.is_set()


class _Worker:
    def __init__(self, job: SessionJob):
        self.job = job
        self.ready = threading.Event()

    def run(self):
        thread = threading.current_thread()
        while True:
            job = self.job
            del self.job
            thread.name = job._name
            try:
                Context().run(job._target)
            except BaseException:
                # Never return a failed worker to the idle set.
                job._done.set()
                raise
            finally:
                thread.name = "agentopt-worker"
            done = job._done
            del job
            with SessionJob._lock:
                reuse = len(SessionJob._idle) < SessionJob._max_idle
                if reuse:
                    SessionJob._idle.append(self)
                done.set()
            if not reuse:
                return
            self.ready.wait(SessionJob._idle_seconds)
            with SessionJob._lock:
                # A new job can arrive between a timeout and taking the lock.
                if not self.ready.is_set():
                    SessionJob._idle.remove(self)
                    return
                self.ready.clear()
