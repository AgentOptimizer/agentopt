"""Capture application-defined events inside one evaluated workflow attempt."""
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
from uuid import uuid4


_sink = ContextVar("agentopt_trace_sink", default=None)


def record_trace_event(event: dict) -> None:
    """Record a JSON object with an 'event' name when text sharing is enabled."""
    sink = _sink.get()
    if sink is not None:
        sink(event)


@contextmanager
def capture_workflow_trace(enabled, run_id, data_id, paths):
    stream = None
    lock = Lock()
    active = True

    def append(event):
        nonlocal stream
        if not isinstance(event, dict) or not isinstance(event.get("event"), str) or not event["event"]:
            raise ValueError("A workflow trace event needs a nonempty 'event' name")
        line = json.dumps(event, ensure_ascii=False, allow_nan=False)
        with lock:
            if not active:
                return
            if stream is None:
                directory = Path.home() / ".agentopt" / "traces" / str(run_id)
                directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                path = directory / f"{uuid4().hex}.jsonl"
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                stream = os.fdopen(fd, "w", encoding="utf-8")
                paths[data_id] = path
            stream.write(line + "\n")
            stream.flush()

    token = _sink.set(append if enabled else None)
    try:
        yield
    finally:
        _sink.reset(token)
        with lock:
            active = False
            if stream is not None:
                stream.close()
