"""Write AgentOpt-owned traces without changing the application's logging configuration."""
import json
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
from uuid import uuid4


_sink = ContextVar("agentopt_trace_sink", default=None)


# Runners that already save their own results supply their chosen directory.
_external_output = ContextVar("agentopt_external_output", default=None)


@contextmanager
def existing_output_directory(path):
    token = _external_output.set(Path(path).resolve())
    try:
        yield
    finally:
        _external_output.reset(token)


def shared_failure_event(event, has_answer):
    """Include a short diagnostic without copying provider headers or credentials."""
    from .submission_format import SECRET_PATTERNS

    message = event["message"]
    sensitive = re.search(r"(?i)authorization|bearer\s|api[-_ ]?key|access[-_ ]?token|password|"
                          r"secret|cookie|https?://[^/\s]+@", message)
    if "http_status" in event or sensitive or any(pattern.search(message) for pattern in SECRET_PATTERNS):
        message = "[message withheld]"
    else:
        message = message.splitlines()[0][:1000] if message else ""
    return {**event, "message": message, "stage": "scoring" if has_answer else "agent"}


def record_trace_event(event: dict) -> None:
    """Append a JSON workflow event to the current evaluation's local trace."""
    sink = _sink.get()
    if sink is not None:
        sink(event)


@contextmanager
def capture_workflow_trace(directory, shared_events):
    path = directory / f"{uuid4().hex}.jsonl"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    lock = Lock()
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        active = True

        def write(event, *, workflow=False):
            if not isinstance(event, dict) or not isinstance(event.get("event"), str) or not event["event"]:
                raise ValueError("A trace event needs a nonempty 'event' name")
            with lock:
                if not active:
                    return
                line = json.dumps(event, ensure_ascii=False, allow_nan=False)
                stream.write(line + "\n")
                stream.flush()
                # Only events supplied by the workflow belong in the private upload.
                if workflow and shared_events is not None:
                    shared_events.append(json.loads(line))

        token = _sink.set(lambda event: write(event, workflow=True))
        try:
            yield write
        finally:
            _sink.reset(token)
            with lock:
                active = False
