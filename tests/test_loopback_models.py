"""Child model clients which do not use their proxy environment."""
import json
import socket
import subprocess
import sys
from urllib.parse import urlsplit

import pytest

from agentopt import LLMTracker
from agentopt.proxy._loopback import local_origin, route_child
from tests.test_harness_metering import child_env


def test_only_known_local_model_origins_are_routed():
    for value in (None, {}, 3, "https://api.openai.com", "http://127.0.0.1.example.com",
                  "http://localhost@other.invalid", "http://other.invalid@localhost",
                  "https://[::1", "http://localhost:99999", "http://localhost:0",
                  "http://localhost:abc", "http://localhost:80\\x", "http://127.0.0.1:"):
        assert local_origin(value) is None
    config = {"provider": {"a": {"options": {"baseURL": "http://LOCALHOST:9000/v1", "other": 2}},
                           "b": {"options": {"baseURL": "https://api.example.org"}}}}
    env = {"OPENCODE_CONFIG_CONTENT": json.dumps(config), "ANTHROPIC_BASE_URL": "https://[::1]/p?a=1",
           "OPENAI_BASE_URL": "http://127.0.0.1:9001", "DATABASE_URL": "http://localhost:7000"}
    calls = []
    route_child(env, lambda origin: calls.append(origin) or 12345)
    assert set(calls) == {"http://localhost:9000", "http://127.0.0.1:9001", "https://[::1]"}
    assert env["ANTHROPIC_BASE_URL"] == "https://127.0.0.1:12345/p?a=1"
    assert env["DATABASE_URL"] == "http://localhost:7000"
    config["provider"]["a"]["options"]["baseURL"] = "http://127.0.0.1:12345/v1"
    assert json.loads(env["OPENCODE_CONFIG_CONTENT"]) == config
    for value in ("{bad", "[]", '{"provider":null}', '{"provider":{"a":0}}'):
        env = {"OPENCODE_CONFIG_CONTENT": value}
        route_child(env, lambda _: pytest.fail("not a provider"))
        assert env["OPENCODE_CONFIG_CONTENT"] == value


def exercise_model_child(tmp_path, mock_upstream):
    # Neither the parent nor the grandchild needs a usage callback.
    env = child_env(tmp_path)
    url = mock_upstream.base_url + "/prefix/v1"
    env.update(OPENAI_BASE_URL=url, NO_PROXY="*", no_proxy="*")
    direct = """
import json, os, urllib.request
base = os.environ["OPENAI_BASE_URL"]
print(base)
request = urllib.request.Request(base+"/chat/completions", data=b'{"model":"gpt-4o-mini"}',
                                 headers={"Content-Type":"application/json"})
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(request, timeout=10) as r:
    assert json.load(r)["usage"]["prompt_tokens"] == 10
"""
    hop = "import subprocess,sys; subprocess.check_call(sys.argv[1:])"
    with LLMTracker(cache=False) as tracker:
        with tracker.track():
            def spawn(script, child):
                return subprocess.check_output(
                    [sys.executable, "-c", hop, sys.executable, "-c", script],
                    env=child, timeout=30, text=True,
                ).strip()

            base = spawn(direct, env)
            assert env["OPENAI_BASE_URL"] == url and base != url
            assert base.endswith("/prefix/v1")
            # A client honoring both redirections must be billed just once.
            aware = direct.replace("urllib.request.ProxyHandler({})", "")
            second = aware.replace('{"model":', '{"n":1,"model":')
            assert spawn(second, dict(env, NO_PROXY="", no_proxy="")) == base
            assert mock_upstream.request_count == 2
            assert spawn(aware, dict(env, NO_PROXY="", no_proxy="")) == base
            assert spawn('import os; print(os.environ["OPENAI_BASE_URL"])',
                         dict(env, http_proxy="http://other.invalid")) == url
        with socket.socket() as check:
            check.settimeout(2)
            assert check.connect_ex(("127.0.0.1", urlsplit(base).port)) != 0
        assert tracker.get_usage() == {"gpt-4o-mini": (30, 15)}
        records = tracker.get_records()
        assert len(records) == 3
        assert all(r.request_url == url + "/chat/completions" for r in records)
        # The shared daemon owns its cache independently of the local client.
        assert mock_upstream.request_count == sum(not r.cached for r in records) >= 2


def test_nested_loopback_model_without_proxy(tmp_path, mock_upstream, monkeypatch):
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", "")
    exercise_model_child(tmp_path, mock_upstream)


def test_windows_session_worker_reuses_thread_without_session_state():
    import contextvars
    import gc
    import threading
    import weakref
    from agentopt.proxy._session_worker import SessionJob
    from agentopt.proxy._mitm_context import session_context
    from mitmproxy import ctx

    seen = []
    marker = contextvars.ContextVar("marker", default=None)

    class Callback:
        def __call__(self):
            with session_context():
                seen.append((threading.current_thread(), threading.current_thread().name, marker.get()))
                marker.set("used")
                ctx.options = self

    for name in ("first", "second"):
        task = Callback()
        ref = weakref.ref(task)
        job = SessionJob(target=task, name=name)
        job.start()
        job.join(5)
        assert not job.is_alive()
        del task, job
        gc.collect()
        assert ref() is None
    assert seen[0][0] is seen[1][0]
    assert [row[1:] for row in seen] == [("first", None), ("second", None)]


def test_idle_worker_releases_its_thread(monkeypatch):
    import threading
    from agentopt.proxy._session_worker import SessionJob

    monkeypatch.setattr(SessionJob, "_idle_seconds", 0.02)
    threads = []
    job = SessionJob(target=lambda: threads.append(threading.current_thread()), name="expire")
    job.start()
    job.join(5)
    assert not job.is_alive()
    threads[0].join(5)
    assert not threads[0].is_alive()


def test_windows_worker_capacity_never_blocks_nested_sessions(monkeypatch):
    import threading
    from agentopt.proxy._session_worker import SessionJob

    monkeypatch.setattr(SessionJob, "_max_idle", 1)
    ready, release = threading.Event(), threading.Event()
    first = SessionJob(target=lambda: (ready.set(), release.wait(10)), name="outer")
    second = SessionJob(target=lambda: None, name="inner")
    first.start()
    try:
        assert ready.wait(5)
        second.start()
        second.join(5)
        assert not second.is_alive() and first.is_alive()
    finally:
        release.set()
        first.join(5)
    assert not first.is_alive()
