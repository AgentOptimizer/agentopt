"""End-to-end test for the ``agentopt serve`` daemon + ``RemoteBackend``.

Spawns the daemon as a subprocess on an ephemeral port, points
``LLMTracker`` at it via ``AGENTOPT_GATEWAY_URL``, and verifies that an
in-process ``httpx`` call produces the same kind of ``CallRecord`` the
local backend would have produced for the same traffic.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time

import httpx
import pytest

from agentopt.proxy import LLMTracker


# ---------------------------------------------------------------------------
# Daemon subprocess fixture
# ---------------------------------------------------------------------------


def _pick_free_port() -> int:
    """Return a free TCP port on 127.0.0.1.

    Race-safe enough for tests: the kernel's ephemeral allocation tends
    not to reuse the same port within a short window.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_health(url: str, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError as exc:
            last_err = exc
        time.sleep(0.25)
    raise RuntimeError(
        f"agentopt serve at {url} did not become ready within {timeout}s "
        f"(last error: {last_err!r})"
    )


def _spawn_daemon(tmp_path, extra_args=()):
    """Spawn ``agentopt serve`` with optional extra CLI args; return (url, proc, log)."""
    port = _pick_free_port()
    cache_dir = tmp_path / "agentopt_cache"
    log_path = tmp_path / "daemon.log"
    log_handle = open(log_path, "wb")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "agentopt.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--cache-dir",
            str(cache_dir),
            *extra_args,
        ],
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    return url, proc, log_handle


def _stop_daemon(proc, log_handle):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    log_handle.close()


@pytest.fixture
def daemon(tmp_path):
    """Spawn ``agentopt serve`` in a subprocess; yield its base URL."""
    url, proc, log_handle = _spawn_daemon(tmp_path)
    try:
        _wait_for_health(url)
        yield url
    finally:
        _stop_daemon(proc, log_handle)


@pytest.fixture
def daemon_factory(tmp_path):
    """Yield a callable that spawns a daemon with custom CLI args.

    Used for tests that need ``--routing-policy`` etc.  Cleans up the
    daemon on test exit.
    """
    procs = []

    def spawn(extra_args):
        sub_tmp = tmp_path / f"d{len(procs)}"
        sub_tmp.mkdir()
        url, proc, log = _spawn_daemon(sub_tmp, extra_args=extra_args)
        procs.append((proc, log))
        _wait_for_health(url)
        return url

    try:
        yield spawn
    finally:
        for proc, log in procs:
            _stop_daemon(proc, log)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_remote_nested_loopback_model_without_proxy(daemon, tmp_path, mock_upstream, monkeypatch):
    from tests.test_loopback_models import exercise_model_child

    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)
    exercise_model_child(tmp_path, mock_upstream)


def test_local_listener_requires_live_owner_and_local_origin(daemon, monkeypatch):
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)
    with LLMTracker() as tracker, tracker.track() as session, httpx.Client(trust_env=False) as client:
        backend = tracker._backend
        path = f"{daemon}/trackers/{backend._tracker_id}/sessions/{session.session_id}/local-listener"
        request = {"lease_id": "wrong", "origin": "http://127.0.0.1:8000"}
        assert client.post(path, json=request).status_code == 403
        request["lease_id"] = backend._lease.headers["X-AgentOpt-Lease"]
        for value in ("https://outside.invalid", "http://127.0.0.1:8000/v1", "http://user@localhost"):
            request["origin"] = value
            assert client.post(path, json=request).status_code == 400


def test_daemon_health(daemon):
    """Sanity: /health returns 200 once the fixture has started."""
    r = httpx.get(f"{daemon}/health", timeout=5.0)
    assert r.status_code == 200
    assert r.json() == {"ok": True}


@pytest.mark.parametrize("transport_name", ["httpx", "httpx2"])
def test_remote_in_process_call_is_recorded(daemon, mock_upstream, monkeypatch, transport_name):
    """An in-process httpx LLM call is forwarded through the daemon and
    appears in the daemon's records — same shape as local mode."""
    library = pytest.importorskip(transport_name)
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)

    tracker = LLMTracker()
    tracker.start()
    try:
        with tracker.track(data_id="dp_1", combo_id="c"):
            client = library.Client(base_url=mock_upstream.base_url)
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert resp.status_code == 200

        # Records live on the daemon; fetched via HTTP.
        records = tracker.get_records(combo_id="c")
        assert len(records) == 1
        rec = records[0]
        assert rec.status_code == 200
        assert rec.error is None
        assert rec.model == "gpt-4o-mini"
        # Mock returns usage {prompt_tokens: 10, completion_tokens: 5}.
        assert rec.prompt_tokens == 10
        assert rec.completion_tokens == 5
        assert rec.data_id == "dp_1"
        assert rec.combo_id == "c"

        # Usage aggregation should reflect the same call.
        usage = tracker.get_usage(combo_id="c")
        assert usage == {"gpt-4o-mini": (10, 5)}
    finally:
        tracker.stop()


def test_remote_reports_missing_usage(daemon, mock_upstream, monkeypatch):
    from tests.conftest import MOCK_RESPONSE_BODY
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)
    monkeypatch.delitem(MOCK_RESPONSE_BODY, "usage")
    with LLMTracker() as tracker:
        with tracker.track(data_id="missing-usage", combo_id="budget"):
            with httpx.Client(base_url=mock_upstream.base_url) as client:
                response = client.post("/v1/chat/completions", json={"model": "paid", "messages": []})
                assert response.status_code == 200
        with pytest.raises(ValueError, match="Token usage is unavailable"):
            tracker.get_usage(data_id="missing-usage")
        assert tracker.get_records(data_id="missing-usage")[0].usage_unavailable


def test_remote_get_session_env_points_at_daemon(daemon, monkeypatch):
    """``get_session_env`` returns the daemon's per-session port + bundle."""
    from urllib.parse import urlparse

    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)
    daemon_url = urlparse(daemon)
    tracker = LLMTracker()
    tracker.start()
    try:
        with tracker.track(data_id="dp", combo_id="c") as session:
            env = tracker.get_session_env(session)

            proxy = urlparse(env["HTTPS_PROXY"])
            assert proxy.scheme == "http"
            assert proxy.hostname == daemon_url.hostname == "127.0.0.1"
            assert proxy.path in ("", "/")  # no extra path components
            # Per-session port is distinct from the control-plane port.
            assert proxy.port is not None
            assert proxy.port != daemon_url.port

            assert env["SSL_CERT_FILE"].endswith("ca-bundle.pem")
            assert env["REQUESTS_CA_BUNDLE"] == env["SSL_CERT_FILE"]
            assert env["NODE_EXTRA_CA_CERTS"] == env["SSL_CERT_FILE"]
    finally:
        tracker.stop()


def test_remote_no_op_endpoints(daemon, monkeypatch):
    """``flush_cache`` / ``clear_cache`` / empty-query queries don't error."""
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)
    tracker = LLMTracker()
    tracker.start()
    try:
        assert tracker.get_records(combo_id="never") == []
        assert tracker.get_usage(combo_id="never") == {}
        assert tracker.get_cached_latency(combo_id="never") == 0.0
        tracker.flush_cache()
        tracker.clear_cache()
    finally:
        tracker.stop()


def test_remote_handler_lazy_async_client(daemon, monkeypatch):
    """``RemoteHandler.close()`` is safe when ``handle_async`` was never called.

    Regression: prior to the lazy-creation fix, an ``AsyncClient`` was
    eagerly constructed in ``__init__``; ``close()`` then called the
    nonexistent ``AsyncClient.close()`` (only ``aclose()`` exists),
    raising ``AttributeError`` that was silently swallowed and leaking
    the connection pool every time ``track()`` exited.
    """
    import certifi

    from agentopt.proxy._remote_backend import RemoteHandler

    h = RemoteHandler(
        proxy_url="http://127.0.0.1:1",  # arbitrary; never sent to
        ca_bundle_path=certifi.where(),  # any valid PEM; never verified
    )
    assert not h._async_clients
    h.close()  # must not raise
    assert not h._async_clients  # still uncreated — no leak


@pytest.mark.parametrize("legacy", [False, True])
def test_proxy_client_loads_the_bundle_without_disabling_tls(legacy):
    import certifi
    import ssl

    from agentopt.proxy._remote_backend import _make_httpx_client

    def factory(*, verify, timeout, **routing):
        if legacy and "proxy" in routing:
            raise TypeError("older client requires proxies")
        assert routing == ({"proxies": {"all://": url}} if legacy else {"proxy": url})
        return verify

    url = "http://127.0.0.1:1"
    context = _make_httpx_client(factory, url, certifi.where())
    assert isinstance(context, ssl.SSLContext)
    assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
    assert context.get_ca_certs()


@pytest.mark.parametrize("transport_name", ["httpx", "httpx2"])
def test_remote_async_in_process_call_is_recorded(daemon, mock_upstream, monkeypatch, transport_name):
    """Async (``httpx.AsyncClient``) LLM call records cleanly through the daemon.

    Also exercises the async-cleanup path in ``RemoteHandler.close()`` —
    the prior implementation silently failed here, leaving the
    ``AsyncClient``'s connection pool open across runs.
    """
    import asyncio

    library = pytest.importorskip(transport_name)
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)
    tracker = LLMTracker()
    tracker.start()
    try:

        async def make_call():
            async with library.AsyncClient(base_url=mock_upstream.base_url) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert resp.status_code == 200

        with tracker.track(data_id="dp_async", combo_id="c_async"):
            asyncio.run(make_call())

        records = tracker.get_records(combo_id="c_async")
        assert len(records) == 1
        assert records[0].model == "gpt-4o-mini"
        assert records[0].status_code == 200
    finally:
        tracker.stop()


def test_remote_get_records_works_after_stop(daemon, mock_upstream, monkeypatch):
    """Regression: ``ModelSelector.select_best`` calls ``tracker.get_records()``
    *after* ``tracker.stop()`` to harvest the run's records.  Stop must not
    close the control-plane client out from under that follow-up query."""
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)

    tracker = LLMTracker()
    tracker.start()
    with tracker.track(data_id="dp", combo_id="c"):
        client = httpx.Client(base_url=mock_upstream.base_url)
        client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    tracker.stop()

    # Must still work — this is what ModelSelector does post-stop.
    records = tracker.get_records(combo_id="c")
    assert len(records) == 1
    assert records[0].model == "gpt-4o-mini"


def test_remote_close_releases_control_plane_client(daemon, monkeypatch):
    """``close()`` actually closes the long-lived httpx client.

    Without this, the client lingers until ``__del__`` and httpx emits
    an "Unclosed client" warning at GC time.
    """
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)
    tracker = LLMTracker()
    tracker.start()
    tracker.stop()
    # _http stays open across stop() so post-stop record queries work.
    assert not tracker._backend._http.is_closed  # type: ignore[attr-defined]

    tracker.close()
    assert tracker._backend._http.is_closed  # type: ignore[attr-defined]

    # Idempotent — calling close() again must not raise.
    tracker.close()


def test_remote_context_manager_keeps_http_alive_for_post_query(
    daemon, monkeypatch,
):
    """``with LLMTracker() as tracker:`` exit calls ``stop()`` (not
    ``close()``), so ``tracker.get_records()`` works *after* the block.
    Explicit ``tracker.close()`` is what releases the http client.
    """
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)
    with LLMTracker() as tracker:
        with tracker.track(data_id="dp", combo_id="c"):
            pass
        backend = tracker._backend

    # After __exit__, http is still alive so post-exit queries succeed.
    assert not backend._http.is_closed  # type: ignore[attr-defined]
    tracker.get_records(combo_id="c")  # would raise if http were closed

    # Explicit close() releases the http client.
    tracker.close()
    assert backend._http.is_closed  # type: ignore[attr-defined]


def test_daemon_rejects_empty_cache_dir():
    """``run(cache_dir='')`` fails fast — silently allowing it would land
    the cache somewhere unpredictable under a supervisor."""
    from agentopt.proxy.daemon import run

    with pytest.raises(SystemExit, match="cache-dir cannot be empty"):
        run(host="127.0.0.1", port=0, cache_dir="")


def test_remote_gateway_unreachable_fails_fast(monkeypatch):
    """A bad ``AGENTOPT_GATEWAY_URL`` raises at ``start()`` with a clear message."""
    # Pick a port nothing is listening on.
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", "http://127.0.0.1:1")
    tracker = LLMTracker()
    with pytest.raises(RuntimeError, match="not reachable"):
        tracker.start()


# ---------------------------------------------------------------------------
# Daemon-side routing (Phase 2)
# ---------------------------------------------------------------------------


def test_daemon_default_routing_policy_via_cli(
    daemon_factory, mock_upstream, monkeypatch,
):
    """``--routing-policy random --candidate-models a,b`` applies to every
    session that doesn't carry its own router."""
    daemon_url = daemon_factory(
        [
            "--routing-policy",
            "random",
            "--candidate-models",
            "gpt-4o-mini-routed,gpt-4o-mini-routed",  # both same → deterministic
            "--seed",
            "0",
        ]
    )
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon_url)

    from agentopt import LLMTracker

    tracker = LLMTracker()
    tracker.start()
    try:
        with tracker.track(data_id="dp", combo_id="c"):  # no explicit router
            client = httpx.Client(base_url=mock_upstream.base_url)
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",  # daemon will rewrite this
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert resp.status_code == 200

        rec = tracker.get_records(combo_id="c")[0]
        # Daemon's default policy rewrote the body before forwarding.
        assert rec.model == "gpt-4o-mini-routed"
    finally:
        tracker.stop()


def test_daemon_per_session_router_override(daemon, mock_upstream, monkeypatch):
    """Python client's per-session ``router=`` overrides daemon default."""
    from agentopt import LLMTracker, RandomRouter

    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)
    router = RandomRouter(candidates=["per-session-model"], seed=0)
    tracker = LLMTracker()
    tracker.start()
    try:
        with tracker.track(data_id="dp", combo_id="c", router=router):
            client = httpx.Client(base_url=mock_upstream.base_url)
            client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        rec = tracker.get_records(combo_id="c")[0]
        assert rec.model == "per-session-model"
    finally:
        tracker.stop()


def test_daemon_rejects_unknown_policy(daemon):
    """``POST /sessions`` with an unknown policy returns 400 with a clear error."""
    resp = httpx.post(
        f"{daemon}/sessions",
        json={
            "data_id": "dp",
            "combo_id": "c",
            "router": {"policy": "no_such_policy", "kwargs": {}},
        },
        timeout=10.0,
    )
    assert resp.status_code == 400
    assert "Unknown routing policy" in resp.json()["error"]


def test_daemon_serve_rejects_routing_args_without_policy():
    """``--candidate-models`` without ``--routing-policy`` fails fast."""
    from agentopt.proxy.daemon import run

    with pytest.raises(SystemExit, match="require --routing-policy"):
        run(
            host="127.0.0.1", port=0, cache_dir="/tmp/x", candidate_models=["gpt-4o"],
        )


def test_daemon_serve_rejects_random_without_candidates():
    """``--routing-policy random`` without ``--candidate-models`` fails fast."""
    from agentopt.proxy.daemon import run

    with pytest.raises(SystemExit, match="requires --candidate-models"):
        run(
            host="127.0.0.1", port=0, cache_dir="/tmp/x", routing_policy="random",
        )


def test_daemon_custom_router_via_policy_module(
    daemon_factory, mock_upstream, monkeypatch, tmp_path,
):
    """``--policy-module ./mod.py`` loads a user file so its ``Router``
    subclasses resolve over the wire.

    The daemon doesn't have hard-coded knowledge of the user's class —
    it just imports the file at startup, then `POST /sessions` carrying
    ``{"policy": "<stem>:ClassName"}`` resolves via importlib.
    """
    # User writes a custom router file.  Daemon will load it by path.
    user_module = tmp_path / "my_policies.py"
    user_module.write_text(
        """
from agentopt import Router

class FixedRouter(Router):
    \"\"\"Always returns the same model — easy to assert on.\"\"\"

    def __init__(self, target):
        self.target = target

    def route(self, ctx):
        return self.target

    def _config_kwargs(self):
        return {"target": self.target}
""", encoding="utf-8"
    )

    daemon_url = daemon_factory(["--policy-module", str(user_module)])
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon_url)

    # Sanity: client-side import isn't required.  The daemon resolves
    # the class on its side from the policy string we send.
    resp = httpx.post(
        f"{daemon_url}/sessions",
        json={
            "data_id": "dp",
            "combo_id": "c",
            "router": {
                "policy": "my_policies:FixedRouter",
                "kwargs": {"target": "custom-routed-model"},
            },
        },
        timeout=10.0,
    )
    assert resp.status_code == 200, resp.text

    # End-to-end: open the session client-side via LLMTracker so the
    # in-process httpx routes through this session's daemon port.
    session_id = resp.json()["session_id"]

    from agentopt import LLMTracker

    tracker = LLMTracker()
    tracker.start()
    try:
        with tracker.track(
            data_id="dp_e2e",
            combo_id="c_e2e",
            # No client-side router; the daemon-default policy isn't set
            # either — but we proved the resolver above works, so we just
            # verify the no-router default path still runs cleanly.
        ):
            client = httpx.Client(base_url=mock_upstream.base_url)
            client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        # No router on this session → original model survives.
        rec = tracker.get_records(combo_id="c_e2e")[0]
        assert rec.model == "gpt-4o"
    finally:
        tracker.stop()
        httpx.delete(f"{daemon_url}/sessions/{session_id}", timeout=5.0)


def test_daemon_policy_module_missing_file_fails_fast():
    """``--policy-module /no/such/file.py`` exits with a clear error."""
    from agentopt.proxy.daemon import run

    with pytest.raises(SystemExit, match="does not exist"):
        run(
            host="127.0.0.1",
            port=0,
            cache_dir="/tmp/x",
            policy_modules=["/no/such/policies.py"],
        )


def test_harness_role_uses_remote_session(daemon, mock_upstream, monkeypatch):
    from agentopt import ModelHarnessPair, ModelSelector, current_evaluation

    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)

    class Agent:
        def __init__(self, models):
            self.pair = models["solver"]

        def run(self, question):
            with current_evaluation().role("solver") as ctx:
                assert "HTTPS_PROXY" in ctx.session_env()
                response = httpx.post(mock_upstream.base_url + "/v1/chat/completions",
                                      json={"model": self.pair.model, "messages": []})
                response.raise_for_status()
                ctx.report_usage("already-metered", model=self.pair.model, cost_usd=1)
            return 1

    selector = ModelSelector(agent=Agent, method="random", eval_fn=lambda _, x: x,
                             dataset=[("question", None)], upload=False,
                             model_prices={"gpt-4o-mini": {"input_price": 1, "output_price": 2}},
                             models={"planner": ["gpt-4o-mini"], "solver": [ModelHarnessPair("gpt-4o-mini", "h")]})
    result = selector.select_best(show_ui=False)
    call, = result.get_best().datapoint_results[0].calls
    assert call.role == "solver" and call.source == "proxy"
    assert result.selection_cost == pytest.approx(.00002)


def test_remote_trackers_isolate_ledger_and_share_cache(daemon, mock_upstream, monkeypatch):
    """Tracker lifetime, not a public datapoint label, owns a call."""
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)
    # A CLI nested under another tracker inherits proxy variables.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    labels = dict(data_id="dp", combo_id="c", agent_id="solver")
    request = {"model": "gpt-4o-mini", "messages": []}

    with LLMTracker() as first, LLMTracker() as second, httpx.Client(trust_env=False) as client:
        with first.track(**labels):
            client.post(mock_upstream.base_url + "/v1/chat/completions", json=request).raise_for_status()
            assert second.get_records() == []
            with second.track(**labels):
                client.post(mock_upstream.base_url + "/v1/chat/completions", json=request).raise_for_status()
                assert first.get_cached_latency(**labels) == 0
                assert second.get_cached_latency(**labels) > 0
            assert first.get_usage(**labels) == {"gpt-4o-mini": (10, 5)}
            assert second.get_usage() == {"gpt-4o-mini": (10, 5)}

    assert mock_upstream.request_count == 1
    assert [record.cached for record in first.get_records()] == [False]
    assert [record.cached for record in second.get_records(**labels)] == [True]
    with first:
        assert first.get_usage(**labels) == {"gpt-4o-mini": (10, 5)}
    with httpx.Client(base_url=daemon, trust_env=False) as api:
        assert len(api.get("/records", params=labels).json()) == 2
        assert api.get("/usage", params=labels).json() == {"gpt-4o-mini": [20, 10]}
        assert api.get("/cached_latency").json()["seconds"] == second.get_cached_latency()
    first.close()
    second.close()


def test_two_selectors_with_identical_labels_share_daemon(daemon, mock_upstream, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from agentopt import ModelSelector, adapter_pair
    from agentopt.workflow_trace import existing_output_directory

    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)
    barrier = Barrier(2, timeout=45)

    class Worker:
        harness = "worker"

        def run(self, model, question):
            barrier.wait()  # Both selections started with the same record count.
            with httpx.Client(trust_env=False) as client:
                response = client.post(mock_upstream.base_url + "/v1/chat/completions",
                                       json={"model": model, "messages": [{"role": "user", "content": question}]})
                response.raise_for_status()
            barrier.wait()
            return 1

    def select(question):
        tracker = LLMTracker()
        try:
            selector = ModelSelector(method="ucb", eval_fn=lambda _, x: x, upload=False, tracker=tracker,
                                     dataset=[(question, None)], models={"solver": [adapter_pair("m", Worker())]},
                                     model_prices={"m": {"input_price": 1, "output_price": 2}})
            with existing_output_directory(tmp_path):
                result = selector.select_best(show_ui=False)
            record, = tracker.get_records()
            assert record.request_body["messages"][0]["content"] == question
            assert len(result.get_best().datapoint_results[0].calls) == 1
            assert result.selection_cost == pytest.approx(.00002)
        finally:
            tracker.close()

    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(select, ["first", "second"]))
    assert mock_upstream.request_count == 2


@pytest.mark.parametrize("host, trust_env", [
    ("127.0.0.2", False), ("[::1]", False), ("localhost.", False),
    ("127.0.0.1.example.invalid", True), ("gateway.example.invalid", True),
])
def test_control_plane_bypasses_environment_proxy_only_on_loopback(host, trust_env, monkeypatch):
    from agentopt.proxy._remote_backend import RemoteBackend

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    # No requests are sent to the illustrative non-loopback names.
    backend = RemoteBackend(f"http://{host}:9000")
    try:
        assert backend._http.trust_env is trust_env
        with httpx.Client() as caller:
            assert caller.trust_env
    finally:
        backend.close()


def test_old_daemon_cannot_silently_return_global_records():
    from agentopt.proxy._remote_backend import RemoteBackend

    requests = []

    def legacy(request):
        requests.append((request.method, request.url.path))
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    backend = RemoteBackend("http://127.0.0.1:9000")
    backend._http.close()
    backend._http = httpx.Client(transport=httpx.MockTransport(legacy))
    try:
        with pytest.raises(RuntimeError, match="Upgrade the AgentOpt daemon"):
            backend.start()
        with pytest.raises(RuntimeError, match="Upgrade the AgentOpt daemon"):
            backend.get_records()
        assert all(method == "GET" and path.startswith("/trackers/") for method, path in requests)
    finally:
        backend.close()


def test_lost_tracker_connection_closes_only_its_ports(daemon, mock_upstream, monkeypatch):
    """Simulate process exit before DELETE, with another SDK tracker and a legacy client idle."""
    from urllib.parse import urlparse

    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", daemon)

    def listening(port):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=.5):
                return True
        except OSError:
            return False

    with httpx.Client(base_url=daemon, trust_env=False) as admin, LLMTracker() as idle, LLMTracker() as lost:
        legacy = admin.post("/sessions", json={"data_id": "legacy"}).raise_for_status().json()
        try:
            with idle.track(data_id="same") as survivor:
                idle_port = urlparse(idle.get_session_env(survivor)["HTTP_PROXY"]).port
                with lost.track(data_id="same") as active:
                    lost_port = urlparse(lost.get_session_env(active)["HTTP_PROXY"]).port
                    assert listening(lost_port)
                    with httpx.Client(trust_env=False) as client:
                        client.post(mock_upstream.base_url + "/v1/chat/completions",
                                    json={"model": "gpt-4o-mini", "messages": []}).raise_for_status()
                    lost._backend._lease.close()
                    deadline = time.monotonic() + 10
                    while listening(lost_port):
                        assert time.monotonic() < deadline, "Daemon still accepts traffic for a dead owner"
                        time.sleep(.05)
                    with pytest.raises(RuntimeError, match="connection ended"):
                        with lost.track():
                            pytest.fail("The disconnected tracker opened another session")
                assert listening(idle_port) and listening(legacy["proxy_port"])
                assert not idle.get_records()
                assert lost.get_usage() == {"gpt-4o-mini": (10, 5)}
                assert len(admin.get("/records").json()) == 1
        finally:
            admin.delete("/sessions/" + legacy["session_id"]).raise_for_status()
    idle.close()
    lost.close()


def test_daemon_releases_allocated_session_on_missing_ca(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from agentopt.proxy import daemon as server

    closed = []
    backend = SimpleNamespace(open_session=lambda *args: (SimpleNamespace(session_id="created"), 31000),
                              close_session=closed.append)
    request = SimpleNamespace(app={server._BACKEND_KEY: backend, server._DEFAULT_ROUTER_KEY: None},
                              body_exists=False, match_info={})

    def missing():
        raise OSError("CA unavailable")

    monkeypatch.setattr(server, "_read_ca_pem_b64", missing)
    with pytest.raises(OSError, match="CA unavailable"):
        asyncio.run(server._create_session(request))
    assert closed == ["created"]


def test_sdk_releases_allocated_session_on_bundle_failure(monkeypatch):
    from agentopt.proxy import _remote_backend as remote

    closed = []

    def control(request):
        if request.method == "POST":
            return httpx.Response(200, json={"session_id": "created", "proxy_port": 31000, "ca_pem_b64": "Q0E="})
        if request.method == "DELETE":
            closed.append(request.url.path)
        return httpx.Response(200, headers={"X-AgentOpt-Lease": "local-test"})

    def fail(*args):
        raise OSError("bundle unavailable")

    backend = remote.RemoteBackend("http://127.0.0.1:9000")
    backend._http.close()
    backend._http = httpx.Client(transport=httpx.MockTransport(control))
    monkeypatch.setattr(remote, "_write_ca_bundle", fail)
    try:
        backend.start()
        with pytest.raises(OSError, match="bundle unavailable"):
            with backend.track():
                pytest.fail("The SDK published a session without a usable bundle")
        assert closed == ["/sessions/created"]
    finally:
        backend.close()
