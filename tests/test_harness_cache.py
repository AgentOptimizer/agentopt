"""Cache partitioning through the evaluation API and real loopback traffic."""

from contextlib import contextmanager, nullcontext
import hashlib
import json
import subprocess
import sys

import httpx
import pytest

from agentopt import LLMTracker, ModelHarnessPair
from agentopt.evaluation import _cache_scope, evaluation_scope
from agentopt.proxy.cache import CacheEntry, ResponseCache, _make_cache_key
from tests.test_daemon_e2e import _spawn_daemon, _stop_daemon, _wait_for_health
from tests.test_harness_metering import child_env, provider  # noqa: F401


@pytest.mark.parametrize("gateway", [False, True], ids=["local", "daemon"])
def test_harness_cache_identity(tmp_path, provider, gateway, monkeypatch):
    @contextmanager
    def started_tracker():
        if gateway:
            gateway_url, proc, log = _spawn_daemon(tmp_path)
        try:
            if gateway:
                _wait_for_health(gateway_url, timeout=60)
                monkeypatch.setenv("AGENTOPT_GATEWAY_URL", gateway_url)
            with LLMTracker(cache=True, cache_dir=cache_dir) as current:
                yield current
        finally:
            if gateway:
                _stop_daemon(proc, log)
                monkeypatch.delenv("AGENTOPT_GATEWAY_URL", raising=False)

    base, requests = provider
    endpoint = base + "/chat/completions?api-key=synthetic-secret&region=local"
    cache_dir = tmp_path / "cache"
    pair = ModelHarnessPair("sample", "workflow", "v1", "default")
    other = ModelHarnessPair("sample", "custom", "v1", "default")
    counter = 0

    def call(combo, hit, role=None, child=False):
        nonlocal counter
        counter += 1
        tag = f"sample-{counter}"
        before = len(requests)
        with evaluation_scope(tracker, tag, f"trial-{counter}", combo, {}) as context:
            with context.role(role) if role else nullcontext():
                if child:
                    subprocess.run(
                        [sys.executable, "-c",
                         'import httpx,sys; httpx.post(sys.argv[1],json={"model":"sample"}).raise_for_status()',
                         endpoint],
                        cwd=tmp_path, env=child_env(tmp_path), check=True, timeout=45,
                    )
                else:
                    client.post(endpoint, json={"model": "sample"}).raise_for_status()
        (record,) = tracker.get_records(data_id=tag)
        assert record.cached is hit, (combo, role, child)
        assert "synthetic-secret" not in record.request_url and "region=local" in record.request_url
        assert len(requests) - before == int(not hit)

    with httpx.Client(trust_env=False) as client:
        with started_tracker() as tracker:
            call({"solver": "sample"}, False)
            call({"solver": pair}, False, "solver")
            call({"solver": other}, False, "solver", child=True)
            call({"solver": other}, True, "solver")
            call({"solver": pair, "judge": other}, True, "solver", child=True)
            if not gateway:
                call({"reviewer": "sample"}, True, "reviewer")
                call({"solver": pair}, True)
            call({"solver": pair, "judge": other}, False)
            tracker.flush_cache()

        with started_tracker() as tracker:
            call({"solver": pair, "judge": pair}, True, "solver")
            call({"judge": other, "solver": pair}, True)
            call({"solver": pair, "judge": pair}, False)


def test_cache_scope_uses_public_identity():
    pair = ModelHarnessPair("sample", "workflow", "v1", "default")
    reference = _cache_scope({"solver": pair})
    assert reference is not None
    assert _cache_scope({"solver": "sample"}) is None
    assert _cache_scope({"reviewer": pair}) != reference
    for candidate in (
        ModelHarnessPair("other", "workflow", "v1", "default"),
        ModelHarnessPair("sample", "custom", "v1", "default"),
        ModelHarnessPair("sample", "workflow", "v2", "default"),
        ModelHarnessPair("sample", "workflow", "v1", "new"),
    ):
        assert _cache_scope({"solver": candidate}) != reference


def test_put_during_flush_survives_reopen(tmp_path, monkeypatch):
    cache = ResponseCache(cache_dir=tmp_path, flush_interval=0)
    old = CacheEntry(b"first")
    cache.put("shared", old)

    def snapshot():
        # A second response arrives after the current snapshot was taken.
        cache.put("shared", CacheEntry(b"second"))
        return CacheEntry.to_dict(old)

    monkeypatch.setattr(old, "to_dict", snapshot)
    cache.flush()
    cache.close()
    assert ResponseCache(tmp_path, flush_interval=0).get("shared").response_bytes == b"second"


@pytest.mark.parametrize("failure", ["transient", "persistent", "unrelated"])
def test_wal_setup_retries_only_busy_and_closes_failed_connections(tmp_path, monkeypatch, failure):
    import sqlite3
    from types import SimpleNamespace

    from agentopt.proxy import cache as module

    real_connect = sqlite3.connect
    opened, closed, waits = [], [], []

    class Connection(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == "PRAGMA journal_mode=WAL" and (failure != "transient" or len(opened) == 1):
                exc = sqlite3.OperationalError("WAL setup failed")
                exc.sqlite_errorcode = sqlite3.SQLITE_IOERR if failure == "unrelated" else sqlite3.SQLITE_BUSY
                raise exc
            return super().execute(sql, *args)

        def close(self):
            closed.append(self)
            return super().close()

    def connect(*args, **kwargs):
        db = real_connect(*args, factory=Connection, **kwargs)
        opened.append(db)
        return db

    def sleep(delay):
        waits.append(delay)
        assert sum(waits) <= 5.001 and len(waits) < 100

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: sum(waits), sleep=sleep))
    monkeypatch.setattr(sqlite3, "connect", connect)
    if failure == "transient":
        cache = ResponseCache(tmp_path, flush_interval=0)
        cache.put("ok", CacheEntry(b"saved"))
        cache.close()
        assert ResponseCache(tmp_path, flush_interval=0).get("ok").response_bytes == b"saved"
        assert len(waits) == 1
    else:
        with pytest.raises(sqlite3.OperationalError, match="WAL setup failed"):
            ResponseCache(tmp_path, flush_interval=0)
        assert bool(waits) is (failure == "persistent")
    assert opened == closed


def test_disk_cache_skips_corrupt_entries(tmp_path):
    cache = ResponseCache(tmp_path, flush_interval=0)
    cache.put("ok", CacheEntry(b"good"))
    cache.close()
    conn = cache._connect()
    try:
        conn.executemany("INSERT INTO cache VALUES (?, ?)", [
            ("wrong type", "null"),
            ("not base64", '{"response_bytes_b64":"%%%"}'),
            ("bad headers", '{"response_bytes_b64":"YQ==","response_headers":[]}'),
            ("bad latency", '{"response_bytes_b64":"YQ==","latency_seconds":-1}'),
            ("boolean latency", '{"response_bytes_b64":"YQ==","latency_seconds":true}'),
            ("deep payload", "[" * 5000 + "]" * 5000),
        ])
        conn.commit()
    finally:
        conn.close()
    reopened = ResponseCache(tmp_path, flush_interval=0)
    assert len(reopened) == 1
    assert reopened.get("ok").response_bytes == b"good"


def test_tracker_cache_thread_follows_tracker_lifetime(tmp_path):
    tracker = LLMTracker(cache=True, cache_dir=tmp_path)
    cache = tracker._backend._response_cache
    assert cache._flush_thread is None
    for _ in range(2):
        with tracker:
            assert cache._flush_thread.is_alive()
        assert cache._flush_thread is None


def test_cache_separates_cookie_and_deferred_httpx_auth(tmp_path):
    seen = []

    def reply(request):
        seen.append((request.headers.get("cookie"), bool(request.headers.get("authorization"))))
        return httpx.Response(200, headers={"Set-Cookie": "credential=secret; Max-Age=0",
                                            "X-Api-Key": "sensitive"},
                              json={"usage": {"prompt_tokens": 12, "completion_tokens": 4},
                                    "sequence": len(seen)})

    with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track():
        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            def send(**kwargs):
                return client.post("https://fixture.invalid/v1/chat/completions",
                                   json={"model": "m"}, **kwargs)

            assert send().json()["sequence"] == 1
            assert send(auth=("test", "local")).json()["sequence"] == 2
            assert send(headers={"Cookie": "session=first"}).json()["sequence"] == 3
            assert send(headers={"Cookie": "session=second"}).json()["sequence"] == 4
            replay = send(headers={"Cookie": "session=first"})
            assert replay.json()["sequence"] == 3
            assert "set-cookie" not in replay.headers and "x-api-key" not in replay.headers
            assert send().json()["sequence"] == 1
        assert [r.cached for r in tracker.get_records()] == [False, False, False, False, True, True]

    data = (tmp_path / "cache.db").read_bytes()
    assert all(value not in data for value in (b"credential=secret", b"sensitive", b"session=first"))


def test_httpx_request_hook_changes_account(tmp_path):
    seen = []

    def inject(request):
        request.headers["Authorization"] = "Bearer synthetic-" + account

    def reply(request):
        seen.append(request.headers["Authorization"])
        return httpx.Response(200, json={"reply": seen[-1][-1],
                                         "usage": {"prompt_tokens": 9, "completion_tokens": 3}})

    with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track():
        with httpx.Client(transport=httpx.MockTransport(reply),
                          event_hooks={"request": [inject]}) as client:
            for account in ("A", "B"):
                response = client.post("https://fixture.invalid/v1/chat/completions", json={"model": "m"})
                assert response.json()["reply"] == account
        assert seen == ["Bearer synthetic-A", "Bearer synthetic-B"]
        assert not any(record.cached for record in tracker.get_records())


def test_cache_reopen_discards_partial_streams_only(tmp_path):
    cache = ResponseCache(tmp_path, flush_interval=0)
    partial = b'data: {"choices":[{"finish_reason":null}],"usage":{"prompt_tokens":9,"completion_tokens":3}}\n\n'
    final = b'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":5}}\n\n'
    cache.put("partial", CacheEntry(partial))
    cache.put("whole", CacheEntry(partial + final))
    cache.close()
    reopened = ResponseCache(tmp_path, flush_interval=0)
    assert reopened.get("partial") is None
    assert reopened.get("whole").response_bytes == partial + final


@pytest.mark.parametrize("version", ["response-v2", "response-v3"])
def test_anonymous_call_never_replays_a_pre_upgrade_authenticated_hook_response(tmp_path, version):
    url = "https://fixture.invalid/v1/chat/completions"
    body = {"model": "sample"}
    previous_key = json.dumps([version, url, body, {"accept": "*/*"}], sort_keys=True)
    usage = {"prompt_tokens": 2, "completion_tokens": 1}
    cache = ResponseCache(tmp_path, flush_interval=0)
    cache.put(hashlib.sha256(previous_key.encode()).hexdigest(),
              CacheEntry(json.dumps({"answer": "private", "usage": usage}).encode()))
    cache.close()

    def anonymous(request):
        return httpx.Response(200, json={"answer": "public", "usage": usage})

    for hit in (False, True):
        with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track():
            with httpx.Client(transport=httpx.MockTransport(anonymous)) as client:
                assert client.post(url, json=body).json()["answer"] == "public"
            record, = tracker.get_records()
            assert record.cached is hit


@pytest.mark.parametrize("name", ["X-Access-Token", "X-Amz-Security-Token"])
def test_provider_session_credentials_vary_and_are_never_replayed(name):
    account_a = httpx.Headers({name: "local-a"})
    account_b = httpx.Headers({name: "local-b"})
    body = {"model": "m", "input": "same"}
    assert _make_cache_key(body, headers=account_a) != _make_cache_key(body, headers=account_b)
    assert CacheEntry(b"ok", {name: "local-a"}).response_headers == {}


def test_credential_urls_redacted_only_when_recording(tmp_path):
    from agentopt.proxy.daemon import record_to_dict

    seen = []

    def reply(request):
        seen.append((request.url.username, request.url.password, request.url.params.get("key")))
        if request.url.params.get("key") == "synthetic-failure":
            raise httpx.ReadTimeout(f"timeout for {request.url}")
        return httpx.Response(200, json={"usage": {"prompt_tokens": 4, "completion_tokens": 1},
                                         "number": len(seen)})

    endpoint = "https://synthetic-user:synthetic-pass@[::1]:4021/v1beta/models/gemini:generateContent"
    with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track():
        with httpx.Client(transport=httpx.MockTransport(reply), trust_env=False) as client:
            def send(account):
                return client.post(
                    endpoint + f"?key=synthetic-{account}&api-Key=synthetic-b&%61pi_key=synthetic-c"
                    "&access_token=synthetic-d&safe=A%2BB&safe=next&token_count=72&max_tokens=25",
                    json={"contents": ["same"]},
                )

            assert [send(account).json()["number"] for account in ("first", "second", "first")] == [1, 2, 1]
            with pytest.raises(httpx.ReadTimeout):
                send("failure")
        rows = tracker.get_records()
        assert [r.cached for r in rows] == [False, False, True, False]
        assert seen == [("synthetic-user", "synthetic-pass", f"synthetic-{name}")
                        for name in ("first", "second", "failure")]
        for row in rows:
            assert row.request_url.startswith("https://[::1]:4021/v1beta/models/gemini:generateContent?")
            assert row.request_url.endswith("safe=A%2BB&safe=next&token_count=72&max_tokens=25")
            assert row.model == "gemini"
            assert "synthetic-" not in json.dumps(record_to_dict(row))
    assert b"synthetic-" not in (tmp_path / "cache.db").read_bytes()


def test_gateway_headers_partition_same_request_and_are_not_replayed(tmp_path):
    names = ("apikey", "Ocp-Apim-Subscription-Key", "CF-AIG-Authorization",
             "X-Goog-User-Project", "X-Workspace", "X-Customer-Partition")
    calls = []

    def provider(request):
        key = json.loads(request.content)["model"]
        account = request.headers[key][-1]
        calls.append((key, account))
        headers = {key: "sensitive-reply-" + account, "X-Session-Secret": "sensitive-reply-session"}
        if key in ("X-Workspace", "X-Customer-Partition"):
            headers["VaRy"] = key.swapcase()
        return httpx.Response(200, headers=headers,
                              json={"account": account, "usage": {"prompt_tokens": 3, "completion_tokens": 2}})

    with httpx.Client(transport=httpx.MockTransport(provider)) as client:
        for iteration in range(2):
            with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track():
                for key in names:
                    for i, account in enumerate("ABA"):
                        response = client.post("https://fixture.invalid/v1/chat/completions", json={"model": key},
                                               headers={key.swapcase() if i == 2 else key: "sensitive-request-" + account,
                                                        "traceparent": f"trace-{iteration}-{i}",
                                                        "x-request-id": f"request-{iteration}-{i}",
                                                        "x-stainless-retry-count": str(i)})
                        assert response.json()["account"] == account
                        if iteration or i == 2:
                            assert key not in response.headers and "X-Session-Secret" not in response.headers
                assert [r.cached for r in tracker.get_records()] == [bool(iteration), bool(iteration), True] * len(names)
    assert len(calls) == len(names) * 2
    assert b"sensitive-" not in (tmp_path / "cache.db").read_bytes()


def test_cache_bypasses_storage_restrictions_and_unkeyed_variants(tmp_path):
    import sqlite3
    from contextlib import closing

    cases = [
        ({"Cache-Control": "no-store"}, {}),
        ({"cache-control": "no-cache"}, {}),
        ({"Pragma": "no-cache"}, {}),
        ({}, {"Cache-Control": "private"}),
        ({}, [("Cache-Control", "public"), ("Cache-Control", "NO-STORE")]),
        ({}, {"cAcHe-CoNtRoL": "private, No-StOrE"}),
        ({}, {"Cache-Control": "max-age=0"}),
        ({}, {"Vary": "*"}),
        ({}, {"vary": "Accept, X-Request-ID"}),
        ({}, [("Vary", "X-Workspace"), ("Vary", "Traceparent")]),
    ]
    attempts = []

    def provider(request):
        attempts.append(request)
        return httpx.Response(200, headers=response_headers,
                              json={"usage": {"prompt_tokens": 1, "completion_tokens": 2}})

    with httpx.Client(transport=httpx.MockTransport(provider)) as client:
        with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track():
            for i, (request_headers, response_headers) in enumerate(cases):
                for _ in range(2):
                    client.post("https://fixture.invalid/v1/chat/completions", json={"model": str(i)},
                                headers=request_headers).raise_for_status()
            assert len(tracker.get_records()) == len(attempts) == len(cases) * 2
            assert not any(r.cached for r in tracker.get_records())
    with closing(sqlite3.connect(tmp_path / "cache.db")) as db:
        assert db.execute("SELECT count(*) FROM cache").fetchone() == (0,)


def test_request_no_store_bypasses_an_existing_hit_without_replacing_it(tmp_path):
    attempts = []

    def provider(request):
        attempts.append(request)
        return httpx.Response(200, json={"sequence": len(attempts),
                                        "usage": {"prompt_tokens": 1, "completion_tokens": 2}})

    with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track():
        with httpx.Client(transport=httpx.MockTransport(provider)) as client:
            def ask(headers):
                return client.post("https://fixture.invalid/v1/chat/completions", json={"model": "m"},
                                   headers=headers).json()["sequence"]
            assert [ask({}), ask({"Cache-Control": "NO-STORE"}), ask({})] == [1, 2, 1]
            assert [r.cached for r in tracker.get_records()] == [False, False, True]


def test_repeated_credential_header_values_are_not_folded_into_one():
    request = {"model": "m"}
    split = httpx.Headers([("X-Custom-Account", "alpha"), ("x-custom-account", "beta")])
    joined = httpx.Headers({"X-Custom-Account": "alpha, beta"})
    assert _make_cache_key(request, headers=split) != _make_cache_key(request, headers=joined)
    assert _make_cache_key(request, headers={"X-APIKey": "a"}) == _make_cache_key(request, headers={"x-apikey": "a"})
    assert _make_cache_key(request, headers={"X-APIKey": "a"}) != _make_cache_key(request, headers={"x-apikey": "b"})


def test_proxy_keeps_gateway_partitions_and_bypasses_no_store():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from mitmproxy import http

    from agentopt.proxy.mitm_addon import AgentoptAddon
    from agentopt.proxy.providers import ProviderRegistry

    recorder = Mock()
    recorder.record.return_value = True
    cache = ResponseCache()
    addon = AgentoptAddon(SimpleNamespace(cache_scope="solver"), ProviderRegistry(), recorder, cache)
    endpoint = "https://fixture.invalid/v1/chat/completions"
    calls = []

    def send(workspace, *, request_private=False, response_private=False):
        request = http.Request.make("POST", endpoint, b'{"model":"m"}', {"X-Workspace": workspace})
        if request_private:
            request.headers.add("Cache-Control", "no-store")
        flow = SimpleNamespace(request=request, metadata={}, response=None)
        addon.request(flow)
        if flow.response is None:
            calls.append(workspace)
            flow.response = http.Response.make(200, str(len(calls)).encode(),
                                               {"Vary": "X-Workspace", "apikey": "private"})
            if response_private:
                flow.response.headers.add("Cache-Control", "public")
                flow.response.headers.add("cache-control", "no-store")
        else:
            assert "apikey" not in flow.response.headers
        addon.response(flow)
        return flow.response.content

    assert send("A") == b"1"
    assert send("B") == b"2"
    assert send("A", request_private=True) == b"3"
    assert send("A") == b"1"
    assert send("C", response_private=True) == b"4"
    assert send("C") == b"5"
    assert calls == ["A", "B", "A", "C", "C"]
    assert [c.kwargs["cached"] for c in recorder.record.call_args_list] == [False, False, False, True, False, False]
    assert len(cache) == 3


@pytest.mark.parametrize("redirect", [False, True], ids=["transport-auth", "redirect-cookie"])
def test_cache_does_not_store_late_auth_under_initial_request(tmp_path, redirect):
    def provider(request):
        if redirect:
            if request.url.host == "gateway.invalid":
                return httpx.Response(307, headers={"Location": "https://model.invalid/v1/chat/completions"})
            identity = request.headers["cookie"].split("=")[-1]
        else:
            # A transport can add authentication after HTTPX dispatch.
            request.headers["CF-AIG-Authorization"] = account
            identity = request.headers["CF-AIG-Authorization"]
        return httpx.Response(200, json={"identity": identity,
                                         "usage": {"prompt_tokens": 3, "completion_tokens": 1}})

    with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track():
        for account in "ABA":
            with httpx.Client(follow_redirects=True, transport=httpx.MockTransport(provider)) as client:
                client.cookies.set("identity", account, domain="model.invalid")
                reply = client.post("https://gateway.invalid/v1/chat/completions", json={"model": "m"})
                assert reply.json()["identity"] == account
        assert [r.cached for r in tracker.get_records()] == [False] * 3
        assert all(r.prompt_tokens == 3 and r.completion_tokens == 1 for r in tracker.get_records())
