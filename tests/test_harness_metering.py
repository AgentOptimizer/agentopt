"""Offline receipts and process isolation. No external model endpoints."""
import asyncio
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import httpx
import pytest

from agentopt import LLMTracker, ModelSelector, adapter_pair
from agentopt.proxy.usage import extract_usage, extract_usage_streaming, UsageExtractionError


@pytest.fixture
def provider():
    requests = []

    class LocalModel(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            model = body["model"]
            usage = {"prompt_tokens": 100, "completion_tokens": 20,
                     "prompt_tokens_details": {"cached_tokens": 80},
                     "completion_tokens_details": {"reasoning_tokens": 12}}
            self.send_response(200)
            if body.get("stream"):
                assert body["stream_options"]["include_usage"]
                frames = [
                    {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                    {"choices": [], "usage": usage},
                ]
                wire = "".join("data: " + json.dumps({"id": "test", "model": model, **f}) + "\n\n"
                               for f in frames) + "data: [DONE]\n\n"
                self.send_header("Content-Type", "text/event-stream")
            else:
                wire = json.dumps({"model": model, "usage": usage, "answer": "OK"})
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(wire)))
            self.end_headers()
            self.wfile.write(wire.encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), LocalModel) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join(timeout=5)


def child_env(tmp_path):
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "COMSPEC", "PATHEXT", "WINDIR", "TEMP", "TMP")
           if k in os.environ}
    env.update(HOME=str(tmp_path), USERPROFILE=str(tmp_path), NO_PROXY="", no_proxy="")
    return env


@pytest.mark.skipif(not os.getenv("AGENTOPT_TEST_PI"), reason="Set AGENTOPT_TEST_PI to the Pi CLI entry point")
def test_real_pi_cli_local_provider(tmp_path, provider):
    url, requests = provider
    env = child_env(tmp_path)
    env.update(PI_OFFLINE="1", PI_CODING_AGENT_DIR=str(tmp_path))
    config = {"providers": {"fixture": {"api": "openai-completions", "baseUrl": url,
               "apiKey": "local-only", "models": [{"id": "sample"}]}}}
    (tmp_path / "models.json").write_text(json.dumps(config))

    class Pi:
        harness = "pi"

        def run(self, model, question):
            cmd = ["node", os.environ["AGENTOPT_TEST_PI"], "--offline", "--no-session", "--no-tools",
                   "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-context-files",
                   "--provider", "fixture", "--model", model, "-p", question]
            proc = subprocess.run(cmd, cwd=tmp_path, env=env, text=True, capture_output=True, timeout=60)
            assert proc.returncode == 0, proc.stderr
            return proc.stdout.strip()

    result = select(Pi(), "sample")
    assert len(requests) == 1 and requests[0]["model"] == "sample"
    point, = result.get_best().datapoint_results
    assert point.score == 1
    assert point.calls[0].token_details == {"cache_read": 80, "reasoning": 12}
    assert result.selection_cost == pytest.approx((20*2 + 80*.5 + 8*5 + 12*7)/1e6)


RATES = {"input_price": 2, "output_price": 5, "cache_read_price": .5, "reasoning_price": 7}


def select(harness, name="sample", **kwargs):
    selector = ModelSelector(models={"solver": [adapter_pair(name, harness)]},
                             dataset=[("Say OK", "OK")], eval_fn=lambda a, b: a == b,
                             tracker=LLMTracker(cache=False), model_prices={name: RATES},
                             checkpoint_path=kwargs.pop("checkpoint_path", None), upload=False, **kwargs)
    return selector.select_best(show_ui=False, parallel=False)


@pytest.mark.skipif(not shutil.which("curl"), reason="curl CLI required")
def test_concurrent_nested_subagents(tmp_path, provider):
    url, requests = provider
    # Parent -> Python worker -> curl. The grandchild inherits only the
    # environment supplied by the actual role session. No manual reports.
    worker = ("import subprocess,sys;subprocess.run(sys.argv[1:],check=True)")
    env = child_env(tmp_path)

    async def run(tracker, i):
        with tracker.track(data_id=f"q{i}", combo_id="test", agent_id=f"role{i}"):
            body = json.dumps({"model": f"helper{i}"})
            command = [sys.executable, "-c", worker, shutil.which("curl"), "--fail", "--silent",
                       "--show-error", "--data-binary", body, "-H", "Content-Type: application/json",
                       url + "/chat/completions"]
            proc = await asyncio.to_thread(subprocess.run, command, env=env, cwd=tmp_path,
                                           capture_output=True, text=True, timeout=30, check=True)
            assert json.loads(proc.stdout)["answer"] == "OK"

    async def concurrent(tracker):
        await asyncio.gather(*(run(tracker, i) for i in range(4)))

    with LLMTracker(cache=False) as tracker:
        asyncio.run(concurrent(tracker))
        assert len(requests) == 4
        for i in range(4):
            r, = tracker.get_records(data_id=f"q{i}")
            assert (r.model, r.agent_id, r.prompt_tokens, r.completion_tokens) == (f"helper{i}", f"role{i}", 100, 20)
    assert "HTTP_PROXY" not in env



def test_cache_write_lifetimes_and_anthropic_stream_parity():
    from agentopt.model_price import token_charge
    usage = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 800,
             "cache_creation_input_tokens": 100,
             "cache_creation": {"ephemeral_5m_input_tokens": 70, "ephemeral_1h_input_tokens": 30}}
    regular = extract_usage(json.dumps({"model": "m", "usage": usage}).encode())
    frames = [{"type": "message_start", "message": {"usage": {**usage, "output_tokens": 0}}},
              {"type": "message_delta", "usage": {"output_tokens": 20}}]
    stream = extract_usage_streaming(b"".join(b"data: " + json.dumps(f).encode() + b"\n\n" for f in frames),
                                     {"model": "m"}, "/v1/messages")
    for receipt in [regular, stream]:
        assert (receipt.prompt_tokens, receipt.completion_tokens) == (1000, 20)
        assert receipt.token_details == {"cache_read": 800, "cache_write": 100,
                                         "cache_write_5m": 70, "cache_write_1h": 30}
        prices = {"m": {**RATES, "cache_write_5m_price": 3, "cache_write_1h_price": 4}}
        charge = token_charge("m", 1000, 20, receipt.token_details, prices)
        assert float(charge) == pytest.approx((100*2 + 800*.5 + 70*3 + 30*4 + 20*5)/1e6)
        assert float(token_charge("m", 1000, 20, receipt.token_details, {"m": (2, 5)})) == pytest.approx(.0021)


def test_empty_cache_creation_is_missing_and_explicit_zero_is_preserved():
    usage = {"input_tokens": 10, "output_tokens": 5, "cache_creation": {}}
    assert extract_usage(json.dumps({"usage": usage}).encode(), "m").token_details == {}
    usage["cache_creation"]["ephemeral_5m_input_tokens"] = 0
    assert extract_usage(json.dumps({"usage": usage}).encode(), "m").token_details == {
        "cache_write_5m": 0, "cache_write": 0}


def test_split_cache_receipts_are_combined_once():
    frames = [{"type": "message_start", "message": {"usage": {"input_tokens": 100}}},
              {"usage": {"cache_read_input_tokens": 800}},
              {"usage": {"cache_creation": {"ephemeral_5m_input_tokens": 70}}},
              {"usage": {"cache_creation": {"ephemeral_1h_input_tokens": 30}}},
              {"type": "message_delta", "usage": {"output_tokens": 20}}]
    wire = b"".join(b"data: " + json.dumps(f).encode() + b"\n\n" for f in frames)
    receipt = extract_usage_streaming(wire * 2, {"model": "m"}, "/v1/messages")
    assert (receipt.prompt_tokens, receipt.completion_tokens) == (1000, 20)
    assert receipt.token_details == {"cache_read": 800, "cache_write": 100,
                                     "cache_write_5m": 70, "cache_write_1h": 30}


def test_nested_responses_and_gemini_usage_do_not_double_count():
    usage = {"input_tokens": 30, "output_tokens": 12, "input_tokens_details": {"cached_tokens": 25},
             "output_tokens_details": {"reasoning_tokens": 10}}
    event = {"type": "response.completed", "response": {"usage": usage}}
    frame = b"data: " + json.dumps(event).encode() + b"\n\n"
    records = [
        extract_usage_streaming(frame * 2, {"model": "m"}, "/v1/responses"),
        extract_usage(json.dumps([{"usageMetadata": {"promptTokenCount": 30, "cachedContentTokenCount": 25,
                              "candidatesTokenCount": 2, "thoughtsTokenCount": 10}}]).encode(), "m"),
    ]
    for receipt in records:
        assert receipt.token_details == {"cache_read": 25, "reasoning": 10}
        assert (receipt.prompt_tokens, receipt.completion_tokens) == (30, 12)
    usage["input_tokens_details"]["cached_tokens"] = -1
    with pytest.raises(UsageExtractionError):
        extract_usage(json.dumps({"usage": usage}).encode(), "m")


def test_mixed_receipts_checkpoint_and_retry(provider, tmp_path):
    url, requests = provider

    class Mixed:
        harness = "mixed"

        def run(self, model, question, context):
            with httpx.Client(trust_env=False) as client:
                client.post(url + "/chat/completions", json={"model": model}).raise_for_status()
            context.report_usage("duplicate", model=model, cost_usd=1)
            for _ in range(2):
                context.report_usage("separate", model=model, cost_usd=.003, unproxied=True)
            return "OK"

    for _ in range(2):
        result = select(Mixed(), checkpoint_id="mixed", checkpoint_path=tmp_path / "mixed.db")
        dp, = result.get_best().datapoint_results
        assert [r.source for r in dp.calls] == ["proxy", "manual"]
        assert dp.input_tokens == {"sample": 100}
        assert dp.deployment_cost_usd == pytest.approx(.003204)
        assert result.selection_cost == pytest.approx(.003204)
    assert len(requests) == 1


@pytest.mark.parametrize("receipt", [True, False])
def test_http_timeout_and_retry_survive_checkpoint(receipt, tmp_path):
    attempts = []

    def provider(request):
        attempts.append(1)
        payload = {"usage": {"input_tokens": 100, "output_tokens": 10}}
        if len(attempts) == 1:
            return httpx.Response(504, json=payload if receipt else {})
        return httpx.Response(200, json=payload)

    class Retry:
        harness = "retry"

        def run(self, model, question):
            with httpx.Client(transport=httpx.MockTransport(provider)) as client:
                for _ in range(2):
                    if client.post("https://local.invalid/v1/messages", json={"model": model}).is_success:
                        return "OK"

    for _ in range(2):
        result = select(Retry(), checkpoint_id="retry", checkpoint_path=tmp_path / "retry.db",
                        max_search_cost_usd=1)
        dp, = result.get_best().datapoint_results
        assert [r.status_code for r in dp.calls] == ([504, 200] if receipt else [200])
        assert result.selection_cost == pytest.approx(.0005 if receipt else .00025)
        assert result.unmeasured_failed_attempts == int(not receipt)
    assert len(attempts) == 2


@pytest.mark.parametrize("received", [True, False])
@pytest.mark.parametrize("buffered", [True, False])
@pytest.mark.parametrize("event_stream", [True, False])
def test_stream_read_timeout_after_receipt(received, buffered, event_stream):
    class Interrupted(httpx.SyncByteStream):
        def __iter__(self):
            if not event_stream:
                yield b'{"usage":{"prompt_tokens":80,"completion_tokens":10}}' if received else b'{"usage":'
            elif received:
                yield b'data: {"choices":[],"usage":{"prompt_tokens":80,"completion_tokens":10}}\n\n'
            else:
                yield b'data: {"choices":[{}],"usage":{"prompt_tokens":80,"completion_tokens":0}}\n\n'
            raise httpx.ReadTimeout("simulated disconnect")

    def reply(request):
        body = json.loads(request.content)
        assert body.get("stream_options", {}).get("include_usage", False) == event_stream
        return httpx.Response(200, stream=Interrupted())

    with LLMTracker(cache=False) as tracker, tracker.track(data_id="timeout", combo_id="one"):
        with httpx.Client(transport=httpx.MockTransport(reply)) as client, pytest.raises(httpx.ReadTimeout):
            endpoint = "https://local.invalid/v1/chat/completions"
            if buffered:
                client.post(endpoint, json={"model": "m", "stream": event_stream})
                pytest.fail("expected timeout")
            with client.stream("POST", endpoint, json={"model": "m", "stream": event_stream}):
                pytest.fail("expected timeout")
        record, = tracker.get_records(data_id="timeout")
        assert record.transport_charge_unknown == (not received)
        assert record.usage_measured == received
        if received:
            assert (record.prompt_tokens, record.completion_tokens) == (80, 10)


@pytest.mark.parametrize("receipt", [True, False])
@pytest.mark.parametrize("event_stream", [True, False])
def test_cancelled_stream_records_attempt_and_preserves_gzip_receipt(receipt, event_stream):
    async def run():
        reading = asyncio.Event()

        class Pending(httpx.AsyncByteStream):
            async def __aiter__(self):
                if receipt:
                    body = b'{"choices":[],"usage":{"prompt_tokens":80,"completion_tokens":10}}'
                    yield gzip.compress(b"data: " + body + b"\n\n" if event_stream else body)
                reading.set()
                await asyncio.Event().wait()

        def reply(request):
            return httpx.Response(200, stream=Pending(), headers={"Content-Encoding": "gzip"})

        with LLMTracker(cache=False) as tracker, tracker.track(data_id="cancel", combo_id="one"):
            async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
                task = asyncio.create_task(client.post(
                    "https://local.invalid/v1/chat/completions", json={"model": "m", "stream": event_stream},
                ))
                await asyncio.wait_for(reading.wait(), timeout=5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            record, = tracker.get_records(data_id="cancel")
            assert record.status_code == 0
            assert record.transport_charge_unknown == (not receipt)
            assert record.usage_measured == receipt
            if receipt:
                assert (record.prompt_tokens, record.completion_tokens) == (80, 10)

    asyncio.run(run())


def test_cli_timeout_preserves_earlier_receipt_and_unknown_balance(provider, tmp_path, monkeypatch):
    url, requests = provider
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    class Timeout:
        harness = "timeout"

        def run(self, model, question):
            with httpx.Client(trust_env=False) as client:
                client.post(url + "/chat/completions", json={"model": model})
            raise subprocess.TimeoutExpired("local-test", 1)

    for _ in range(2):
        result = select(Timeout(), max_search_cost_usd=.1,
                        checkpoint_id="timeout", checkpoint_path=tmp_path / "timeout.db")
        assert result.unmeasured_failed_attempts == 1
        assert result.selection_cost == pytest.approx(.000204)
        assert result.stop_reason == "search_cost_unknown"
    assert len(requests) == 1
    ledger, = [event for p in tmp_path.rglob("*.jsonl") for event in map(json.loads, p.read_text().splitlines())
               if event["event"] == "usage_ledger"]
    assert ledger["charge_incomplete"] and ledger["known_charge_usd"] == pytest.approx(.000204)



def test_parallel_agent_tree_automatic_attribution(provider):
    """A parent and concurrent children share a model and must keep their own roles."""
    from agentopt import ModelHarnessPair, current_evaluation

    url, requests = provider

    class Workflow:
        def __init__(self, models):
            self.models = models

        async def run(self, question):
            ctx = current_evaluation()

            async def ask(role):
                with ctx.role(role):
                    async with httpx.AsyncClient(trust_env=False) as client:
                        response = await client.post(url + "/chat/completions",
                                                     json={"model": "sample", "task": question, "role": role})
                        response.raise_for_status()
                    if role == "planner":
                        await asyncio.gather(ask("solver"), ask("reviewer"))
                    elif role == "solver":
                        await ask("helper")
                    return response.json()["answer"]

            return await ask("planner")

    roles = ["planner", "solver", "reviewer", "helper"]
    model = ModelHarnessPair("sample", "workflow")
    selector = ModelSelector(agent=Workflow, models={role: [model] for role in roles},
                             dataset=[("q1", "OK"), ("q2", "OK")], eval_fn=lambda a, b: a == b,
                             tracker=LLMTracker(cache=False), model_prices={"sample": RATES},
                             batch_size=2, checkpoint_path=None, upload=False)
    result = selector.select_best(parallel=True, max_concurrent=2, warm_start_max_concurrent=2, show_ui=False)
    assert sorted((r["task"], r["role"]) for r in requests) == sorted(
        (q, role) for q in ("q1", "q2") for role in roles)
    assert result.selection_cost == pytest.approx(8*.000204)
    for point in result.get_best().datapoint_results:
        assert sorted(call.role for call in point.calls) == sorted(roles)
        assert point.input_tokens == {"sample": 400}
        assert point.output_tokens == {"sample": 80}
        assert all(c.token_details["cache_read"] == 80 for c in point.calls)


def test_no_final_receipt_after_initial_usage():
    start = b'data: {"type":"message_start","message":{"usage":{"input_tokens":30,"output_tokens":1}}}\n\n'
    for tail in (b"", b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n'):
        with pytest.raises(UsageExtractionError):
            extract_usage_streaming(start + tail, {"model": "m"}, "/v1/messages")


def test_checkpoint_receipt_integrity_and_resumed_upload(provider, tmp_path):
    import sqlite3
    from agentopt import SharingOptions
    from agentopt.model_selection.checkpoint import CheckpointError
    from agentopt.submission_api import _initialize, _receive

    url, requests = provider

    class Local:
        harness = "local"
        harness_config_id = "default"

        def run(self, model, question):
            with httpx.Client(trust_env=False) as client:
                response = client.post(url + "/chat/completions", json={"model": model})
            return response.json()["answer"]

    path = tmp_path / "checkpoint.db"
    receiver = tmp_path / "receiver.db"
    _initialize(receiver)
    for _ in range(2):
        result = select(Local(), checkpoint_id="stable", checkpoint_path=path, sharing=SharingOptions(True, False))
        doc = result.build_submission(name="test")
        point, = doc["numerical_results"][0]["datapoints"]
        assert point["token_details"]["sample"] == {"cache_read": 80, "reasoning": 12}
        assert doc["run"]["selection_cost_usd"] == pytest.approx(.000204)
        assert _receive(receiver, json.dumps(doc).encode())[0] == 201
    assert len(requests) == 1
    with sqlite3.connect(path) as db:
        cell = json.loads(db.execute("SELECT data FROM cells").fetchone()[0])
        # Audio does not change the configured price. Repricing alone cannot detect this corruption.
        cell["datapoint"]["calls"][0]["token_details"]["output_audio"] = 200
        db.execute("UPDATE cells SET data=?", (json.dumps(cell),))
    with pytest.raises(CheckpointError):
        select(Local(), checkpoint_id="stable", checkpoint_path=path)
    assert len(requests) == 1


@pytest.mark.parametrize("stream", [True, False])
def test_missing_usage_diagnostics_keep_provider_payload_and_url_private(caplog, stream):
    marker = "PRIVATE_PROVIDER_MESSAGE"
    url = "https://fixture.invalid/v1/messages?key=PRIVATE_QUERY"
    with LLMTracker(cache=False) as tracker, tracker.track(data_id="private", combo_id="check"):
        transport = httpx.MockTransport(lambda _: httpx.Response(200, content=marker.encode()))
        with httpx.Client(transport=transport) as client:
            client.post(url, json={"model": "fixture", "stream": stream})
        record, = tracker.get_records(data_id="private")
        assert record.usage_unavailable
        assert "fixture.invalid" in caplog.text
        assert "PRIVATE_QUERY" not in caplog.text + record.error
        assert marker not in caplog.text + record.error


def test_invalid_usage_is_not_cached_or_treated_as_a_charge():
    receipts = [{"audio_tokens": 12}, {"audio_tokens": 2}]

    def provider(request):
        return httpx.Response(200, json={"usage": {"prompt_tokens": 10, "completion_tokens": 3,
                              "completion_tokens_details": receipts.pop(0)}})

    with LLMTracker(cache=True, cache_dir=None) as tracker, tracker.track(data_id="bad", combo_id="one"):
        with httpx.Client(transport=httpx.MockTransport(provider)) as client:
            for _ in range(2):
                client.post("https://fixture.invalid/v1/chat/completions", json={"model": "fixture"})
        bad, good = tracker.get_records(data_id="bad")
        assert bad.usage_unavailable and not good.cached
        assert good.token_details == {"output_audio": 2}


def test_late_dispatch_after_last_tracker_exits(monkeypatch):
    # Simulate a thread that resolved a patched method before another thread
    # finished its tracker and is resuming the call after teardown.
    spawned = []
    monkeypatch.setattr(subprocess.Popen, "__init__", lambda self, args: spawned.append(args))
    transport = httpx.MockTransport(lambda request: httpx.Response(200))

    async def run():
        with httpx.Client(transport=transport) as client:
            async with httpx.AsyncClient(transport=transport) as async_client:
                with LLMTracker(cache=False):
                    send = client.send
                    async_send = async_client.send
                    popen = subprocess.Popen.__init__
                endpoint = "https://local.invalid/v1/chat/completions"
                send(client.build_request("POST", endpoint)).raise_for_status()
                (await async_send(async_client.build_request("POST", endpoint))).raise_for_status()
                popen(None, ["test-dispatch"])
                assert spawned == [["test-dispatch"]]

    asyncio.run(run())


@pytest.mark.parametrize("event_stream", [True, False])
def test_proxy_interrupted_stream_keeps_child_usage(tmp_path, event_stream):
    """The HTTP transfer dies after a complete receipt, before the declared length."""
    requests = []

    class BrokenStream(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            raw = b'{"choices":[],"usage":{"prompt_tokens":80,"completion_tokens":10}}'
            wire = gzip.compress(b"data: " + raw + b"\n\n" if event_stream else raw)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if event_stream else "application/json")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(wire) + 20))
            self.end_headers()
            self.wfile.write(wire)
            self.close_connection = True

    child = """
import httpx, sys
try:
    response = httpx.post(sys.argv[1], json={"model": "m", "stream": sys.argv[2] == "True"}, timeout=15)
except httpx.TransportError:
    pass
else:
    assert not response.is_success
"""
    with ThreadingHTTPServer(("127.0.0.1", 0), BrokenStream) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            with LLMTracker(cache=False) as tracker, tracker.track(data_id="d", combo_id="c"):
                subprocess.run([sys.executable, "-c", child, url, str(event_stream)], check=True, timeout=45,
                               cwd=tmp_path, env=child_env(tmp_path))
                record, = tracker.get_records(data_id="d")
            assert len(requests) == 1
            assert requests[0].get("stream_options", {}).get("include_usage", False) == event_stream
            assert record.status_code == 0 and record.usage_measured
            assert (record.prompt_tokens, record.completion_tokens) == (80, 10)
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_pricing_consistent_for_validated_mappings_and_rejects_invalid_counts():
    from types import MappingProxyType
    from fractions import Fraction

    from agentopt.model_price import token_charge, validate_model_prices

    prices = {"m": MappingProxyType({"input_price": 1, "output_price": 2, "cache_read_price": 0.25})}
    validate_model_prices(prices)
    assert token_charge("m", 100, 20, {"cache_read": 80}, prices) == Fraction(80, 1_000_000)
    for invalid in (-1, False, 1.5):
        with pytest.raises(ValueError, match="nonnegative"):
            token_charge("m", 100, 20, {"cache_read": invalid}, prices)
    with pytest.raises(ValueError, match="price"):
        validate_model_prices({"m": {"input_price": 10 ** 1000, "output_price": 0}})


def test_gemini_stream_terminal_receipt_and_malformed_final_snapshot():
    final = {"modelVersion": "sample", "candidates": [{"finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 100, "cachedContentTokenCount": 50,
                               "candidatesTokenCount": 8, "thoughtsTokenCount": 2}}
    partial = {"modelVersion": "sample", "usageMetadata": {"promptTokenCount": 100}}
    invalid = {"modelVersion": "sample", "usageMetadata": {"promptTokenCount": 100, "thoughtsTokenCount": -1}}
    receipt = extract_usage_streaming(b"data: " + json.dumps(final).encode() + b"\n\n", {},
                                      "/sample:streamGenerateContent?alt=sse", interrupted=True)
    assert (receipt.prompt_tokens, receipt.completion_tokens) == (100, 10)
    assert receipt.token_details == {"cache_read": 50, "reasoning": 2}
    assert extract_usage(json.dumps([partial, final]).encode()).completion_tokens == 10
    with pytest.raises(UsageExtractionError, match="nonnegative"):
        extract_usage(json.dumps([final, invalid]).encode())


def test_deep_provider_payload_is_a_usage_gap():
    with pytest.raises(UsageExtractionError):
        extract_usage(b"[" * 5000 + b"]" * 5000)


def test_unproxied_detail_snapshot_validation_and_resume(tmp_path):
    from agentopt import current_evaluation

    calls = []

    class OutsideProxy:
        harness = "outside"

        def run(self, model, question, context=None, /):
            assert context is current_evaluation()
            calls.append(question)
            args = dict(model=model, prompt_tokens=100, completion_tokens=20, unproxied=True)
            details = {"cache_read": 80, "reasoning": 12}
            context.report_usage("receipt", **args, token_details=details)
            details["cache_read"] = 10
            with pytest.raises(ValueError, match="Conflicting reports"):
                context.report_usage("receipt", **args, token_details=details)
            context.report_usage("receipt", **args, token_details={"cache_read": 80, "reasoning": 12})
            for invalid in ({"reasoning": 21}, {"cache_read": -1}, {"cache_read": True},
                            {"unknown": 1}, {"cache_write_5m": 3}, []):
                with pytest.raises(ValueError):
                    context.report_usage("invalid", **args, token_details=invalid)
            return "OK"

    for _ in range(2):
        result = select(OutsideProxy(), checkpoint_id="outside", checkpoint_path=tmp_path / "outside.db")
        dp, = result.get_best().datapoint_results
        record, = dp.calls
        assert record.source == "manual" and record.role == "solver"
        assert record.token_details == {"cache_read": 80, "reasoning": 12}
        assert result.selection_cost == pytest.approx(.000204)
        assert dp.deployment_cost_usd == pytest.approx(.000204)
    assert calls == ["Say OK"]


def test_stream_eof_during_open_choice_is_not_cacheable(tmp_path):
    def reply(request):
        body = (b'data: {"choices":[{"delta":{"content":"half"},"finish_reason":null}],'
                b'"usage":{"prompt_tokens":9,"completion_tokens":3}}\n\n')
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track():
        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            for _ in range(2):
                client.post("https://fixture.invalid/v1/chat/completions", json={"model": "m", "stream": True})
        records = tracker.get_records()
        assert len(records) == 2
        assert all(r.usage_unavailable and not r.usage_measured and not r.cached for r in records)


def test_receipt_after_stop_and_multiline_sse():
    from agentopt.proxy.output_text import streamed_text

    body = (b'data: {"choices":[{"delta":{"content":"OK"},\n'
            b'data: "finish_reason":"stop"}]}\n\n'
            b'data: {"usage":{"prompt_tokens":9,"completion_tokens":5}}\n\n'
            b'data: [DONE]\n\n')
    usage = extract_usage_streaming(body, {"model": "m"}, "/v1/chat/completions", interrupted=True)
    assert (usage.prompt_tokens, usage.completion_tokens) == (9, 5)
    assert streamed_text(body) == "OK"


def test_chunked_request_body_and_response_routes():
    def reply(request):
        payload = json.loads(request.content)
        assert payload["model"] == "m"
        if payload.get("stream"):
            assert payload["stream_options"]["include_usage"]
            assert "transfer-encoding" not in request.headers
            return httpx.Response(200, content=b'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2}}\n\n')
        return httpx.Response(200, json={"usage": {"input_tokens": 1, "output_tokens": 2}})

    async def run():
        with LLMTracker(cache=False) as tracker, tracker.track():
            headers = {"content-type": "application/json"}
            body = [b'{"model":"m",', b'"stream":true}']
            with httpx.Client(transport=httpx.MockTransport(reply)) as client:
                client.post("https://fixture.invalid/v1/chat/completions", content=iter(body), headers=headers)
                for path in ("/openai/responses", "/v1/responses/compact", "/v1/responses/input_tokens",
                             "/openai/responses/input_tokens"):
                    client.post("https://fixture.invalid" + path, json={"model": "m"})

            async def content():
                for chunk in body:
                    yield chunk

            async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
                await client.post("https://fixture.invalid/v1/chat/completions", content=content(), headers=headers)
            records = tracker.get_records()
            assert len(records) == 4
            assert all((r.prompt_tokens, r.completion_tokens) == (1, 2) for r in records)

    asyncio.run(run())


def test_daemon_forwarding_preserves_client_auth_and_hooks():
    from agentopt.proxy._remote_backend import RemoteHandler

    url = "https://fixture.invalid/v1/messages"
    handler = RemoteHandler("http://127.0.0.1:1", "unused")
    seen = []

    def reply(request):
        account = request.headers.get("x-account")
        seen.append(("authorization" in request.headers, account))
        return httpx.Response(200, headers={"set-cookie": f"account={account}; Path=/"})

    mock = httpx.MockTransport(reply)
    handler._sync_clients[httpx] = httpx.Client(transport=mock)
    handler._async_clients[httpx] = httpx.AsyncClient(transport=mock)

    def identify(request):
        request.headers["X-Account"] = "one"

    async def query(label):
        async def hook(request):
            await asyncio.sleep(0)
            request.headers["X-Account"] = label

        async with httpx.AsyncClient(auth=("test", "local"), event_hooks={"request": [hook]}) as client:
            request = client.build_request("POST", url, json={})
            await handler.handle_async(client, request, stream=False)
            assert client.cookies.get("account") == label

    async def run():
        await asyncio.gather(query("two"), query("three"))

    try:
        with httpx.Client(auth=("test", "local"), event_hooks={"request": [identify]}) as client:
            request = client.build_request("POST", url, json={})
            handler.handle_sync(client, request, stream=False)
            assert client.cookies.get("account") == "one"
        asyncio.run(run())
        assert sorted(seen) == [(True, "one"), (True, "three"), (True, "two")]
    finally:
        handler.close()


@pytest.mark.parametrize("model", [True, ["bad"], {}, 3, " ", "name\ncontrol"])
def test_receipt_rejects_invalid_model_identifier(model):
    payload = {"model": model, "usage": {"prompt_tokens": 1, "completion_tokens": 2}}
    with pytest.raises(UsageExtractionError):
        extract_usage(json.dumps(payload).encode())


@pytest.mark.parametrize("initial, final", [
    ({"type": "response.in_progress", "response": {"usage": {"input_tokens": 9, "output_tokens": 2}}},
     {"type": "response.completed", "response": {"usage": {"input_tokens": 9, "output_tokens": 5}}}),
    ({"candidates": [{"content": {"parts": [{"text": "partial"}]}}],
      "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2}},
     {"candidates": [{"finishReason": "STOP"}],
      "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 5}}),
])
@pytest.mark.parametrize("nested", [False, True])
def test_in_progress_receipt_is_not_terminal(initial, final, nested):
    def frame(value):
        if nested and "candidates" in value:
            value = {"response": value}
        return b"data: " + json.dumps(value).encode() + b"\n\n"

    with pytest.raises(UsageExtractionError):
        extract_usage_streaming(frame(initial), {"model": "m"}, "/responses")
    usage = extract_usage_streaming(frame(initial) + frame(final), {"model": "m"},
                                    "/responses", interrupted=True)
    assert (usage.prompt_tokens, usage.completion_tokens) == (9, 5)


@pytest.mark.parametrize("remote", [False, True])
def test_ca_bundle_repairs_newer_partial_file_and_survives_failed_replace(tmp_path, monkeypatch, remote):
    from agentopt.proxy import _backend, _remote_backend

    ca = tmp_path / "proxy.pem"
    ca.write_bytes(b"local-only")
    roots = tmp_path / "roots.pem"
    roots.write_bytes(b"original")
    monkeypatch.setattr(_backend.certifi, "where", lambda: str(roots))
    monkeypatch.setattr(_backend, "_MITMPROXY_CA_CERT", ca)
    monkeypatch.setattr(_backend, "_AGENTOPT_BUNDLE", tmp_path / "bundle.pem")
    monkeypatch.setattr(_remote_backend, "_bundle_dir_for", lambda _: tmp_path)

    def publish():
        if remote:
            return Path(_remote_backend._write_ca_bundle(ca.read_bytes(), "http://127.0.0.1:1"))
        return Path(_backend._ensure_ca_bundle())

    path = publish()
    expected = b"original\nlocal-only"
    for stale in (b"", b"original", b"original\nbad-cacert"):
        path.write_bytes(stale)
        later = ca.stat().st_mtime + 10
        os.utime(path, (later, later))
        assert publish().read_bytes() == expected
    roots.write_bytes(b"updated")

    def fail(source, destination):
        assert Path(source).read_bytes() == b"updated\nlocal-only"
        assert Path(destination).read_bytes() == expected
        raise OSError("test interruption")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="interruption"):
            publish()
    assert path.read_bytes() == expected and not list(tmp_path.glob(f".{path.name}.*"))
    assert publish().read_bytes() == b"updated\nlocal-only"


@pytest.mark.parametrize("stream", [False, True])
def test_billable_response_failure_is_not_cached(tmp_path, stream):
    seen = []

    def reply(request):
        state = "completed" if seen else "failed"
        seen.append(state)
        body = {"status": state, "usage": {"input_tokens": 10, "output_tokens": 2}}
        if stream:
            event = {"type": "response." + state, "response": body}
            return httpx.Response(200, content=b"data: " + json.dumps(event).encode() + b"\n\n")
        return httpx.Response(200, json=body)

    with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track():
        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            for _ in range(3):
                client.post("https://fixture.invalid/v1/responses", json={"model": "m", "stream": stream})
        assert seen == ["failed", "completed"]
        records = tracker.get_records()
        assert [r.cached for r in records] == [False, False, True]
        assert all(r.usage_measured and (r.prompt_tokens, r.completion_tokens) == (10, 2) for r in records)


def test_stream_transcript_uses_final_snapshot_only_without_deltas():
    from agentopt.proxy.output_text import streamed_text

    final = (b'data: {"type":"response.completed","response":{"output":[{"type":"message",'
             b'"role":"assistant","content":[{"type":"output_text","text":"OK"}]}]}}\n\n')
    delta = b'data: {"type":"response.output_text.delta","delta":"OK"}\n\n'
    assert streamed_text(final) == streamed_text(delta + final) == "OK"
    assert streamed_text(b'data: {"response":{"candidates":[{"content":{"parts":[{"text":"OK"}]}}]}}\n\n') == "OK"
