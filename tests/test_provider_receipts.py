"""Protocol-level replicas of SDK calls. All requests stay on loopback."""
import asyncio
from contextlib import asynccontextmanager
from fractions import Fraction
import gzip
import json
import ssl

import aiohttp
from aiohttp import web
import httpx
import pytest

from agentopt import LLMTracker
from agentopt.model_price import token_charge
from agentopt.proxy.usage import UsageExtractionError, extract_usage, extract_usage_streaming


def gemini_receipt():
    return {
        "modelVersion": "gemini-local",
        "candidates": [{"content": {"parts": [{"text": "OK"}]}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 100, "cachedContentTokenCount": 24, "toolUsePromptTokenCount": 7,
            "candidatesTokenCount": 12, "thoughtsTokenCount": 6, "totalTokenCount": 125,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 97}, {"modality": "AUDIO", "tokenCount": 3}],
            "cacheTokensDetails": [{"modality": "AUDIO", "tokenCount": 2}],
            "toolUsePromptTokensDetails": [{"modality": "AUDIO", "tokenCount": 2}],
            "candidatesTokensDetails": [{"modality": "AUDIO", "tokenCount": 2}],
        },
    }


def sse(*events):
    return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)


@pytest.mark.parametrize("shape", ["json", "array", "stream", "split"])
def test_gemini_tool_results_and_audio_pricing(shape):
    event = gemini_receipt()
    if shape == "split":
        usage = event["usageMetadata"]
        early = {"usageMetadata": {key: usage.pop(key) for key in ("promptTokensDetails", "toolUsePromptTokenCount")}}
        receipt = extract_usage_streaming(sse(early, early, event, event), {}, ":streamGenerateContent")
    elif shape == "stream":
        receipt = extract_usage_streaming(sse(event, event), {}, ":streamGenerateContent")
    else:
        receipt = extract_usage(json.dumps([event, event] if shape == "array" else event).encode())
    assert (receipt.prompt_tokens, receipt.completion_tokens) == (107, 18)
    # Cached audio is already part of the input, never charged a second time.
    assert receipt.token_details == {"input_audio": 5, "output_audio": 2, "reasoning": 6, "cache_read": 24}
    rates = {"gemini-local": {"input_price": 2, "output_price": 4, "cache_read_price": .5, "reasoning_price": 6}}
    assert token_charge(receipt.model, 107, 18, receipt.token_details, rates) == Fraction(262, 1_000_000)


def test_gemini_total_only_excludes_all_tool_inputs_from_output():
    event = gemini_receipt()
    usage = event["usageMetadata"]
    del usage["candidatesTokenCount"], usage["thoughtsTokenCount"]
    for parsed in (extract_usage(json.dumps(event).encode()), extract_usage_streaming(sse(event), {}, "")):
        assert (parsed.prompt_tokens, parsed.completion_tokens) == (107, 18)
    usage["totalTokenCount"] = 101
    with pytest.raises(UsageExtractionError):
        extract_usage(json.dumps(event).encode())


@pytest.mark.parametrize("key, count", [
    ("toolUsePromptTokenCount", -1), ("toolUsePromptTokenCount", False),
    ("promptTokensDetails", [{"modality": "AUDIO", "tokenCount": 101}]),
    ("toolUsePromptTokensDetails", [{"modality": "AUDIO", "tokenCount": -2}]),
    ("candidatesTokensDetails", [{"modality": "AUDIO", "tokenCount": 1.5}]),
])
def test_invalid_gemini_buckets_are_not_billable_estimates(key, count):
    event = gemini_receipt()
    event["usageMetadata"][key] = count
    with pytest.raises(UsageExtractionError):
        extract_usage(json.dumps(event).encode())
    with pytest.raises(UsageExtractionError):
        extract_usage_streaming(sse(event), {}, "")


@asynccontextmanager
async def local_provider(context=None):
    calls = []
    gate = asyncio.Event()

    async def handler(request):
        calls.append((request.path, await request.json()))
        if request.path.endswith(":streamGenerateContent"):
            reply = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await reply.prepare(request)
            interim = {"candidates": [{"content": {"parts": [{"text": "early"}]}}],
                       "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 2}}
            try:
                await reply.write(sse(gemini_receipt() if request.query.get("terminal") else interim))
                await asyncio.wait_for(gate.wait(), 5)
                await reply.write(sse(gemini_receipt()))
            except ConnectionResetError:
                pass
            return reply
        return web.json_response(gemini_receipt())

    app = web.Application()
    app.router.add_post("/{path:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0, ssl_context=context)
        await site.start()
        scheme = "https" if context else "http"
        yield f"{scheme}://127.0.0.1:{runner.addresses[0][1]}", calls, gate
    finally:
        gate.set()
        await runner.cleanup()


def test_aiohttp_model_calls_keep_client_tls_streaming_and_other_requests(tmp_path, monkeypatch):
    from tests.test_cli_receipts import local_tls

    async def run():
        server_tls = local_tls(tmp_path, monkeypatch)
        client_tls = ssl.create_default_context(cafile=str(tmp_path / "provider.pem"))
        original = aiohttp.ClientSession._request
        async with local_provider(server_tls) as (host, calls, gate), aiohttp.ClientSession(base_url=host) as client:
            tracker = LLMTracker(cache=False, cache_dir=None)
            tracker.start()
            try:
                path = "/v1beta/models/gemini-local:"
                async with client.post(path + "generateContent", json={}, ssl=client_tls) as outside:
                    assert type(outside.content) is aiohttp.StreamReader
                    assert await outside.json() == gemini_receipt()
                with tracker.track(data_id="gemini"):
                    async with client.post(path + "countTokens", json={}, ssl=client_tls) as other:
                        assert type(other.content) is aiohttp.StreamReader
                        await other.read()
                    with pytest.raises(aiohttp.ClientConnectorCertificateError):
                        await client.post(path + "generateContent", json={})
                    async with client.post(path + "generateContent", json={"turn": 1}, ssl=client_tls) as response:
                        assert await response.json() == gemini_receipt()
                    async with client.post(path + "streamGenerateContent?alt=sse", data=b'{"turn":2}',
                                           ssl=client_tls) as response:
                        chunks = response.content.iter_any()
                        head = await asyncio.wait_for(anext(chunks), 2)
                        assert b"early" in head
                        gate.set()
                        assert b"finishReason" in b"".join([chunk async for chunk in chunks])
                refused, first, second = tracker.get_records()
                assert refused.request_not_sent
                for i, row in enumerate([first, second], 1):
                    assert row.request_body == {"turn": i}
                    assert row.usage_measured and row.prompt_tokens == 107 and row.completion_tokens == 18
                    assert row.token_details["input_audio"] == 5 and row.token_details["output_audio"] == 2
                assert second.output_text == "earlyOK"
                assert len(calls) == 4
            finally:
                tracker.stop()
        assert aiohttp.ClientSession._request is original

    asyncio.run(run())


def test_aiohttp_does_not_count_proxy_twice(monkeypatch):
    async def run():
        async with local_provider() as (host, calls, _), aiohttp.ClientSession(trust_env=True) as client:
            url = host + "/v1beta/models/gemini-local:generateContent"
            tracker = LLMTracker(cache=False, cache_dir=None)
            tracker.start()
            try:
                with tracker.track(data_id="proxy") as session:
                    proxy = tracker.get_session_env(session)["HTTP_PROXY"]
                    for name in ("NO_PROXY", "no_proxy"):
                        monkeypatch.setenv(name, "")
                    for name in ("HTTP_PROXY", "http_proxy"):
                        monkeypatch.setenv(name, proxy)
                    for options in ({"proxy": proxy}, {}):
                        async with client.post(url, json={}, **options) as response:
                            assert await response.json() == gemini_receipt()
                    monkeypatch.setenv("no_proxy", "127.0.0.1")
                    async with client.post(url, json={}) as response:
                        assert await response.json() == gemini_receipt()
                assert len(calls) == len(tracker.get_records()) == 3
                assert all(row.usage_measured for row in tracker.get_records())
            finally:
                tracker.stop()

    asyncio.run(run())


@pytest.mark.parametrize("action", ["release", "exit", "cancel"])
def test_aiohttp_partial_stream_is_unknown_once(action):
    async def run():
        async with local_provider() as (host, calls, gate), aiohttp.ClientSession() as client:
            url = host + "/v1beta/models/gemini-local:streamGenerateContent?alt=sse"
            tracker = LLMTracker(cache=False, cache_dir=None)
            tracker.start()
            try:
                with tracker.track(data_id="partial"):
                    response = await client.post(url, json={})
                    assert b"early" in await response.content.readline()
                    if action == "release":
                        response.release()
                    if action == "cancel":
                        task = asyncio.create_task(response.read())
                        await asyncio.sleep(0)
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await task
                gate.set()
                response.close()
                row, = tracker.get_records()
                assert len(calls) == 1
                assert row.status_code == 0 and row.transport_charge_unknown and not row.usage_measured
            finally:
                tracker.stop()

    asyncio.run(run())


def test_provisional_gemini_total_does_not_count_tool_tokens_twice():
    early = {"modelVersion": "gemini-local", "usageMetadata": {"promptTokenCount": 100, "totalTokenCount": 125}}
    final = gemini_receipt()
    split = {"candidates": [{"finishReason": "STOP"}],
             "usageMetadata": {"toolUsePromptTokenCount": 7, "totalTokenCount": 125}}
    for parsed in (extract_usage_streaming(sse(early, final), {}, ""),
                   extract_usage_streaming(sse(early, split), {}, "", interrupted=True),
                   extract_usage(json.dumps([early, final]).encode())):
        assert (parsed.prompt_tokens, parsed.completion_tokens) == (107, 18)
    final["usageMetadata"]["totalTokenCount"] = 118
    with pytest.raises(UsageExtractionError):
        extract_usage_streaming(sse(final), {}, "")
    with pytest.raises(UsageExtractionError):
        extract_usage(json.dumps(final).encode())


def test_aiohttp_concurrent_shared_client_keeps_sessions_separate():
    async def run():
        async with local_provider() as (host, calls, _), aiohttp.ClientSession() as client:
            url = host + "/v1beta/models/gemini-local:generateContent"
            tracker = LLMTracker(cache=True, cache_dir=None)

            async def query(index):
                with tracker.track(data_id=str(index), agent_id=f"role-{index}"):
                    async with client.post(url, json={"index": index}) as response:
                        reader = response.content
                        head = await reader.readexactly(2)
                        tail = b"".join([item async for item in reader.iter_chunked(23)])
                        assert json.loads(head + tail) == gemini_receipt()

            tracker.start()
            try:
                await asyncio.gather(*(query(n) for n in range(3)))
                assert len(calls) == len(tracker.get_records()) == 3
                for n in range(3):
                    row, = tracker.get_records(data_id=str(n))
                    assert row.agent_id == f"role-{n}" and row.request_body["index"] == n
                    assert row.usage_measured and not row.cached
            finally:
                tracker.stop()

    asyncio.run(run())


@pytest.mark.parametrize("snapshot", [None, "gemini-local-2026"])
def test_generation_path_selects_priced_model(snapshot):
    event = gemini_receipt()
    if snapshot is None:
        event.pop("modelVersion")
    else:
        event["modelVersion"] = snapshot

    def answer(request):
        if request.url.path.endswith(":streamGenerateContent"):
            return httpx.Response(200, content=sse(event))
        return httpx.Response(200, json=event)

    tracker = LLMTracker(cache=False, cache_dir=None)
    tracker.start()
    try:
        with tracker.track(), httpx.Client(transport=httpx.MockTransport(answer)) as client:
            for root in ("v1beta", "v1/projects/local/locations/global/publishers/google"):
                for action in ("generateContent", "streamGenerateContent", "countTokens"):
                    client.post(f"http://127.0.0.1/{root}/models/gemini-local:{action}", json={"contents": []})
        rows = tracker.get_records()
        assert len(rows) == 4
        for row in rows:
            assert row.usage_measured and row.model == "gemini-local"
            assert row.request_body == {"contents": []}
    finally:
        tracker.stop()


def test_aiohttp_read_all_timeout_keeps_complete_terminal_receipt():
    async def run():
        async with local_provider() as (host, calls, gate), aiohttp.ClientSession() as client:
            url = host + "/v1beta/models/gemini-local:streamGenerateContent?alt=sse&terminal=1"
            tracker = LLMTracker(cache=False, cache_dir=None)
            tracker.start()
            try:
                with tracker.track(data_id="timeout"):
                    async with client.post(url, json={}) as response:
                        with pytest.raises(asyncio.TimeoutError):
                            await asyncio.wait_for(response.read(), timeout=.5)
                gate.set()
                row, = tracker.get_records()
                assert len(calls) == 1 and row.usage_measured
                assert row.status_code == 0 and not row.transport_charge_unknown
                assert (row.prompt_tokens, row.completion_tokens) == (107, 18)
            finally:
                tracker.stop()

    asyncio.run(run())


@pytest.mark.parametrize("asynchronous", [False, True])
def test_httpx_buffered_json_body_and_cache_after_interception(tmp_path, asynchronous):
    payload = gemini_receipt()
    wire = gzip.compress(json.dumps(payload).encode())
    url = "http://127.0.0.1/v1beta/models/gemini-local:generateContent"
    upstream = []

    def reply(request):
        upstream.append(request.url)
        return httpx.Response(200, stream=httpx.ByteStream(wire),
                              headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})

    def check(response):
        assert response.is_closed and response.is_stream_consumed
        assert response.json() == payload

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            for _ in range(2):
                check(await client.post(url, json={"contents": ["example"]}))

    with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track():
        if asynchronous:
            asyncio.run(run())
        else:
            with httpx.Client(transport=httpx.MockTransport(reply)) as client:
                for _ in range(2):
                    check(client.post(url, json={"contents": ["example"]}))
        rows = tracker.get_records()
        assert len(upstream) == 1 and [r.cached for r in rows] == [False, True]
        assert all(r.usage_measured and r.prompt_tokens == 107 for r in rows)
