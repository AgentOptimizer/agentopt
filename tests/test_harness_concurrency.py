"""Offline loopback probe.

AGENTOPT_TEST_CONCURRENCY=10,20,50 selects larger HTTPX batches.
AGENTOPT_TEST_TRANSPORT=curl runs nested CLI workers (up to ten).
"""

import asyncio
from fractions import Fraction
import json
import os
import shutil
import subprocess
import sys

import httpx
import pytest

from agentopt import LLMTracker, ModelHarnessPair
from agentopt.evaluation import evaluation_scope
from agentopt.model_price import token_charge
from tests.test_harness_metering import child_env


@pytest.mark.parametrize("width", [int(n) for n in os.getenv("AGENTOPT_TEST_CONCURRENCY", "4").split(",")])
@pytest.mark.parametrize("transport", [os.getenv("AGENTOPT_TEST_TRANSPORT", "httpx")])
def test_concurrent_harness_receipts(width, transport, tmp_path):
    """Keep every request in flight until all roles have reached the local provider."""
    assert transport in ("httpx", "curl")
    assert 4 <= width <= (10 if transport == "curl" else 100)
    if transport == "curl":
        assert shutil.which("curl"), "curl is required to run the nested worker probe"
    roles = ("planner", "solver", "reviewer", "helper")
    combo = {role: ModelHarnessPair("sample", "local") for role in roles}
    rates = {"sample": {"input_price": 1, "output_price": 2,
                        "cache_read_price": 0.25, "reasoning_price": 3}}

    async def run():
        arrived = []
        ready = asyncio.Event()

        async def serve(reader, writer):
            try:
                headers = await reader.readuntil(b"\r\n\r\n")
                size = next(line.split(b":")[1] for line in headers.splitlines()
                            if line.lower().startswith(b"content-length:"))
                body = json.loads(await reader.readexactly(int(size)))
                i = body["id"]
                arrived.append(i)
                if len(arrived) == width:
                    ready.set()
                await ready.wait()
                usage = {"prompt_tokens": 50 + i, "completion_tokens": 5 + i,
                         "prompt_tokens_details": {"cached_tokens": i},
                         "completion_tokens_details": {"reasoning_tokens": i}}
                frame = json.dumps({"model": "sample", "usage": usage, "choices": []})
                if body["stream"]:
                    assert body["stream_options"]["include_usage"]
                    frame = f"data: {frame}\n\ndata: [DONE]\n\n"
                content_type = "text/event-stream" if body["stream"] else "application/json"
                writer.write((f"HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\n"
                              f"Content-Length: {len(frame)}\r\nConnection: close\r\n\r\n{frame}").encode())
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(serve, "127.0.0.1", 0, backlog=128)
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/chat/completions"
        async with server, httpx.AsyncClient(trust_env=False, timeout=45) as client:
            with LLMTracker(cache=False) as tracker:
                with evaluation_scope(tracker, "sample", "one", combo, {}) as ctx:
                    async def send(i):
                        body = {"model": "sample", "id": i, "stream": bool(i % 2)}
                        if transport == "curl":
                            # Python worker -> CLI. Both must inherit the role's proxy.
                            worker = "import subprocess,sys;subprocess.run(sys.argv[1:],check=True)"
                            cmd = [sys.executable, "-c", worker, shutil.which("curl"), "--fail",
                                   "--silent", "--show-error", "--max-time", "45",
                                   "-H", "Content-Type: application/json", "--data-binary", json.dumps(body), url]
                            proc = await asyncio.to_thread(
                                subprocess.run, cmd, cwd=tmp_path, env=child_env(tmp_path),
                                text=True, capture_output=True, check=True, timeout=55,
                            )
                            text = proc.stdout
                        else:
                            response = await client.post(url, json=body)
                            response.raise_for_status()
                            text = response.text
                        assert f'"prompt_tokens": {50+i}' in text

                    async def role(index):
                        with ctx.role(roles[index]):
                            tasks = [send(i) for i in range(index, width, len(roles))]
                            if index == 0:
                                tasks.extend([role(1), role(2)])
                            elif index == 1:
                                tasks.append(role(3))
                            await asyncio.gather(*tasks)

                    await asyncio.wait_for(role(0), timeout=60)
                records = tracker.get_records(data_id="sample")

        assert sorted(arrived) == list(range(width))
        assert sorted(record.request_body["id"] for record in records) == sorted(arrived)
        total = 0
        for record in records:
            i = record.request_body["id"]
            assert record.agent_id == roles[i % len(roles)]
            assert record.usage_measured and not record.cached and not record.error
            assert (record.prompt_tokens, record.completion_tokens) == (50 + i, 5 + i)
            assert record.token_details == {"cache_read": i, "reasoning": i}
            total += token_charge(record.model, record.prompt_tokens, record.completion_tokens,
                                  record.token_details, rates)
        assert total == sum(Fraction(240 + 13 * i, 4_000_000) for i in range(width))

    asyncio.run(run())
