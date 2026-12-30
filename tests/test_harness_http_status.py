"""An HTTP success and a usable billing receipt are independent properties."""

import asyncio
import json
import subprocess
import sys

import aiohttp
from aiohttp import web
import httpx
import pytest

from agentopt import LLMTracker, ModelHarnessPair, ModelSelector, current_evaluation
from agentopt.workflow_trace import existing_output_directory
from tests.test_harness_metering import child_env


def _reply(measured):
    payload = {"answer": "ok"}
    if measured:
        payload["usage"] = {"prompt_tokens": 10, "completion_tokens": 2}
    return payload


@pytest.mark.parametrize("status, measured", [(200, True), (201, True), (202, False), (204, False), (206, True)])
def test_success_and_missing_usage_survive_reopen(tmp_path, status, measured):
    sent = []

    def backend(request):
        sent.append(request)
        if status == 204:
            return httpx.Response(status)
        return httpx.Response(status, json=_reply(measured))

    class Agent:
        def __init__(self, models):
            self.model = models["solver"].model

        def run(self, question):
            with httpx.Client(transport=httpx.MockTransport(backend)) as client:
                response = client.post("http://127.0.0.1:1/v1/chat/completions", json={"model": self.model})
                response.raise_for_status()
                return "ok" if response.status_code == 204 else response.json()["answer"]

    with existing_output_directory(tmp_path):
        for _ in range(2):
            search = ModelSelector(
                agent=Agent, models={"solver": [ModelHarnessPair("m", "custom")]},
                dataset=[("q", "ok")], eval_fn=lambda expected, actual: expected == actual,
                checkpoint_path=tmp_path / "status.db", checkpoint_id="http-status",
                tracker=LLMTracker(cache=False), upload=False, max_search_cost_usd=.1,
                model_prices={"m": {"input_price": 1000, "output_price": 2000}},
            )
            result = search.select_best(parallel=False, show_ui=False)
            assert len(sent) == 1
            if measured:
                assert result.selection_cost == pytest.approx(.014)
                assert result.unmeasured_failed_attempts == 0 and result.total_evaluations == 1
                call, = result.get_best().datapoint_results[0].calls
                assert (call.status_code, call.role) == (status, "solver")
            else:
                assert result.stop_reason == "search_cost_unknown"
                assert result.unmeasured_failed_attempts == 1 and result.total_evaluations == 0

    events = [json.loads(line) for path in tmp_path.rglob("*.jsonl")
              for line in path.read_text(encoding="utf-8").splitlines()]
    ledger, = [event for event in events if event["event"] == "usage_ledger"]
    attempt, = ledger["attempts"]
    assert attempt["role"] == "solver" and attempt["status_code"] == status
    assert ledger["charge_incomplete"] is not measured
    assert attempt["charge_usd"] == (pytest.approx(.014) if measured else None)


def test_ledger_respects_explicit_role_and_does_not_guess_between_equal_candidates(tmp_path):
    class Agent:
        def __init__(self, models):
            pass

        def run(self, question):
            with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(201, json=_reply(True)))) as client:
                url = "http://127.0.0.1:1/v1/chat/completions"
                client.post(url, json={"model": "shared"})
                with current_evaluation().role("second"):
                    client.post(url, json={"model": "shared"})
                client.post(url, json={"model": "solo"})
            return "ok"

    search = ModelSelector(
        agent=Agent, models={"first": [ModelHarnessPair("shared", "a")], "second": ["shared"], "final": ["solo"]},
        dataset=[("q", "ok")], eval_fn=lambda expected, actual: expected == actual,
        tracker=LLMTracker(cache=False), upload=False, checkpoint_path=None,
        model_prices={m: {"input_price": 1000, "output_price": 2000} for m in ("shared", "solo")},
    )
    with existing_output_directory(tmp_path):
        result = search.select_best(show_ui=False)
    expected = [None, "second", "final"]
    assert [c.role for c in result.get_best().datapoint_results[0].calls] == expected
    events = [json.loads(line) for path in tmp_path.rglob("*.jsonl")
              for line in path.read_text(encoding="utf-8").splitlines()]
    for kind, key in (("usage_ledger", "attempts"), ("tracked_model_calls", "calls")):
        event, = [e for e in events if e["event"] == kind]
        assert [entry["role"] for entry in event[key]] == expected


def test_local_transports_preserve_non_200_status_without_replaying_as_200(tmp_path):
    async def check():
        seen = []

        async def reply(request):
            status = (await request.json())["status"]
            seen.append(status)
            return web.json_response(_reply(status == 201), status=status)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", reply)
        server = web.AppRunner(app)
        await server.setup()
        try:
            await web.TCPSite(server, "127.0.0.1", 0).start()
            url = f"http://127.0.0.1:{server.addresses[0][1]}/v1/chat/completions"
            with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track() as session:
                async with aiohttp.ClientSession() as client:
                    for status in (201, 202):
                        async with client.post(url, json={"model": "m", "status": status}) as response:
                            assert response.status == status
                            await response.read()
                program = """
import httpx, sys
with httpx.Client() as client:
    for status in (201, 202, 201):
        assert client.post(sys.argv[1], json={"model":"m", "status":status}).status_code == status
"""
                await asyncio.to_thread(subprocess.run, [sys.executable, "-c", program, url],
                                        env={**child_env(tmp_path), **tracker.get_session_env(session)},
                                        check=True, timeout=20)
                records = tracker.get_records()
            assert seen == [201, 202, 201, 202, 201]
            assert [record.status_code for record in records] == seen
            assert all(not record.cached for record in records)
            assert all(r.usage_measured and r.error is None for r in records if r.status_code == 201)
            assert all(r.usage_unavailable for r in records if r.status_code == 202)
        finally:
            await server.cleanup()

    asyncio.run(check())


@pytest.mark.parametrize("shape", ["json", "sse", "array", "no_usage", "retry"])
def test_provider_failure_inside_http_success_is_not_scored(tmp_path, shape):
    """A harness may catch a provider error and return a fallback string."""
    sent, scored = [], []

    def backend(request):
        sent.append(request)
        if len(sent) > 1:
            return httpx.Response(200, json=_reply(True))
        usage = {"input_tokens": 10, "output_tokens": 2}
        if shape == "no_usage":
            return httpx.Response(200, json={"error": {"message": "failed"}})
        if shape == "array":
            return httpx.Response(200, json=[{"usage": usage}, {"error": {"message": "failed"}}])
        failure = {"status": "failed", "usage": usage}
        if shape in ("json", "retry"):
            return httpx.Response(200, json=failure)
        event = {"type": "response.failed", "response": failure}
        return httpx.Response(200, content=b"data: " + json.dumps(event).encode() + b"\n\n")

    class Agent:
        def __init__(self, models):
            self.model = models["solver"].model

        def run(self, question):
            with httpx.Client(transport=httpx.MockTransport(backend)) as client:
                client.post("http://127.0.0.1:1/v1/responses",
                            json={"model": self.model, "stream": shape == "sse"})
                if shape == "retry" and len(sent) == 1:
                    client.post("http://127.0.0.1:1/v1/responses", json={"model": self.model})
            return "fallback" if len(sent) == 1 else "ok"

    def run():
        search = ModelSelector(
            agent=Agent, models={"solver": [ModelHarnessPair("m", "custom")]},
            dataset=[("q", "ok")], eval_fn=lambda e, a: scored.append(a) or e == a,
            checkpoint_path=tmp_path / "provider.db", checkpoint_id="provider-error",
            tracker=LLMTracker(cache=False), upload=False,
            model_prices={"m": {"input_price": 1000, "output_price": 2000}},
        )
        return search.select_best(parallel=False, show_ui=False)

    with existing_output_directory(tmp_path):
        if shape != "retry":
            with pytest.raises(RuntimeError, match="Evaluation failed"):
                run()
            assert scored == []
        result = run()
        assert scored == ["ok"] and len(sent) == 2 and result.total_evaluations == 1
        assert result.unmeasured_failed_attempts == int(shape == "no_usage")
        assert result.selection_cost == pytest.approx(.014 if shape == "no_usage" else .028)
