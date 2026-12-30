import asyncio
import json
import sqlite3

import httpx
import pytest

from agentopt import LLMTracker, ModelHarnessPair, ModelSelector, current_evaluation
from agentopt.model_selection.checkpoint import CheckpointError
from tests.test_gittins import RecordingTracker


def selector(agent, path=None, version="2", tracker=None, **kwargs):
    return ModelSelector(agent=agent, models={"a": [ModelHarnessPair("same", "h", version)],
                                              "b": ["same"], "c": ["only"]},
                         eval_fn=lambda _, x: x, dataset=[("first", None), ("second", None)],
                         model_prices={"aux": {"input_price": 1, "output_price": 2},
                                       "same": {"input_price": 1, "output_price": 0}},
                         tracker=tracker or RecordingTracker(), upload=False,
                         checkpoint_path=path, checkpoint_id="roles", batch_size=2, **kwargs)


class Mixed:
    def __init__(self, combo):
        self.combo = combo

    async def run(self, question):
        ctx = current_evaluation()

        async def work(name):
            with ctx.role(name):
                await asyncio.sleep(0)
                for _ in range(2):
                    ctx.report_usage(name, model="aux", prompt_tokens=2, completion_tokens=1, latency_seconds=.1)
                ctx.report_usage(name + "-override", model="unpriced", cost_usd=.01,
                                 role="c", cached=True, latency_seconds=.2)

        await asyncio.gather(work("a"), work("b"))
        ctx.report_usage("ambiguous", model="same", cost_usd=.02, latency_seconds=.1)
        ctx.report_usage("unique", model="only", cost_usd=0, latency_seconds=.1)
        return 1


def test_roles_parallel_pricing_and_resume(tmp_path):
    path = tmp_path / "run.db"
    for n in (0, 2):
        search = selector(Mixed, path)
        result = search.select_best(show_ui=False)
        assert search.restored_cells == n
        assert result.selection_cost == pytest.approx(.040016)
        assert result.get_best().price == pytest.approx(.040008)
        assert result.get_best().total_input_tokens is None
        for dp in result.get_best().datapoint_results:
            assert dp.input_tokens == {"aux": 4}
            assert [c.role for c in dp.calls] == ["a", "c", "b", "c", None, "c"]
            assert dp.cumulative_model_latency_seconds == pytest.approx(.8)
            assert dp.latency_seconds >= .4
    with pytest.raises(CheckpointError):
        selector(Mixed, path, version="3").select_best(show_ui=False)
    with sqlite3.connect(path) as db:
        batch, raw = db.execute("SELECT batch,data FROM cells LIMIT 1").fetchone()
        cell = json.loads(raw)
        cell["datapoint"]["calls"][1]["cost_usd"] = .11
        db.execute("UPDATE cells SET data=? WHERE batch=?", (json.dumps(cell), batch))
    with pytest.raises(CheckpointError):
        selector(Mixed, path).select_best(show_ui=False)


def test_manual_failure_recovery(tmp_path):
    attempts = []

    class Interrupted(Mixed):
        def run(self, question):
            attempts.append(question)
            current_evaluation().report_usage("one", model="worker", cost_usd=.01)
            if len(attempts) == 2:
                raise ConnectionError("unavailable")
            return 1

    path = tmp_path / "run.db"
    with pytest.raises(RuntimeError, match="Evaluation failed"):
        selector(Interrupted, path).select_best(parallel=False, show_ui=False)
    search = selector(Interrupted, path)
    result = search.select_best(parallel=False, show_ui=False)
    assert search.restored_cells == 1
    assert result.selection_cost == pytest.approx(.03)
    assert result.get_best().accuracy == 1
    assert attempts[1] == attempts[2]


def test_no_cost_is_not_free():
    class Missing(Mixed):
        def run(self, question):
            current_evaluation().report_usage("partial", model="worker")
            return 1

    with pytest.raises(ValueError, match="nonnegative"):
        selector(Missing).select_best(show_ui=False)
    result = selector(Missing, max_search_cost_usd=.05).select_best(show_ui=False)
    assert result.stop_reason == "search_cost_unknown"
    assert result.total_evaluations == 0 and result.unmeasured_failed_attempts == 1


def test_proxy_wins_and_nested_sessions(mock_upstream):
    class Proxied(Mixed):
        async def run(self, question):
            ctx = current_evaluation()

            async def send(role):
                with ctx.role(role):
                    assert "HTTPS_PROXY" in ctx.session_env()
                    async with httpx.AsyncClient(trust_env=False) as client:
                        response = await client.post(mock_upstream.base_url + "/v1/chat/completions",
                                                     json={"model": "same", "messages": []})
                        response.raise_for_status()

            await asyncio.gather(send("a"), send("b"))
            ctx.report_usage("duplicate", model="same", cost_usd=5)
            return 1

    result = selector(Proxied, tracker=LLMTracker(cache=False, cache_dir=None)).select_best(show_ui=False)
    assert result.selection_cost == pytest.approx(.00004)
    for point in result.get_best().datapoint_results:
        assert sorted(call.role for call in point.calls) == ["a", "b"]
        assert point.input_tokens == {"same": 20}


@pytest.mark.parametrize("parallel", [True, False])
def test_no_synthetic_scores_for_unavailable_harness(parallel):
    from agentopt.model_selection.brute_force import BruteForceModelSelector

    class Unavailable(Mixed):
        def run(self, question):
            if self.combo["a"].harness == "bad":
                raise OSError("not installed")
            current_evaluation().report_usage("answer", model="fallback", cost_usd=.001)
            return 0

    search = BruteForceModelSelector(agent=Unavailable, dataset=[("q", None)],
                                     models={"a": [ModelHarnessPair("m", h) for h in ("bad", "good")]},
                                     tracker=RecordingTracker(), eval_fn=lambda _, x: x)
    result = search.select_best(parallel=parallel, show_ui=False)
    assert len(result.results) == 1 and result.get_best().harnesses == {"a": "good"}
    assert result.get_best().accuracy == 0


def test_unjournaled_interruption_saves_only_completed_cells(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    attempts = []

    class Interrupted(Mixed):
        def run(self, question):
            attempts.append(question)
            current_evaluation().report_usage("call", model="m", cost_usd=.03)
            if len(attempts) == 2:
                raise TimeoutError()
            return 1

    with pytest.raises(RuntimeError):
        selector(Interrupted).select_best(show_ui=False, parallel=False)
    path, = tmp_path.rglob("partial-*.json")
    cell, = json.loads(path.read_text())["cells"]
    assert cell["charge"] == .03 and cell["datapoint"]["score"] == 1


def test_conflicting_manual_reports_and_private_failure(tmp_path, monkeypatch, caplog):
    from agentopt import SharingOptions

    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

    class PrivateFailure(Mixed):
        def run(self, question):
            ctx = current_evaluation()
            ctx.report_usage("same-id", model="aux", cost_usd=.001)
            with pytest.raises(ValueError, match="Conflicting reports"):
                ctx.report_usage("same-id", model="aux", cost_usd=.002)
            raise OSError("raw CLI flags and private data")

    search = selector(PrivateFailure, sharing=SharingOptions(False, True))
    with pytest.raises(RuntimeError, match="Evaluation failed"):
        search.select_best(parallel=False, show_ui=False)
    doc = search.failed_attempt_results().build_submission(name="private")
    assert doc["schema_version"] == "1.2"
    assert "raw CLI flags" not in json.dumps(doc) + caplog.text
    assert all("raw CLI flags" not in path.read_text() for path in tmp_path.rglob("*.jsonl"))


def test_external_cli_example(tmp_path, monkeypatch):
    from pathlib import Path
    import runpy

    examples = Path(__file__).parents[1] / "examples/selection/local"
    monkeypatch.syspath_prepend(str(examples))
    monkeypatch.delenv("AGENTOPT_GATEWAY_URL", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    namespace = runpy.run_path(str(examples / "harness_subprocess.py"), run_name="__main__")
    result = namespace["result"]
    assert result.total_evaluations == 4
    assert result.get_best().harnesses == {"solver": "uppercase"}
    assert result.selection_cost == pytest.approx(.000056)


def test_ucb_switches_sources_between_cells_without_losing_unknown_charge():
    tracker = RecordingTracker()
    visits = []

    class Alternating(Mixed):
        def run(self, question):
            visits.append(question)
            if len(visits) == 1:
                current_evaluation().report_usage("first", model="aux", cost_usd=.01)
            else:
                tracker.record("aux", 0)
                tracker.records[-1].usage_unavailable = True
            return 1

    result = ModelSelector(method="ucb", agent=Alternating, dataset=[(1, None), (2, None), (3, None)],
                           models={"a": [ModelHarnessPair("aux", "h")]}, upload=False, tracker=tracker,
                           model_prices={"aux": {"input_price": 1, "output_price": 0}},
                           eval_fn=lambda _, x: x, max_search_cost_usd=.05).select_best(
                               show_ui=False, max_concurrent=1)
    assert result.stop_reason == "search_cost_unknown" and result.unmeasured_failed_attempts == 1
    assert result.total_evaluations == 1 and result.selection_cost == .01
    assert len(visits) == 2


class LocalHarness:
    harness = "user"
    harness_version = "1"

    def __init__(self, name="sync"):
        self.harness_config_id = name
        self.secret = "do-not-export-me"
        self.calls = []

    def validate_local(self, model):
        from agentopt import Check, CheckState

        if model == "missing":
            return Check(CheckState.FAILED, "Install this model")
        return Check(CheckState.PASS, "Ready")

    def run(self, model, question, context):
        assert current_evaluation() is context
        self.calls.append(question)
        context.report_usage("draft", model=model, prompt_tokens=10, completion_tokens=2)
        context.report_usage("review", model="aux", cost_usd=.002)
        return question.upper()


class AsyncHarness(LocalHarness):
    async def run(self, model, question, context):
        await asyncio.sleep(0)
        return super().run(model, question, context).lower()


def bound_search(*harnesses, method="gittins", **options):
    from agentopt import adapter_pair

    return ModelSelector(
        models={"writer": [adapter_pair("small", h) for h in harnesses]},
        dataset=[("a", "A"), ("b", "B")], eval_fn=lambda expected, actual: expected == actual,
        method=method, model_prices={"small": {"input_price": 1, "output_price": 2}},
        upload=False, tracker=RecordingTracker(), **options,
    )


@pytest.mark.parametrize("method,parallel", [("gittins", True), ("random", False), ("bayesian", False)])
def test_bound_harness_dispatch_and_accounting(method, parallel, tmp_path):
    from agentopt.workflow_trace import existing_output_directory

    first, second = LocalHarness(), AsyncHarness("async")
    options = {"gittins": {"checkpoint_path": None}, "bayesian": {"sample_fraction": 1}}
    if method == "bayesian":
        pytest.importorskip("botorch")
    search = bound_search(first, second, method=method, **options.get(method, {}))
    assert [r.check.state for r in search.preflight_report.results] == ["PASS", "PASS"]
    with existing_output_directory(tmp_path):
        result = search.select_best(show_ui=False, parallel=parallel)
    assert sorted(first.calls) == sorted(second.calls) == ["a", "b"]
    assert result.get_best().harness_config_ids == {"writer": "sync"}
    assert result.get_best().accuracy == 1
    assert result.selection_cost == pytest.approx(4 * .002014)
    for row in result:
        for point in row.datapoint_results:
            assert [(c.role, c.model) for c in point.calls] == [("writer", "small"), ("writer", "aux")]
    assert first.secret not in result.model_dump_json()


def test_bound_harness_local_checks_before_execution(tmp_path):
    from agentopt import PreflightError, adapter_pair

    harness = LocalHarness()
    models = {"solver": [adapter_pair("missing", harness)]}
    with pytest.raises(PreflightError, match="Install this model"):
        ModelSelector(models=models, dataset=[("x", "X")], eval_fn=lambda a, b: a == b,
                      upload=False, checkpoint_path=tmp_path / "unused.db", checkpoint_id="test")
    assert not harness.calls and not (tmp_path / "unused.db").exists()
    with pytest.raises(TypeError, match="multiple roles"):
        ModelSelector(models={**models, "helper": models["solver"]})
    with pytest.raises(TypeError, match="agent="):
        ModelSelector(models={"solver": [ModelHarnessPair("m", "name-only")]})
    with pytest.raises(TypeError, match="harness instance"):
        ModelSelector(models={"solver": [adapter_pair("small", LocalHarness)]})
    harness.harness_version = "2"
    with pytest.raises(ValueError, match="identity changed"):
        ModelSelector(models=models)


def test_bound_harness_resume_and_private_state(tmp_path, monkeypatch):
    import pickle
    from agentopt import adapter_pair, pair_fields
    from agentopt.workflow_trace import existing_output_directory

    monkeypatch.chdir(tmp_path)
    h = LocalHarness()
    pair = adapter_pair("small", h)
    assert h.secret.encode() not in pickle.dumps(pair)
    assert pair_fields({"a": pair})["a"] == {
        "model": "small", "harness": "user", "harness_version": "1", "harness_config_id": "sync"}
    with pytest.warns(RuntimeWarning, match="checkpoint_id"):
        first, second = bound_search(h), bound_search(h)
    assert first.checkpoint_path != second.checkpoint_path
    path = tmp_path / "run.sqlite3"
    with existing_output_directory(tmp_path):
        for n in (0, 2):
            search = bound_search(h, checkpoint_path=path, checkpoint_id="rewrite-v1")
            search.select_best(show_ui=False)
            assert search.restored_cells == n
    assert len(h.calls) == 2
    assert h.secret.encode() not in path.read_bytes()


def test_bound_timeout_without_receipt_stops_and_survives_resume(tmp_path):
    from agentopt.workflow_trace import existing_output_directory

    class Timeout(LocalHarness):
        def run(self, model, question, context):
            self.calls.append(question)
            raise TimeoutError(self.secret)

    h = Timeout()
    with existing_output_directory(tmp_path):
        for _ in range(2):
            search = bound_search(h, checkpoint_path=tmp_path / "run.sqlite3", checkpoint_id="lost",
                                  max_search_cost_usd=.1)
            result = search.select_best(show_ui=False, parallel=False)
            assert result.stop_reason == "search_cost_unknown"
            assert result.unmeasured_failed_attempts == 1 and result.total_evaluations == 0
    assert len(h.calls) == 1


@pytest.mark.parametrize("parallel", [True, False])
def test_agent_factory_returning_async_harness_is_awaited(tmp_path, parallel):
    from agentopt.workflow_trace import existing_output_directory

    with existing_output_directory(tmp_path):
        result = selector(lambda combo: Mixed(combo)).select_best(parallel=parallel, show_ui=False)
    assert result.total_evaluations == 2 and result.selection_cost == pytest.approx(.040016)


@pytest.mark.parametrize("example,expected", [("basic", 4), ("python", 4), ("mixed", 8)])
def test_user_harness_examples(example, expected, tmp_path, monkeypatch):
    from pathlib import Path
    import runpy

    examples = Path(__file__).parents[1] / "examples/selection/local"
    monkeypatch.syspath_prepend(str(examples))
    monkeypatch.delenv("AGENTOPT_GATEWAY_URL", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    script = str(examples / f"harness_{example}.py")
    if example == "python":
        result = runpy.run_path(script)["main"]()
    else:
        result = runpy.run_path(script, run_name="__main__")["result"]
    assert result.total_evaluations == expected and result.get_best().accuracy == 1
    assert result.selection_cost > 0


def test_same_bound_harness_keeps_concurrent_ledgers_separate(tmp_path):
    from threading import Barrier
    from agentopt.workflow_trace import existing_output_directory

    both = Barrier(2)

    class Concurrent(LocalHarness):
        def run(self, model, question, context):
            both.wait(timeout=10)
            assert current_evaluation() is context
            for _ in range(2):
                context.report_usage("draft", model=model, cost_usd=.01 if question == "a" else .02)
            context.report_usage("helper", model="aux", cost_usd=.003)
            return question.upper()

    with existing_output_directory(tmp_path):
        result = bound_search(Concurrent(), checkpoint_path=None).select_best(
            parallel=True, max_concurrent=2, show_ui=False)
    assert result.selection_cost == pytest.approx(.036)
    prices = sorted(point.deployment_cost_usd for point in result.get_best().datapoint_results)
    assert prices == pytest.approx([.013, .023])


def test_existing_two_argument_harness_uses_automatic_proxy(mock_upstream, tmp_path):
    from agentopt import adapter_pair
    from agentopt.workflow_trace import existing_output_directory

    class Existing:
        harness = "existing"

        def run(self, model, question):
            with httpx.Client(trust_env=False) as client:
                response = client.post(mock_upstream.base_url + "/v1/chat/completions",
                                       json={"model": model, "messages": [{"role": "user", "content": question}]})
                return response.json()["choices"][0]["message"]["content"]

    search = ModelSelector(models={"solver": [adapter_pair("test-model", Existing())]},
                           dataset=[("Capital of France?", "Paris")], eval_fn=lambda a, b: a == b,
                           tracker=LLMTracker(cache=False, cache_dir=None), checkpoint_path=None, upload=False,
                           model_prices={"test-model": {"input_price": 1, "output_price": 2}})
    with existing_output_directory(tmp_path):
        result = search.select_best(show_ui=False)
    assert result.get_best().accuracy == 1
    call, = result.get_best().datapoint_results[0].calls
    assert (call.source, call.role, call.model) == ("proxy", "solver", "test-model")
    assert result.selection_cost == pytest.approx(.00002)


def test_public_harness_annotations_are_resolvable():
    from typing import get_args, get_type_hints
    from agentopt import (Dataset, EvaluationContext, GittinsModelSelector, GittinsSelectionResults,
                          HarnessAdapter, ModelsConfig, Preflight, adapter_pair, check_candidates)

    class UserHarness(HarnessAdapter):
        def __init__(self, name):
            self.harness = name

        def run(self, model, question):
            return question

    assert adapter_pair("m", UserHarness("public")).harness == "public"
    assert get_type_hints(ModelHarnessPair) == {
        "model": str, "harness": str, "harness_version": str | None, "harness_config_id": str | None,
    }
    assert get_type_hints(EvaluationContext.report_usage)["token_details"] == dict[str, int] | None
    assert get_type_hints(check_candidates)["models"] == ModelsConfig
    public = get_type_hints(ModelSelector)
    assert public["models"] == ModelsConfig | None
    assert public["dataset"] == Dataset | None
    assert public["preflight"] == Preflight | None
    assert get_type_hints(GittinsModelSelector.select_best)["return"] is GittinsSelectionResults
    signatures = get_args(get_type_hints(HarnessAdapter.run.fget)["return"])
    assert any(get_type_hints(signature.__call__).get("context") is EvaluationContext
               for signature in signatures if isinstance(signature, type))


@pytest.mark.parametrize("settles_during_grace", [True, False])
@pytest.mark.parametrize("bound, parallel", [(True, True), (False, False), (False, True)])
def test_sync_cancellation_accounts_for_nearby_and_late_receipts(tmp_path, settles_during_grace, bound, parallel):
    from threading import Event
    from agentopt.workflow_trace import existing_output_directory

    path = tmp_path / "cancel.db"
    release, finished = Event(), Event()
    owner = loop = None

    def progress(snapshot):
        nonlocal owner, loop
        if snapshot.total_evaluations == 1:
            owner, loop = asyncio.current_task(), asyncio.get_running_loop()

    class Cancelled(LocalHarness):
        def run(self, model, question, *, context):
            self.calls.append(question)
            context.report_usage("first", model=model, cost_usd=.025)
            if len(self.calls) == 2:
                loop.call_soon_threadsafe(owner.cancel)
                if settles_during_grace:
                    loop.call_soon_threadsafe(loop.call_later, .03, release.set)
                try:
                    assert release.wait(5)
                    context.report_usage("last", model=model, cost_usd=.01)
                finally:
                    finished.set()
            return question.upper()

    harness = Cancelled()

    class LegacyAgent:
        def __init__(self, models):
            self.model = models["writer"]

        def run(self, question):
            return harness.run(self.model, question, context=current_evaluation())

    settings = dict(checkpoint_path=path, checkpoint_id="cancel", batch_size=1, max_search_cost_usd=.5)
    if bound:
        search = bound_search(harness, **settings)
    else:
        search = ModelSelector(
            agent=LegacyAgent, models={"writer": ["small"]}, dataset=[("a", "A"), ("b", "B")],
            eval_fn=lambda expected, actual: expected == actual, upload=False, tracker=RecordingTracker(),
            **settings,
        )
    with existing_output_directory(tmp_path):
        try:
            with pytest.raises(asyncio.CancelledError):
                search.select_best(parallel=parallel, show_ui=False, on_update=progress)
            assert len(harness.calls) == 2 and finished.is_set() is settles_during_grace
        finally:
            release.set()
        assert finished.wait(5)
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT charge, unmeasured FROM failed_attempts").fetchall() == [
                ("7/200", 0) if settles_during_grace else ("1/40", 1)]
        resumed = search.select_best(parallel=parallel, show_ui=False)
    if settles_during_grace:
        assert len(harness.calls) == 3 and resumed.selection_cost == pytest.approx(.085)
    else:
        assert len(harness.calls) == 2 and resumed.selection_cost == pytest.approx(.05)
        assert resumed.stop_reason == "search_cost_unknown" and resumed.unmeasured_failed_attempts == 1


def test_queued_sync_worker_never_starts_after_cancellation():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from agentopt.evaluation import evaluation_scope

    started, release, called = Event(), Event(), Event()

    def occupy():
        started.set()
        assert release.wait(5)

    async def cancel_queued(context):
        task = asyncio.create_task(context._run_sync(called.set))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with ThreadPoolExecutor(max_workers=1) as workers:
        blocking = workers.submit(occupy)
        try:
            assert started.wait(5)
            with evaluation_scope(RecordingTracker(), "d", "c", {"solver": "m"}, {}, workers=workers) as context:
                asyncio.run(cancel_queued(context))
        finally:
            release.set()
        blocking.result()
    assert not called.is_set()


def test_cancelled_factory_closes_late_coroutine_without_executing_it(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import inspect
    from threading import Event
    from agentopt.evaluation import evaluation_scope

    monkeypatch.setattr("agentopt.evaluation._RECEIPT_GRACE_SECONDS", .01)
    release = Event()
    returned = []

    async def delayed_call():
        pytest.fail("A cancelled factory must never start a new call")

    async def cancel_running(context):
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def factory():
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            returned.append(delayed_call())
            return returned[-1]

        task = asyncio.create_task(context._run_sync(factory))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with ThreadPoolExecutor(max_workers=1) as workers:
        try:
            with evaluation_scope(RecordingTracker(), "d", "c", {"solver": "m"}, {}, workers=workers) as context:
                asyncio.run(cancel_running(context))
        finally:
            release.set()
    assert inspect.getcoroutinestate(returned[0]) == inspect.CORO_CLOSED


def test_internal_type_error_does_not_retry_harness(tmp_path):
    from agentopt.workflow_trace import existing_output_directory

    class Failing(LocalHarness):
        def run(self, model, question, context):
            self.calls.append(question)
            context.report_usage("draft", model=model, cost_usd=.01)
            raise TypeError(self.secret)

    h = Failing()
    with existing_output_directory(tmp_path), pytest.raises(RuntimeError, match="Evaluation failed"):
        bound_search(h, checkpoint_path=None).select_best(parallel=False, show_ui=False)
    assert len(h.calls) == 1


def test_interrupted_second_call_preserves_first_charge(tmp_path):
    from agentopt.workflow_trace import existing_output_directory

    class LostReview(LocalHarness):
        def run(self, model, question, context):
            self.calls.append(question)
            context.report_usage("draft", model=model, cost_usd=.01)
            context.report_usage("review", model="reviewer")
            raise TimeoutError("No receipt")

    h = LostReview()
    with existing_output_directory(tmp_path):
        for _ in range(2):
            result = bound_search(h, checkpoint_path=tmp_path / "costs.db", checkpoint_id="review-v1",
                                  max_search_cost_usd=.1).select_best(parallel=False, show_ui=False)
            assert result.stop_reason == "search_cost_unknown"
            assert result.selection_cost == pytest.approx(.01)
            assert result.unmeasured_failed_attempts == 1
            assert result.total_evaluations == 0 and not result.recommendations
    assert len(h.calls) == 1


def test_bound_identity_rechecked_before_restoring_completed_search(tmp_path):
    from agentopt.workflow_trace import existing_output_directory

    runner = LocalHarness()
    options = dict(checkpoint_path=tmp_path / "bound.db", checkpoint_id="same")
    with existing_output_directory(tmp_path):
        bound_search(runner, **options).select_best(show_ui=False)
        resume = bound_search(runner, **options)
        runner.harness_config_id = "changed"
        with pytest.raises(ValueError, match="identity changed"):
            resume.select_best(show_ui=False)
    assert len(runner.calls) == 2


@pytest.mark.parametrize("async_run", [False, True])
def test_bound_identity_change_during_execution_preserves_only_expense(tmp_path, async_run):
    from agentopt.workflow_trace import existing_output_directory

    class ChangingHarness(LocalHarness):
        def run(self, model, question, context):
            answer = super().run(model, question, context)
            self.harness_version = "2"
            return answer

    class ChangingAsyncHarness(ChangingHarness):
        async def run(self, model, question, context):
            await asyncio.sleep(0)
            return super().run(model, question, context)

    runner = ChangingAsyncHarness() if async_run else ChangingHarness()
    options = dict(checkpoint_path=tmp_path / "bound.db", checkpoint_id="same", batch_size=1)
    with existing_output_directory(tmp_path):
        with pytest.raises(RuntimeError, match="Evaluation failed"):
            bound_search(runner, **options).select_best(show_ui=False, parallel=False)
        restored = bound_search(LocalHarness(), **options)
        result = restored.select_best(show_ui=False, parallel=False)
    assert restored.restored_cells == 0
    assert result.total_evaluations == 2 and result.selection_cost == pytest.approx(3 * .002014)
