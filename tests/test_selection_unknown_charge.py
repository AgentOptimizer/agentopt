"""Cross-policy regressions for partial results and soft dollar caps."""
import json
from collections import Counter
from threading import Barrier, Event, Lock

import httpx
import pytest

from agentopt import ModelSelector
from agentopt.proxy import LLMTracker


def run_case(method, *, count=6, cap=.02, parallel=False, slots=1, timeout_at=None,
             fail_first=False, checkpoint=None, rendezvous=False, missing_usage_at=None, plot=None, mode="single", batch_size=2, tracker=None):
    calls = []
    questions = []
    lock = Lock()
    arrived = Barrier(2)
    retried = Event()

    def transport(req):
        q = int(json.loads(req.content)["messages"][0]["content"])
        with lock:
            calls.append(q)
            if q not in questions:
                questions.append(q)
            position = questions.index(q) + 1
            attempt = calls.count(q)
        if rendezvous and attempt == 1 and position in (timeout_at, timeout_at + 1):
            arrived.wait(timeout=5)
            if position != timeout_at:
                assert retried.wait(timeout=5)
        if position == timeout_at:
            if attempt <= 2:
                raise httpx.ReadTimeout("mock response lost after dispatch", request=req)
            retried.set()
        if position == missing_usage_at:
            return httpx.Response(200, json={"model": "metered"})
        return httpx.Response(200, json={"model": "metered",
            "usage": {"prompt_tokens": 100 + q, "completion_tokens": 0}})

    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        class Agent:
            def __init__(self, models):
                self.model = models["solver"]

            def run(self, q):
                for attempt in range(3):
                    try:
                        client.post("http://127.0.0.1/v1/chat/completions", json={
                            "model": self.model, "messages": [{"role": "user", "content": str(q)}]})
                        break
                    except httpx.ReadTimeout:
                        if attempt == 2:
                            raise
                if fail_first and q == 0:
                    raise ValueError("first score unavailable")
                return q / count

        options = {"sample_fraction": 1} if method == "bayesian" else {
            "objective_mode": mode, "batch_size": batch_size, "checkpoint_path": checkpoint,
            "checkpoint_id": "unknown-cost-fixture" if checkpoint else None}
        if method == "ucb":
            options = {}
        selector = ModelSelector(method=method, agent=Agent, models={"solver": ["metered"]},
            dataset=[(i, None) for i in range(count)], eval_fn=lambda _, actual: actual,
            max_search_cost_usd=cap, tracker=tracker if tracker is not None else LLMTracker(cache=False),
            model_prices={"metered": {"input_price": 1, "output_price": 0}}, **options)
        view = {"show_ui": plot} if plot is not None else {}
        result = selector.select_best(parallel=parallel, max_concurrent=slots, **view)
    return result, calls


@pytest.mark.parametrize("parallel", [False, True])
def test_bo_partial_question_identity(parallel):
    pytest.importorskip("botorch")
    result, calls = run_case("bayesian", count=4, fail_first=True, parallel=parallel, slots=2)
    assert sorted(calls) == list(range(4))
    expected = [(q, q / 4, {"metered": 100 + q}) for q in (1, 2, 3)]
    cells = result.results[0].datapoint_results
    assert [(c.datapoint_index, c.score, c.input_tokens) for c in cells] == expected
    payload = json.loads(result.model_dump_json())
    assert [(c["datapoint_index"], c["score"], c["input_tokens"])
            for c in payload["results"][0]["datapoint_results"]] == expected


@pytest.mark.parametrize("mode", ["single", "multi"])
@pytest.mark.parametrize("timeout_at", [1, 3])
def test_gittins_stops_and_restores_unknown_charge(tmp_path, mode, timeout_at):
    path = tmp_path / "resume.db"
    options = dict(timeout_at=timeout_at, checkpoint=path, mode=mode)
    result, calls = run_case("gittins", **options)
    assert result.stop_reason == "search_cost_unknown"
    assert result.total_evaluations == timeout_at
    assert sorted(Counter(calls).values()) == [1] * (timeout_at - 1) + [3]
    assert result.unmeasured_failed_attempts == 1
    assert result.selection_cost == pytest.approx(sum(100 + q for q in set(calls)) / 1e6)
    if timeout_at == 3:
        assert result.pending_batch_evaluations == 1
    for cap in (.02, .10):
        restored, calls = run_case("gittins", cap=cap, checkpoint=path, mode=mode)
        assert calls == []
        assert restored.stop_reason == "search_cost_unknown"
        assert restored.total_evaluations == result.total_evaluations
        assert restored.selection_cost == result.selection_cost
        assert restored.unmeasured_failed_attempts == 1


@pytest.mark.parametrize("cap,slots,expected", [(None, 1, 6), (.02, 1, 1), (.02, 2, 2)])
def test_bayesian_unknown_charge_admission(cap, slots, expected):
    pytest.importorskip("botorch")
    result, calls = run_case("bayesian", timeout_at=1, cap=cap, parallel=slots>1,
                             slots=slots, rendezvous=slots>1)
    assert set(calls) == set(range(expected))
    assert len(calls) == expected + 2
    assert result.total_evaluations == expected
    assert result.selection_cost == pytest.approx(sum(100 + q for q in range(expected)) / 1e6)
    assert json.loads(result.model_dump_json())["unmeasured_failed_attempts"] == 1
    if cap is not None:
        assert result.stop_reason == "search_cost_unknown"


def test_gittins_drains_inflight_search_without_refilling_slots(tmp_path):
    options = dict(count=12, mode="multi", batch_size=4, slots=2, parallel=True,
                   checkpoint=tmp_path / "concurrent.db")
    result, calls = run_case("gittins", timeout_at=5, rendezvous=True, **options)
    assert len(set(calls)) == result.total_evaluations == 6
    assert len(calls) == 8
    assert result.stop_reason == "search_cost_unknown"
    assert result.pending_batch_evaluations == 2
    assert result.unmeasured_failed_attempts == 1
    assert result.selection_cost == pytest.approx(sum(100 + q for q in set(calls)) / 1e6)
    restored, calls = run_case("gittins", **options)
    assert not calls
    assert restored.total_evaluations == 6 and restored.pending_batch_evaluations == 2
    assert restored.selection_cost == result.selection_cost
    assert restored.stop_reason == "search_cost_unknown"


@pytest.mark.parametrize("method,mode,at,parallel", [
    ("gittins", "single", 2, False), ("gittins", "multi", 3, False),
    ("ucb", "single", 2, True),
    ("bayesian", "single", 2, False), ("bayesian", "single", 2, True),
])
def test_missing_usage_stops_with_measured_cells(tmp_path, method, mode, at, parallel):
    if method == "bayesian":
        pytest.importorskip("botorch")
    checkpoint = tmp_path / "usage.db" if method == "gittins" else None
    options = dict(mode=mode, checkpoint=checkpoint, parallel=parallel)
    result, calls = run_case(method, missing_usage_at=at, **options)
    assert len(calls) == at
    assert result.stop_reason == "search_cost_unknown"
    assert result.unmeasured_failed_attempts == 1
    assert result.total_evaluations == at - 1
    assert result.selection_cost == pytest.approx(sum(100 + q for q in calls[:-1]) / 1e6)
    payload = json.loads(result.model_dump_json())
    assert payload["total_evaluations"] == at - 1
    cells = [cell for row in payload["results"] for cell in row["datapoint_results"]]
    assert sorted(cell["datapoint_index"] for cell in cells) == sorted(calls[:-1])
    if checkpoint:
        restored, calls = run_case(method, **options)
        assert not calls
        assert restored.stop_reason == "search_cost_unknown"
        assert restored.total_evaluations == result.total_evaluations
        assert restored.selection_cost == result.selection_cost


def test_gittins_plot_shows_known_amount_and_final_result_reports_unknown(tmp_path, capsys):
    from examples.selection.benchmark_runner import show_progress
    from agentopt.visualization import LiveParetoPlot

    plot = LiveParetoPlot(total_questions=6, output=tmp_path / "partial.png", show_window=False)
    try:
        result, calls = run_case("gittins", mode="multi", missing_usage_at=2, plot=plot)
        assert result.is_final and result.total_evaluations == 1 and len(calls) == 2
        assert plot.metric_values[1].get_text() == f"${result.selection_cost:.4f}"
        assert json.loads(result.model_dump_json())["unmeasured_failed_attempts"] == 1
        capsys.readouterr()
        show_progress(result.model_copy(update={"is_final": False}), total_questions=6)
        assert "at least" not in capsys.readouterr().out
        show_progress(result, total_questions=6)
        assert f"at least ${result.selection_cost:.6f} (some requests have unknown charges)" in capsys.readouterr().out
        assert plot.output.is_file()
    finally:
        plot.plt.close(plot.figure)


@pytest.mark.parametrize("method", ["bayesian", "ucb"])
def test_previous_unknown_charge_does_not_affect_next_selection(method):
    if method == "bayesian":
        pytest.importorskip("botorch")
    tracker = LLMTracker(cache=False)
    first, _ = run_case(method, count=2, missing_usage_at=2, tracker=tracker)
    assert first.unmeasured_failed_attempts == 1
    second, calls = run_case(method, count=2, tracker=tracker)
    assert sorted(calls) == [0, 1]
    assert second.total_evaluations == 2 and second.unmeasured_failed_attempts == 0
    assert second.selection_cost == pytest.approx(.000201)
    row = second.results[0]
    assert row.input_tokens == {"metered": 201}
    assert sorted((dp.datapoint_index, dp.input_tokens["metered"])
                  for dp in row.datapoint_results) == [(0, 100), (1, 101)]
