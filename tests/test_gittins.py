"""Live-selector contract, cost budgets, and two-axis recommendation tests."""

import contextvars
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from agentopt import ModelSelector
from agentopt.model_selection.gittins import GittinsModelSelector
from agentopt.model_selection.gittins_statistics import (
    GaussianPosterior, finite_dataset_moments, fit_warm_start, raw_pareto_front_indices,
    fit_latency_prior, raw_pareto_front_indices_3d,
)


class RecordingTracker:
    """Records actual token attribution without network calls or matrix lookups."""

    def __init__(self, cached=False):
        self.records = []
        self.active = contextvars.ContextVar("gittins_test_session")
        self.stopped = False
        self.started = False
        self.cached = cached

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    @contextmanager
    def track(self, data_id, combo_id):
        token = self.active.set((data_id, combo_id))
        try:
            yield SimpleNamespace()
        finally:
            self.active.reset(token)

    def record(self, model, input_tokens):
        data_id, combo_id = self.active.get()
        self.records.append(SimpleNamespace(model=model, prompt_tokens=input_tokens,
                                            completion_tokens=0, data_id=data_id,
                                            combo_id=combo_id, cached=self.cached))

    def get_records(self):
        return list(self.records)

    def get_usage(self, data_id=None, combo_id=None):
        tokens = {}
        for r in self.records:
            if (data_id is None or r.data_id == data_id) and (combo_id is None or r.combo_id == combo_id):
                tokens[r.model] = tokens.get(r.model, 0) + r.prompt_tokens
        return {model: (count, 0) for model, count in tokens.items()}

    def get_cached_latency(self, data_id):
        return 0.0


def make_selector(*, mode="multi", count=8, tracker=None, outcomes=None, tokens=None,
                  async_agent=False, batch_size=2, **kwargs):
    tracker = tracker or RecordingTracker()
    outcomes = outcomes or {"cheap": 0.6, "middle": 0.8, "expensive": 0.9, "dominated": 0.5}
    tokens = tokens or {"cheap": 1000, "middle": 3000, "expensive": 10000, "dominated": 4000}

    class Agent:
        def __init__(self, models):
            self.model = models["solver"]

        def run(self, question):
            tracker.record(self.model, tokens[self.model])
            value = outcomes[self.model]
            return value(question) if callable(value) else value

    class AsyncAgent(Agent):
        async def run(self, question):
            return super().run(question)

    kwargs.setdefault("checkpoint_path", None)  # Independent mock runs unless the test requests persistence.
    selector = ModelSelector(agent=AsyncAgent if async_agent else Agent,
                             models={"solver": list(outcomes)},
                             eval_fn=lambda expected, actual: actual,
                             dataset=[(i, None) for i in range(count)],
                             method="gittins", objective_mode=mode,
                             tracker=tracker, model_prices={m: {"input_price": 1, "output_price": 0} for m in outcomes},
                             batch_size=batch_size, grid_size=33,
                             **kwargs)
    return selector, tracker


def test_complete_multi_frontier_and_explicit_preference():
    selector, tracker = make_selector(count=2)
    result = selector.select_best()
    assert result.stop_reason == "all_arms_completed"
    assert result.total_evaluations == 8
    assert tracker.stopped
    axes = result.model_dump(mode="json")["matrix"]
    assert axes["latency_metric"] == "agent_runtime_with_cache_adjustment_seconds"
    assert axes["question_ids"] == ["0", "1"]
    assert {c["roles"]["solver"] for c in axes["configurations"]} == {r.combo["solver"] for r in result}
    assert result.get_best() is None
    assert result.get_best_combo() is None
    assert [r.combo["solver"] for r in result.recommendations] == ["cheap", "middle", "expensive"]
    assert all(r.accuracy_std == 0 and r.cost_std_usd == 0 for r in result.recommendations)
    assert result.choose(max_cost_usd=0.004).combo == {"solver": "middle"}
    assert result.choose(min_score=0.85).combo == {"solver": "expensive"}
    assert result.choose(cost_weight=100).combo == {"solver": "cheap"}
    assert result.choose(max_cost_usd=0.0001) is None
    with pytest.raises(ValueError, match="Specify"):
        result.choose()
    assert all(not r.is_best for r in result)
    assert result.selection_cost == pytest.approx(0.036)


@pytest.mark.parametrize(("limits", "reason", "evaluations"), [
    ({}, "all_arms_completed", 24),
    ({"max_total_question_evaluations": 22}, "question_budget", 22),
    ({"max_search_cost_usd": 0.106}, "search_cost_budget", 22),
])
def test_multi_continues_with_frozen_eta_until_budget_or_completion(caplog, limits, reason, evaluations):
    selector, tracker = make_selector(count=8, outcomes={"cheap": 1.0, "middle": 0.2, "expensive": 0.1},
                                      eta_decay=0.01, **limits)
    with caplog.at_level("DEBUG", logger="agentopt.model_selection.gittins"):
        result = selector.select_best(parallel=False)

    milestone, = [record for record in caplog.records if record.msg.startswith("CC-Gittins froze eta")]
    eta, count, spend, recommendations = milestone.args
    assert count < result.total_evaluations
    assert spend < result.selection_cost
    assert recommendations == ["solver=cheap"]
    assert result.direction_eta == list(eta)
    assert result.stop_reason == reason
    assert result.total_evaluations == len(tracker.records) == evaluations
    for record in result:
        ids = [dp.datapoint_index for dp in record.datapoint_results]
        assert len(set(ids)) == len(ids)


def test_two_node_workflow_cost_and_combination_recommendations():
    tracker = RecordingTracker()
    tokens = {"p-cheap": 1000, "p-strong": 2000, "s-cheap": 1000, "s-strong": 4000}

    class Agent:
        def __init__(self, models):
            self.models = models

        def run(self, question):
            for model in self.models.values():
                tracker.record(model, tokens[model])
            return (0.6 + 0.2 * (self.models["planner"] == "p-strong")
                    + 0.15 * (self.models["solver"] == "s-strong"))

    selector = ModelSelector(agent=Agent, method="gittins", objective_mode="multi",
                             models={"planner": ["p-cheap", "p-strong"], "solver": ["s-cheap", "s-strong"]},
                             dataset=[(i, None) for i in range(2)], eval_fn=lambda expected,actual:actual,
                             tracker=tracker, batch_size=2, warm_start_batch_size=2,
                             model_prices={m: {"input_price": 1, "output_price": 0} for m in tokens})
    result = selector.select_best()
    assert result.total_evaluations == 8
    assert result.selection_cost == pytest.approx(0.032)
    assert len(result.recommendations) == 3
    assert result.choose(max_cost_usd=0.004).combo == {"planner": "p-strong", "solver": "s-cheap"}
    assert all(len(record.input_tokens) == 2 for record in result)
    for record in result.model_dump(mode="json")["results"]:
        for cell in record["datapoint_results"]:
            assert cell["deployment_cost_usd"] == pytest.approx(sum(cell["input_tokens"].values()) / 1_000_000)


@pytest.mark.parametrize("async_agent", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_single_dispatch_and_async_evaluation(async_agent, parallel):
    selector, tracker = make_selector(mode="single", count=5, async_agent=async_agent)
    assert isinstance(selector, GittinsModelSelector)
    result = selector.select_best(parallel=parallel, max_concurrent=2)
    assert len(result.recommendations) == 1
    assert sum(r.is_best for r in result) == 1
    assert result.get_best_combo() == {"solver": "expensive"}
    assert result.get_best().model_name == result.recommendations[0].model_name
    assert tracker.stopped
    # Original dataset IDs survive arbitrary per-arm permutations and short tails.
    for record in result:
        ids = [dp.datapoint_index for dp in record.datapoint_results]
        assert len(ids) == len(set(ids))
        assert all(0 <= q < 5 for q in ids)


def test_single_weighted_objective_uses_frozen_warm_scales():
    selector, _ = make_selector(mode="single", count=2, lambda_cost=1.0)
    result = selector.select_best()
    assert result.get_best_combo() == {"solver": "cheap"}
    assert result.get_best().combined_objective == pytest.approx(0.6)
    expensive = next(r for r in result if "expensive" in r.model_name)
    assert expensive.combined_objective == pytest.approx(-0.1)


def test_cell_budget_returns_terminal_recommendation_from_observed_data_only():
    outcomes = {m: (lambda q: 1.0 if q == 7 else 0.0) for m in ("cheap", "middle")}
    selector, tracker = make_selector(count=8, outcomes=outcomes, observation_budget_fraction=0.25)
    result = selector.select_best()
    assert result.stop_reason == "question_budget"
    assert result.total_evaluations == 4  # all spent on the mandatory warm start
    assert len(tracker.records) == 4
    assert len(result.results) == 2
    assert all(len(r.datapoint_results) == 2 for r in result)
    # Recompute finite prediction independently for the observed warm data.
    calibration = fit_warm_start([selector._scores[i] for i in range(2)], selector._costs)
    for recommendation in result.recommendations:
        arm = selector._names.index(recommendation.model_name)
        observation = calibration.observations(selector._scores[arm], selector._costs[arm])
        posterior = calibration.posterior(selector._scores[arm], selector._costs[arm])
        expected = (observation.sum(axis=0) + 6 * posterior.mean) / 8
        np.testing.assert_allclose([recommendation.accuracy, recommendation.cost_usd], expected)


def test_dollar_reservation_stops_without_spending_next_batch():
    selector, tracker = make_selector(count=8, max_search_cost_usd=0.037)
    result = selector.select_best()
    assert result.stop_reason == "search_cost_budget"
    assert result.total_evaluations == 8
    assert len(tracker.records) == 8
    assert result.selection_cost == pytest.approx(0.036)
    assert result.search_cost_overshoot_usd == 0
    assert result.recommendations


def test_warm_budget_exhaustion_returns_records_without_inventing_recommendations():
    selector, tracker = make_selector(max_search_cost_usd=0.0015)
    result = selector.select_best()
    assert result.stop_reason == "warm_start_budget"
    assert result.total_evaluations == 1
    assert result.recommendations == []
    assert result.get_best() is None
    assert result.selection_cost == pytest.approx(0.001)
    assert result.search_cost_overshoot_usd == 0
    assert tracker.stopped


def test_actual_cost_overshoot_is_reported_and_no_more_batches_are_launched():
    tracker = RecordingTracker()
    selector, _ = make_selector(outcomes={"cheap": 0.8}, count=8, tracker=tracker, max_search_cost_usd=0.005)
    original = tracker.record
    def costly_after_warm(model, input_tokens):
        original(model, input_tokens if len(tracker.records) < 2 else 10000)
    tracker.record = costly_after_warm
    result = selector.select_best()
    assert result.stop_reason == "search_cost_budget"
    assert result.total_evaluations == 4
    assert result.selection_cost == pytest.approx(0.022)
    assert result.search_cost_overshoot_usd == pytest.approx(0.017)


def test_cached_workflow_cost_is_separate_from_new_search_charges():
    tracker = RecordingTracker(cached=True)
    selector, _ = make_selector(count=2, tracker=tracker, max_search_cost_usd=0.0001)
    result = selector.select_best()
    assert result.selection_cost == 0
    assert result.stop_reason == "all_arms_completed"
    assert result.choose(max_cost_usd=0.004).combo == {"solver": "middle"}
    assert result.choose(max_cost_usd=0.004).cost_usd == pytest.approx(0.003)


def test_single_natural_stop_is_reached_without_evaluating_all_arms():
    selector, _ = make_selector(mode="single", count=6,
                               outcomes={"cheap": 1.0, "middle": 0.0},
                               score_noise_variance=1e-8, prior_variance=1e-8,
                               stop_on_recommendation=True)
    result = selector.select_best()
    assert result.stop_reason == "gittins_stop"
    assert result.total_evaluations < 12
    assert result.direction_eta == [1.0]
    assert result.get_best_combo() == {"solver": "cheap"}


def test_min_samples_gate_can_produce_empty_set():
    selector, _ = make_selector(count=2, recommendation_min_samples=3)
    result = selector.select_best()
    assert result.recommendations == []
    assert result.get_best() is None


def test_invalid_configuration_does_not_start_tracker():
    for kwargs in ({"objective_mode": "wrong"}, {"batch_size": 0}, {"eta_decay": 1},
                   {"max_search_cost_usd": float("nan")}, {"observation_budget_fraction": 0.01},
                   {"objective_mode": "multi", "lambda_cost": 0.1}):
        tracker = RecordingTracker()
        with pytest.raises(ValueError):
            GittinsModelSelector(agent=object, models={"solver": ["cheap"]},
                                 eval_fn=lambda a, b: 1, dataset=[(i, 1) for i in range(8)], tracker=tracker, **kwargs)
        assert not tracker.started


def test_missing_required_scipy_fails_before_tracking(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "scipy", None)
    for method in ("auto", "gittins"):
        tracker = RecordingTracker()
        with pytest.raises(ImportError, match="SciPy is required"):
            ModelSelector(agent=object, models={"solver": ["cheap"]},
                          eval_fn=lambda a, b: 1, dataset=[(1, 1)], tracker=tracker,
                          method=method)
        assert not tracker.started


def test_multi_adaptive_search_is_reproducible_and_observations_are_shared():
    outputs = []
    for _ in range(2):
        selector, tracker = make_selector(count=7, observation_budget_fraction=0.65)
        result = selector.select_best(parallel=True, max_concurrent=2)
        assert result.total_evaluations <= 19
        assert result.total_evaluations == len(tracker.records)
        for record in result:
            questions = [dp.datapoint_index for dp in record.datapoint_results]
            assert len(questions) == len(set(questions))
        outputs.append(([[dp.datapoint_index for dp in record.datapoint_results] for record in result],
                        [r.model_name for r in result.recommendations], result.stop_reason))
    assert outputs[0] == outputs[1]


def test_prior_tracker_records_are_not_charged_to_new_selection():
    tracker = RecordingTracker()
    tracker.records.append(SimpleNamespace(model="unknown-old-model", prompt_tokens=1000000,
                                           completion_tokens=0, cached=False,
                                           data_id="old", combo_id="old"))
    selector, _ = make_selector(count=2, tracker=tracker)
    result = selector.select_best()
    assert result.selection_cost == pytest.approx(0.036)


def test_zero_cost_workflows_and_nondefault_score_bounds():
    selector, _ = make_selector(mode="single", count=3, outcomes={"cheap": 7.0, "middle": 9.0},
                               tokens={"cheap": 0, "middle": 0}, score_bounds=(0.0, 10.0))
    result = selector.select_best()
    assert result.get_best_combo() == {"solver": "middle"}
    assert result.selection_cost == 0
    assert result.recommendations[0].accuracy > 7


def test_live_token_metrics_do_not_accumulate_previous_runs():
    tracker = RecordingTracker()
    runs = []
    for _ in range(2):
        selector, _ = make_selector(count=2, tracker=tracker)
        result = selector.select_best()
        runs.append([(r.model_name, r.total_input_tokens, r.price) for r in result])
        assert result.selection_cost == pytest.approx(0.036)
    assert runs[0] == runs[1]


def test_failed_evaluation_stops_tracker():
    selector, tracker = make_selector(outcomes={"cheap": lambda q: (_ for _ in ()).throw(ValueError("failed"))})
    with pytest.raises(RuntimeError, match="Evaluation failed"):
        selector.select_best()
    assert tracker.stopped


def test_untracked_llm_usage_is_rejected_instead_of_assuming_zero_spend():
    selector, tracker = make_selector()
    tracker.record = lambda model, count: None
    with pytest.raises(ValueError, match="No LLM token usage"):
        selector.select_best()
    assert tracker.stopped


@pytest.mark.parametrize("failure, retry_in_agent, expected_unknown, expected_calls, expected_cells", [
    ("missing_usage", False, 1, 1, 0), ("read_timeout", False, 1, 1, 0),
    ("read_timeout", True, 1, 2, 1), ("connect_timeout", False, 0, 2, 1),
])
def test_unmeasured_attempts_across_retry_and_resume(tmp_path, failure, retry_in_agent, expected_unknown,
                                                    expected_calls, expected_cells):
    import sqlite3
    import httpx
    from agentopt.proxy import LLMTracker

    requests = []

    def upstream(request):
        requests.append(request)
        if len(requests) == 1 and failure.endswith("timeout"):
            exception = httpx.ReadTimeout if failure == "read_timeout" else httpx.ConnectTimeout
            raise exception("mock transport timeout", request=request)
        body = {"model": "paid", "answer": "OK"}
        if len(requests) > 1:
            body["usage"] = {"prompt_tokens": 10, "completion_tokens": 10}
        return httpx.Response(200, json=body)

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        class Agent:
            def __init__(self, models):
                self.model = models["answer"]

            def run(self, q):
                payload = {"model": self.model, "messages": [{"role": "user", "content": str(q)}]}
                url = "https://billing.invalid/v1/chat/completions"
                try:
                    response = client.post(url, json=payload)
                except httpx.ReadTimeout:
                    if not retry_in_agent:
                        raise
                    response = client.post(url, json=payload)
                return response.json()["answer"]

        checkpoint = tmp_path / "run.db"

        def selector():
            return ModelSelector(
                agent=Agent, models={"answer": ["paid"]}, dataset=[(q, "OK") for q in range(6)],
                eval_fn=lambda expected, answer: float(expected == answer),
                model_prices={"paid": {"input_price": 2, "output_price": 8}}, max_search_cost_usd=.000001,
                tracker=LLMTracker(cache=True, cache_dir=tmp_path / "cache"),
                checkpoint_path=checkpoint, checkpoint_id="billing-test",
            )

        if not retry_in_agent:
            if failure == "missing_usage":
                initial = selector().select_best()
                assert initial.stop_reason == "search_cost_unknown"
                assert initial.total_evaluations == 0 and initial.unmeasured_failed_attempts == 1
            else:
                with pytest.raises(RuntimeError, match="Evaluation failed"):
                    selector().select_best()
            assert len(requests) == 1
            with sqlite3.connect(checkpoint) as db:
                assert db.execute("SELECT count(*) FROM cells").fetchone()[0] == 0
        result = selector().select_best()
        assert len(requests) == expected_calls and result.total_evaluations == expected_cells
        assert result.selection_cost == pytest.approx(.0001 * expected_cells)
        assert result.model_dump(mode="json")["unmeasured_failed_attempts"] == expected_unknown
        assert result.stop_reason == ("search_cost_unknown" if expected_unknown else "warm_start_budget")
        restored = selector().select_best()
        assert len(requests) == expected_calls and restored.unmeasured_failed_attempts == expected_unknown
        assert restored.total_evaluations == expected_cells and restored.stop_reason == result.stop_reason
        assert restored.selection_cost == result.selection_cost


def test_unpriced_usage_stops_tracker():
    selector, tracker = make_selector()
    original = tracker.record
    tracker.record = lambda model, count: original("unknown-unpriced-model", count)
    with pytest.raises(ValueError, match="supply model_prices"):
        selector.select_best()
    assert tracker.stopped


def test_prediction_moments_have_correct_partial_and_complete_limits():
    posterior = GaussianPosterior(np.array([0.8, 0.003]), np.array([0.04, 1e-6]))
    mean, variance = finite_dataset_moments(posterior, np.array([1.0, 0.002]), 2, 4, np.array([0.25, 2e-6]))
    np.testing.assert_allclose(mean, [0.65, 0.002])
    np.testing.assert_allclose(variance, [0.04125, 5e-7])
    complete_mean, complete_var = finite_dataset_moments(posterior, np.array([3.0, 0.012]), 4, 4, np.array([0.25, 2e-6]))
    np.testing.assert_allclose(complete_mean, [0.75, 0.003])
    np.testing.assert_array_equal(complete_var, [0, 0])


def test_pareto_sweep_preserves_ties_and_matches_pairwise_dominance():
    points = np.array([[0.8, 0.002], [0.8, 0.002], [0.9, 0.004], [0.7, 0.002], [0.8, 0.005]])
    assert raw_pareto_front_indices(points) == (0, 1, 2)
    points = np.random.default_rng(42).random((100, 2))
    expected = tuple(i for i, p in enumerate(points) if not any(
        q[0] >= p[0] and q[1] <= p[1] and (q[0] > p[0] or q[1] < p[1]) for q in points))
    assert raw_pareto_front_indices(points) == expected


def test_warm_calibration_matches_raw_mean_protocol():
    scores = [[0, 1], [1, 1]]
    costs = [[0.001, 0.003], [0.002, 0.006]]
    calibration = fit_warm_start(scores, costs)
    np.testing.assert_allclose(calibration.prior_mean, [0.75, 0.003])
    np.testing.assert_allclose(calibration.prior_variance, [0.04, 2e-6])
    np.testing.assert_allclose(calibration.question_noise, [0.25, 5e-6])
    posterior = calibration.posterior(scores[0], costs[0])
    expected_variance = 1 / (1 / calibration.prior_variance + 2 / calibration.question_noise)
    expected_mean = expected_variance * (calibration.prior_mean / calibration.prior_variance
                                         + 2 * np.array([0.5, 0.002]) / calibration.question_noise)
    np.testing.assert_allclose(posterior.mean, expected_mean)
    np.testing.assert_allclose(posterior.variance, expected_variance)


@pytest.mark.parametrize("mode", ["single", "multi"])
def test_real_tracker_http_calls_produce_costs_and_recommendations(mock_upstream, mode):
    import httpx
    from agentopt import LLMTracker

    class Agent:
        def __init__(self, models):
            self.model = models["solver"]

        def run(self, question):
            with httpx.Client(base_url=mock_upstream.base_url, trust_env=False) as client:
                response = client.post("/v1/chat/completions", json={
                    "model": self.model, "messages": [{"role": "user", "content": str(question)}],
                })
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]

    tracker = LLMTracker(cache=False, cache_dir=None)
    selector = ModelSelector(agent=Agent, models={"solver": ["gpt-4o-mini"]},
                             eval_fn=lambda expected, actual: float(actual == expected),
                             dataset=[("capital", "Paris"), ("another", "Paris")],
                             method="gittins", objective_mode=mode, tracker=tracker,
                             checkpoint_path=None,  # Exercise the local HTTP session on every run.
                             warm_start_batch_size=1, batch_size=1, grid_size=17,
                             model_prices={"gpt-4o-mini": {"input_price": 1, "output_price": 2}})
    result = selector.select_best(parallel=True, max_concurrent=2)
    assert result.total_evaluations == 2
    assert result.selection_cost == pytest.approx(0.00004)
    assert result.recommendations[0].cost_usd == pytest.approx(0.00002)
    assert result.recommendations[0].accuracy == 1
    assert len({r.data_id for r in tracker.get_records()}) == 2
    assert mock_upstream.request_count == 2


def test_warm_size_compatibility_alias():
    options = dict(agent=object, models={"solver": ["cheap"]}, dataset=[(i, None) for i in range(5)],
                   eval_fn=lambda expected, actual: 1, tracker=RecordingTracker(), checkpoint_path=None)
    for sizes in ({"batch_size": 3}, {"warm_start_batch_size": 3},
                  {"batch_size": 3, "warm_start_batch_size": 3}):
        selector = ModelSelector(**options, **sizes)
        assert selector.warm_size == selector.batch_size == 3
    with pytest.raises(ValueError, match="must match batch_size"):
        ModelSelector(**options, batch_size=3, warm_start_batch_size=5)


def test_pareto_front_3d_keeps_only_nondominated_and_equal_points():
    points = [
        [0.9, 0.010, 5.0],   # best score
        [0.8, 0.002, 5.0],   # cheapest
        [0.8, 0.010, 1.0],   # fastest
        [0.7, 0.010, 5.0],   # dominated by the first row
        [0.8, 0.002, 5.0],   # equal to row 1, kept like the 2D filter
    ]
    assert raw_pareto_front_indices_3d(points) == (0, 1, 2, 4)
    assert raw_pareto_front_indices_3d([]) == ()
    with pytest.raises(ValueError, match="K, 3"):
        raw_pareto_front_indices_3d([[0.5, 1.0]])


def test_latency_is_third_objective_only_when_requested():
    import time
    delay = {"cheap": 0.02, "middle": 0.0, "expensive": 0.0, "dominated": 0.02}
    outcomes = {"cheap": 0.6, "middle": 0.8, "expensive": 0.9, "dominated": 0.5}

    def slow(model):
        def run(question):
            time.sleep(delay[model])
            return outcomes[model]
        return run

    wrapped = {m: slow(m) for m in outcomes}
    base, _ = make_selector(count=2, outcomes=wrapped)
    two_d = base.select_best()
    assert all(r.latency_seconds is None for r in two_d.recommendations)
    assert [r.combo["solver"] for r in two_d.recommendations] == ["cheap", "middle", "expensive"]

    selector, _ = make_selector(count=2, outcomes=wrapped, report_latency=True)
    result = selector.select_best()
    assert all(r.latency_seconds is not None and r.latency_seconds >= 0 for r in result.recommendations)
    by_model = {r.combo["solver"]: r for r in result.recommendations}
    # "cheap" is slow but still non-dominated on cost; "dominated" stays out.
    assert "dominated" not in by_model
    assert by_model["cheap"].latency_seconds > by_model["middle"].latency_seconds
    fastest = result.choose(max_latency_seconds=0.01)
    assert fastest.combo["solver"] in {"middle", "expensive"}
    assert result.choose(max_latency_seconds=0.01, max_cost_usd=0.0001) is None
    with pytest.raises(ValueError, match="Specify"):
        result.choose()


def test_latency_limit_requires_report_latency_and_multi_mode():
    selector, _ = make_selector(count=2)
    result = selector.select_best()
    with pytest.raises(ValueError, match="report_latency=True"):
        result.choose(max_latency_seconds=1.0)
    with pytest.raises(ValueError, match="multi mode"):
        make_selector(mode="single", report_latency=True)
    with pytest.raises(ValueError, match="boolean"):
        make_selector(report_latency="yes")


def test_latency_prior_mirrors_cost_prior_and_validates():
    prior_mean, prior_var, noise = fit_latency_prior([[1.0, 3.0], [5.0, 7.0]])
    assert prior_mean == pytest.approx(4.0)
    assert prior_var == pytest.approx(np.var([2.0, 6.0], ddof=1))
    assert noise == pytest.approx(2.0)  # average within-arm sample variance
    assert fit_latency_prior([[0.0, 0.0]])[1] > 0  # floors keep variances positive
    with pytest.raises(ValueError, match="nonnegative"):
        fit_latency_prior([[1.0, -1.0]])


@pytest.mark.parametrize("report_latency", [False, True])
def test_latency_limit_on_empty_recommendations(report_latency):
    selector, _ = make_selector(report_latency=report_latency, max_search_cost_usd=0.0015)
    result = selector.select_best(parallel=False)
    assert result.stop_reason == "warm_start_budget"
    assert result.recommendations == []
    if report_latency:
        assert result.choose(max_latency_seconds=1.0) is None
    else:
        with pytest.raises(ValueError, match="report_latency=True"):
            result.choose(max_latency_seconds=1.0)


def test_latency_dp_matches_recommendation_variance_after_warm_start(monkeypatch):
    from agentopt.model_selection.gittins_schedules import finite_benchmark_schedule

    selector, _ = make_selector(count=8, outcomes={"a": 0.5, "b": 0.5},
                                tokens={"a": 1000, "b": 1000}, report_latency=True,
                                max_total_question_evaluations=4)
    evaluate = selector._evaluate_new_cell
    warm_latencies = [iter([1.0, 3.0]), iter([5.0, 7.0])]

    async def timed_cell(arm, question, agent, parallel):
        dp, cost, charge = await evaluate(arm, question, agent, parallel)
        dp.latency_seconds = next(warm_latencies[arm])
        return dp, cost, charge

    monkeypatch.setattr(selector, "_evaluate_new_cell", timed_cell)
    result = selector.select_best(parallel=False)
    recommendation = next(r for r in result.recommendations if r.combo["solver"] == "a")
    _, initial_var, noise = selector._active_state(0, 2)
    schedule, _ = finite_benchmark_schedule([initial_var], [noise], n_total=8, n_observed=2, batch_size=2)
    # The latency axis divides seconds by the largest warm arm mean (6 s).
    assert schedule[0, 0] * 6.0**2 == pytest.approx(0.6875)
    assert recommendation.latency_std_seconds**2 == pytest.approx(schedule[0, 0] * 6.0**2)


def test_latency_uses_conservative_posterior_when_arms_are_partly_observed():
    import time

    def timed(delay, score):
        def run(question):
            time.sleep(delay * (1 + question % 3))
            return score
        return run

    outcomes = {"cheap": timed(0.004, 0.6), "middle": timed(0.002, 0.8),
                "expensive": timed(0.001, 0.9), "dominated": timed(0.004, 0.5)}
    selector, _ = make_selector(count=8, outcomes=outcomes, report_latency=True,
                                max_total_question_evaluations=18)
    result = selector.select_best()
    assert result.recommendations
    partial = [r for r in result.recommendations if r.observed_samples < 8]
    assert partial, "test needs at least one partially evaluated recommendation"
    for r in partial:
        assert r.latency_std_seconds > 0
        assert r.conservative_latency_seconds == pytest.approx(r.latency_seconds + r.latency_std_seconds)
    for r in result.recommendations:
        assert r.conservative_latency_seconds >= r.latency_seconds


def _timed_outcomes(delays, scores, *, sleep=None):
    if sleep is None:
        from time import sleep

    def make(model):
        def run(question):
            sleep(delays[model])
            return scores[model]
        return run
    return {m: make(m) for m in scores}


def test_latency_adds_a_third_search_direction_that_completes():
    delays = {"cheap": 0.003, "middle": 0.0, "expensive": 0.001, "dominated": 0.004}
    scores = {"cheap": 0.6, "middle": 0.8, "expensive": 0.9, "dominated": 0.5}
    selector, _ = make_selector(count=6, outcomes=_timed_outcomes(delays, scores), report_latency=True)
    result = selector.select_best()
    assert len(result.direction_eta) == 3
    assert result.stop_reason in {"all_arms_completed", "direction_eta_numerical_floor"}
    assert result.recommendations
    assert all(r.latency_seconds is not None for r in result.recommendations)
    two, _ = make_selector(count=6, outcomes=_timed_outcomes(delays, scores))
    assert len(two.select_best().direction_eta) == 2


@pytest.mark.parametrize(("report_latency", "cycle"), [
    (True, (1, 2, 0)),  # G4: quality, latency, cost
    (False, (0, 1)),    # two objectives: cost, quality
])
def test_multi_direction_visit_order(monkeypatch, report_latency, cycle):
    selector, _ = make_selector(count=8, report_latency=report_latency, max_total_question_evaluations=20)
    visits = []
    status = selector._direction_status

    def record_visit(indices, completed, direction):
        visits.append(direction)
        return status(indices, completed, direction)

    monkeypatch.setattr(selector, "_direction_status", record_visit)
    selector.select_best(parallel=False, show_ui=False)
    assert len(visits) >= 2 * len(cycle)
    assert visits == [cycle[i % len(cycle)] for i in range(len(visits))]


def test_latency_search_is_reproducible_for_the_same_seed(monkeypatch):
    # A process-wide fake clock adds concurrent cells' delays together.
    # Advance time in the same task as the two monotonic reads. A sync
    # worker would update a copy of its caller's context instead.
    from agentopt.model_selection import base

    clock = contextvars.ContextVar("cell_time", default=0.0)
    monkeypatch.setattr(base, "time", SimpleNamespace(monotonic=clock.get))

    def advance(seconds):
        clock.set(clock.get() + seconds)

    delays = {"cheap": 0.002, "middle": 0.0, "expensive": 0.001, "dominated": 0.003}
    scores = {"cheap": 0.6, "middle": 0.8, "expensive": 0.9, "dominated": 0.5}

    def run():
        selector, _ = make_selector(count=6, outcomes=_timed_outcomes(delays, scores, sleep=advance),
                                    async_agent=True, report_latency=True,
                                    max_total_question_evaluations=16, seed=7)
        result = selector.select_best(parallel=True, show_ui=False)
        for combo, values in zip(selector._run_combos, selector._latencies, strict=True):
            assert values and values == pytest.approx([delays[combo["solver"]]] * len(values))
        return result.total_evaluations, [r.combo["solver"] for r in result.recommendations]

    first, second = run(), run()
    assert first[0] == second[0] == 16
    assert first[1] == second[1]

