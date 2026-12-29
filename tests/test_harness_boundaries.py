"""Boundary regressions across candidate selection, metering and persistence."""
import json
import sqlite3
from types import SimpleNamespace

import pytest

from agentopt import (Check, CheckState, ModelHarnessPair as Pair, ModelSelector, Preflight,
                      PreflightError, SharingOptions, check_candidates, current_evaluation)
from agentopt.model_selection.base import SelectionResults
from agentopt.model_selection.checkpoint import CheckpointError
from agentopt.workflow_trace import existing_output_directory
from tests.test_gittins import RecordingTracker


@pytest.fixture(autouse=True)
def local_output(tmp_path):
    with existing_output_directory(tmp_path):
        yield


def search(agent, models, *, method="random", dataset=None, tracker=None, **opts):
    return ModelSelector(agent=agent, models=models, eval_fn=lambda _, answer: answer,
                         method=method, dataset=dataset or [("q", None)], upload=False,
                         tracker=tracker or RecordingTracker(),
                         model_prices={"m": {"input_price": 1, "output_price": 0}}, **opts)


def probe_options(calls, **opts):
    def probe(role, candidate, request):
        calls.append((role, candidate))
        return Check(CheckState.PASS, "OK", .01)
    return Preflight("live", live_probe=probe, max_requests=2, max_cost_usd=.02,
                     per_request_usd=.01, **opts)


@pytest.mark.parametrize("policy", ["skip", "raise"])
def test_all_local_checks_precede_any_expense(policy):
    calls = []
    options = probe_options(calls, on_failure=policy, validate_local=lambda role, candidate:
                            Check(CheckState.FAILED if role == "b" else CheckState.PASS, "dependency"))
    with pytest.raises(PreflightError):
        check_candidates({"a": ["m"], "b": ["n"]}, options)
    assert calls == []


def test_missing_agent_cannot_trigger_paid_probe():
    calls = []
    with pytest.raises(TypeError):
        search(None, {"a": ["m"]}, preflight=probe_options(calls))
    assert not calls


def test_invalid_evaluation_limit_cannot_trigger_paid_probe():
    calls = []
    with pytest.raises(ValueError, match="max_total_question_evaluations"):
        search(object, {"solver": ["m"]}, preflight=probe_options(calls), max_total_question_evaluations=0)
    assert not calls


def test_constructor_failure_does_not_lose_probe_ledger():
    with pytest.raises(PreflightError) as error:
        # Whether the warm start fits depends on which candidates pass.
        search(object, {"solver": ["m", "n"]}, preflight=probe_options([]), method="gittins",
               max_total_question_evaluations=1, checkpoint_path=None)
    assert error.value.report.cost_usd == .02
    assert error.value.__cause__ is not None


@pytest.mark.parametrize("method", ["gittins", "random", "ucb"])
def test_agent_can_unpack_destructively_without_changing_candidate_identity(method):
    pair = Pair("m", "runner", "2", "fast")
    class Agent:
        def __init__(self, combo):
            assert combo.pop("a") is pair

        def run(self, q):
            current_evaluation().report_usage("1", model="m", cost_usd=.01)
            return 1

    opts = {"checkpoint_path": None} if method == "gittins" else {}
    result = search(Agent, {"a": [pair]}, method=method, **opts).select_best(show_ui=False)
    best = result.get_best()
    assert best.combo == {"a": "m"} and best.harness_versions == {"a": "2"}
    assert best.datapoint_results[0].calls[0].role == "a"
    assert result.matrix.configurations[0].roles == best.combo


def test_budget_and_axes_survive_input_list_mutation():
    models = {"a": [Pair("m", "h")]}
    selector = search(object, models)
    models["a"].append("other")
    assert len(selector._all_combos()) == selector.cell_cap == 1


def test_legacy_pair_export(tmp_path):
    saved = SelectionResults.model_validate({"results": [{
        "model_name": "solver=openai/gpt-4o @ runner", "combo": {"solver": "openai/gpt-4o @ runner"},
        "accuracy": 1, "latency_seconds": .01, "is_best": True, "attribute": "combination"}]})
    saved.export_config(tmp_path / "config.yaml")
    yaml = (tmp_path / "config.yaml").read_text()
    assert "#   solver: openai/gpt-4o @ runner" in yaml
    assert all(" @ " not in line for line in yaml.splitlines() if not line.startswith("#"))


def test_unmeasured_success_is_not_zero_or_averaged_into_other_cells():
    class Agent:
        def __init__(self, combo):
            pass

        def run(self, question):
            if question == 0:
                current_evaluation().report_usage("1", model="m", prompt_tokens=8, completion_tokens=0)
            return 1

    result = search(Agent, {"a": [Pair("m", "runner")]}, method="ucb", dataset=[(0, 1), (1, 1)],
                    sharing=SharingOptions(True, False)).select_best(show_ui=False)
    assert result.get_best().price is None
    assert result.get_best().total_input_tokens is None
    assert result.unmeasured_failed_attempts == 1
    doc = result.build_submission(name="metering")
    assert doc["run"]["selection_cost_usd"] is None
    assert "input_tokens" not in doc["numerical_results"][0]


def test_unmetered_pair_stops_capped_search():
    class Agent:
        def __init__(self, combo):
            pass

        def run(self, question):
            return 1
    result = search(Agent, {"a": [Pair("m", "h")]}, method="ucb", dataset=[(0, 1), (1, 1)],
                    max_search_cost_usd=.1).select_best(show_ui=False, max_concurrent=1)
    assert result.stop_reason == "search_cost_unknown" and result.total_evaluations == 0


def test_caught_proxy_failure_is_not_a_free_success():
    tracker = RecordingTracker()

    class Agent:
        def __init__(self, combo):
            pass

        def run(self, question):
            tracker.record("m", 0)
            tracker.records[-1].status_code = 503
            return 0

    with pytest.raises(RuntimeError, match="failed"):
        search(Agent, {"a": [Pair("m", "h")]}, tracker=tracker).select_best(show_ui=False)


def test_proxy_transcript_keeps_call_order_across_role_sessions():
    from agentopt.evaluation import proxy_calls

    records = [SimpleNamespace(data_id="q", timestamp=f"2026-01-01T00:00:0{i}+00:00") for i in (2, 1, 3)]
    tracker = SimpleNamespace(get_records=lambda: records)
    assert [r.timestamp for r in proxy_calls(tracker, "q")] == sorted(r.timestamp for r in records)


def test_proxy_checkpoint_rejects_inconsistent_ledger(tmp_path):
    tracker = RecordingTracker()
    class Agent:
        def __init__(self, combo):
            pass
        def run(self, q):
            tracker.record("m", 50)
            return 1

    def run():
        return search(Agent, {"a": [Pair("m", "h")]}, method="gittins", checkpoint_path=tmp_path / "cells",
                      checkpoint_id="meter", tracker=tracker).select_best(show_ui=False)

    run()
    with sqlite3.connect(tmp_path / "cells") as db:
        cell = json.loads(db.execute("SELECT data FROM cells").fetchone()[0])
        cell["datapoint"]["calls"][0]["prompt_tokens"] = 0
        db.execute("UPDATE cells SET data=?", (json.dumps(cell),))
    with pytest.raises(CheckpointError):
        run()


def test_transcript_only_response_can_resume(tmp_path):
    class Agent:
        def __init__(self, combo):
            pass
        def run(self, q):
            current_evaluation().report_usage("1", model="m", cost_usd=.01)
            return 1

    for restored in (0, 1):
        selector = search(Agent, {"a": [Pair("m", "h")]}, method="gittins", checkpoint_path=tmp_path / "cells",
                          checkpoint_id="txt", sharing=SharingOptions(True, True))
        result = selector.select_best(show_ui=False)
        assert selector.restored_cells == restored
        answer = result.build_submission(name="test")["questions_and_responses"][0]["responses"][0]
        assert answer["response"] is None and answer["transcript"][0]["role"] == "a"


def test_opaque_candidates_keep_private_fields_out_of_results_and_require_stable_resume(tmp_path):
    payload = {"model": {"password": "private_value"}}
    class Agent:
        def __init__(self, combo):
            assert combo["a"] is payload

        def run(self, question):
            current_evaluation().report_usage("1", model="m", cost_usd=.01)
            return 1

    models = {"a": [payload], "b": [Pair("m", "h")]}
    with pytest.raises(ValueError, match="stable"):
        search(Agent, models, method="gittins", checkpoint_path=tmp_path / "cells", checkpoint_id="opaque")
    with pytest.warns(RuntimeWarning, match="stable"):
        selector = search(Agent, models, method="gittins", checkpoint_id="opaque")
    assert selector.checkpoint_path is None
    result = selector.select_best(show_ui=False)
    assert result.get_best().accuracy == 1
    assert "private_value" not in result.model_dump_json()


@pytest.mark.parametrize("value", [[], {}, (), b"", None])
def test_empty_inputs_rejected_in_mixed_space(value):
    with pytest.raises(ValueError):
        check_candidates({"a": [value, Pair("m", "h")]})


def test_gittins_unknown_spend_survives_restart(tmp_path):
    calls = []

    class Agent:
        def __init__(self, combo):
            pass

        def run(self, question):
            calls.append(question)
            return 1

    for _ in range(2):
        result = search(Agent, {"a": [Pair("m", "h")]}, method="gittins", max_search_cost_usd=.1,
                        checkpoint_path=tmp_path / "cost", checkpoint_id="cost").select_best(show_ui=False)
        assert result.stop_reason == "search_cost_unknown" and result.total_evaluations == 0
        assert result.unmeasured_failed_attempts == 1
    assert calls == ["q"]


def test_long_configuration_displays_versions_and_submits_without_label(capsys):
    from agentopt.benchmark_runner import show_progress
    from agentopt.submission_format import validate

    class Agent:
        def __init__(self, combo):
            pass

        def run(self, question):
            current_evaluation().report_usage("1", model="m", cost_usd=.01)
            return 1

    pair = Pair("m", "runner", "2.2.7", "x" * 180)
    result = search(Agent, {k: [pair] for k in "abc"},
                    sharing=SharingOptions(True, False)).select_best(show_ui=False)
    show_progress(result, total_questions=1)
    assert "m @ runner @ version=2.2.7" in capsys.readouterr().out
    doc = result.build_submission(name="long")
    row = doc["numerical_results"][0]
    assert "label" not in row and row["harness_versions"]["b"] == "2.2.7"
    assert validate(doc) == []
    for record in (row, doc["matrix"]["configurations"][0]):
        record["harness_config_ids"]["a"] = '{"password":"private"}'
    assert any("invalid harness_config_ids" in e for e in validate(doc))


@pytest.mark.parametrize("parallel", [False, True])
def test_bo_keeps_unscored_failure_out_of_numerical_results(monkeypatch, parallel):
    from tests.test_anytime import make_bo

    selector, _, _ = make_bo(monkeypatch, outcomes={"good": -2.0, "bad": OSError("unavailable")})
    selector._configured_sharing = SharingOptions(True, False)
    selector._submission_url = None
    result = selector.select_best(parallel=parallel, show_ui=False)
    restored = type(result).model_validate_json(result.model_dump_json())
    bad = next(r for r in restored.results if r.combo["solver"] == "bad")
    assert bad.accuracy is bad.price is bad.latency_seconds is None
    assert bad.num_samples == 0 and not bad.is_best
    assert "no successful evaluations" in str(bad)
    assert "good" in str(restored)
    row, = result.build_submission(name="offline")["numerical_results"]
    assert row["accuracy"] == -2


@pytest.mark.parametrize("parallel", [False, True])
def test_bo_fits_on_distinct_versions_of_one_model(monkeypatch, parallel):
    pytest.importorskip("botorch")
    from agentopt.model_selection import bayesian_optimization as bo

    candidates = ["m", Pair("m", "runner"), Pair("m", "runner", "1"), Pair("m", "runner", "2"),
                  Pair("m", "runner", "2", "slow"), Pair("m", "runner", "2", "fast")]
    # Put both configuration variants beyond the four initial observations.
    monkeypatch.setattr(bo.random, "shuffle", lambda pool: None)

    class Agent:
        def __init__(self, combo):
            self.candidate = combo["a"]

        def run(self, question):
            current_evaluation().report_usage("answer", model="m", cost_usd=.01)
            return candidates.index(self.candidate) / 5

    selector = search(Agent, {"a": candidates}, method="bayesian", sample_fraction=1,
                      sharing=SharingOptions(True, False))
    result = selector.select_best(parallel=parallel, show_ui=False)
    assert result.total_evaluations == len(candidates)
    assert result.selection_cost == pytest.approx(.06)
    assert result.get_best_combo() == {"a": "m"}
    assert result.get_best().harness_config_ids == {"a": "fast"}
    doc = result.build_submission(name="versioned")
    assert doc["schema_version"] == "1.2"
    assert len(doc["numerical_results"]) == len(candidates)


@pytest.mark.parametrize("keyword_only", [True, False])
def test_bound_context_dispatched_once(keyword_only):
    from agentopt import adapter_pair
    calls = []

    class Runner:
        harness = "runner"

        def reply(self, model, question, context):
            calls.append(question)
            assert context is current_evaluation()
            context.report_usage("call", model=model, prompt_tokens=1, completion_tokens=2)
            return 1

        if keyword_only:
            def run(self, model, question, *, context):
                return self.reply(model, question, context)
        else:
            def run(self, model, question, context=None):
                return self.reply(model, question, context)

    result = search(None, {"a": [adapter_pair("m", Runner())]}).select_best(show_ui=False)
    assert calls == ["q"] and result.selection_cost == pytest.approx(1e-6)


@pytest.mark.parametrize("bad", [{"cache_read_price": -1}, {"input_price": True},
                                 {"reasoning_price": float("inf")}, {"output_price": None}])
def test_bad_rates_fail_before_preflight(bad):
    probes = []
    with pytest.raises(ValueError, match="price"):
        ModelSelector(method="random", agent=object, models={"a": ["m"]}, dataset=[("q", 1)],
                      eval_fn=lambda *_: 1, preflight=probe_options(probes), upload=False,
                      model_prices={"m": {"input_price": 1, "output_price": 1, **bad}})
    assert not probes


@pytest.mark.parametrize("field", ["model", "harness", "harness_version", "harness_config_id"])
def test_public_pair_fields_match_receiver_limits(field):
    fields = {"model": "m", "harness": "runner", field: "测" * 200}
    assert Pair.from_label(str(Pair(**fields))) == Pair(**fields)
    fields[field] += "x"
    with pytest.raises(ValueError, match=field):
        Pair(**fields)


@pytest.mark.parametrize("method", ["gittins", "ucb"])
@pytest.mark.parametrize("invalid", [
    {"max_search_cost_usd": float("inf")}, {"max_search_cost_usd": 0},
    {"lambda_cost": float("nan")}, {"lambda_latency": float("inf")},
])
def test_invalid_search_settings_cannot_trigger_live_probe(method, invalid):
    calls = []
    with pytest.raises(ValueError, match=next(iter(invalid))):
        search(object, {"solver": [Pair("m", "runner")]}, method=method,
               preflight=probe_options(calls), **invalid)
    assert calls == []


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_ucb_nonfinite_scores_do_not_reenter_search_or_lose_spend(value):
    calls = []

    class Agent:
        def __init__(self, models):
            pass

        def run(self, q):
            calls.append(q)
            current_evaluation().report_usage("call", model="m", cost_usd=.01)
            # Even a broken implementation must terminate during the test.
            return value if len(calls) == 1 else 1

    result = search(Agent, {"solver": [Pair("m", "runner")]}, method="ucb").select_best(show_ui=False)
    assert calls == ["q"]
    assert result.stop_reason == "evaluation_failed"
    assert result.total_evaluations == 0 and not result.results
    assert result.selection_cost == pytest.approx(.01)



@pytest.mark.parametrize("method,parallel", [("ucb", True), ("bayesian", False), ("bayesian", True)])
def test_harness_constructor_failure_is_redacted(method, parallel, caplog, capsys):
    if method == "bayesian":
        pytest.importorskip("botorch")

    class Agent:
        def __init__(self, models):
            raise RuntimeError("sensitive-cli-argument")

    result = search(Agent, {"solver": [Pair("m", "runner")]}, method=method).select_best(
        parallel=parallel, show_ui=False)
    assert not result.get_best() and result.total_evaluations == 0
    output = capsys.readouterr()
    messages = caplog.text + output.err + output.out
    assert "sensitive-cli-argument" not in messages
    assert "RuntimeError" in messages


@pytest.mark.parametrize("model", ["null", "on", "0123", "2026-12-28", "local #2", "name: small"])
def test_yaml_export_preserves_ambiguous_model_alias(tmp_path, model):
    from agentopt.model_selection.base import ModelResult

    best = ModelResult(model_name="solver=" + str(Pair(model, "cli")),
                       combo={"solver": model}, harnesses={"solver": "cli"},
                       is_best=True, accuracy=1, latency_seconds=1, attribute="accuracy")
    target = tmp_path / "best.yaml"
    SelectionResults(results=[best]).export_config(target)
    yaml = target.read_text(encoding="utf8")
    assert f"- model_name: {json.dumps(model)}\n" in yaml
    assert f"#   solver: {model} @ cli" in yaml
    if " " in model:
        assert f"model: {json.dumps('openai/' + model)}\n" in yaml


@pytest.mark.parametrize("method,opts", [
    ("gittins", {"batch_size": 0}),
    ("gittins", {"batch_size": 1, "warm_start_batch_size": 2}),
    ("gittins", {"grid_size": 5}),
    ("gittins", {"prior_variance": 0}),
    ("gittins", {"prior_mean": float("nan")}),
    ("gittins", {"eta_decay": 1}),
    ("gittins", {"stop_tolerance": -1}),
    ("gittins", {"effective_cost_bin_ratio": .8}),
    ("gittins", {"observation_budget_fraction": 0}),
    ("gittins", {"checkpoint_path": "no-id.db"}),
    ("gittins", {"report_latency": True}),
    ("gittins", {"objective_mode": "multi", "lambda_cost": .1}),
    ("random", {"seed": -1}),
    ("random", {"score_bounds": (1, 0)}),
    ("random", {"observation_budget_fraction": 1.1}),
    ("ucb", {"sample_fraction": 0}),
    ("ucb", {"observation_budget_fraction": float("nan")}),
    ("ucb", {"sharing": "yes"}),
    ("ucb", {"seed": -1}),
    ("ucb", {"a": float("inf")}),
    ("bayesian", {"sample_fraction": -1}),
])
def test_invalid_policy_options_rejected_before_connectivity_probe(method, opts):
    calls = []
    with pytest.raises((ValueError, TypeError, ImportError)) as error:
        search(object, {"solver": [Pair("m", "runner")]}, method=method,
               preflight=probe_options(calls), **opts)
    assert not calls
    assert not isinstance(error.value, PreflightError)


@pytest.mark.parametrize("method", ["gittins", "random", "ucb", "bayesian"])
def test_agent_can_consume_model_options_without_renaming_mixed_candidates(method):
    if method == "bayesian":
        pytest.importorskip("botorch")
    client = object()
    spec = {"model": "m", "client": client}
    runner = Pair("b", "runner")

    class Agent:
        def __init__(self, combo):
            assert combo["side"] is runner
            assert combo["primary"].pop("client") is client
            self.model = combo["primary"].pop("model")

        def run(self, q):
            current_evaluation().report_usage("x", model=self.model, cost_usd=.01)
            return 1

    opts = {"checkpoint_path": None} if method == "gittins" else {}
    if method == "bayesian":
        opts["sample_fraction"] = 1
    result = search(Agent, {"primary": [spec], "side": [runner]}, method=method,
                    sharing=SharingOptions(True, False), **opts).select_best(show_ui=False)
    assert spec == {"model": "m", "client": client}
    assert result.get_best().combo == {"primary": "m", "side": "b"}
    assert result.matrix.configurations[0].roles == result.get_best().combo
    assert "dict@" not in json.dumps(result.build_submission(name="mixed"))


def test_random_accepts_numeric_weights_after_successful_probe():
    calls = []
    selector = search(object, {"solver": ["m"]}, preflight=probe_options(calls), lambda_cost="0.25")
    assert len(calls) == 1
    assert selector.lambda_cost == .25


def test_read_only_prices_survive_checkpoint_and_probe(tmp_path):
    from types import MappingProxyType

    rates = {"input_price": 1, "output_price": 0}
    prices = MappingProxyType({"m": MappingProxyType(rates)})
    calls = []
    selector = ModelSelector(agent=object, models={"solver": ["m"]}, eval_fn=lambda *_: 1,
                             method="gittins", dataset=[("q", None)], upload=False,
                             tracker=RecordingTracker(), model_prices=prices,
                             checkpoint_path=tmp_path / "cells", checkpoint_id="readonly-v1",
                             preflight=probe_options(calls))
    rates["input_price"] = 3
    assert len(calls) == 1
    assert selector.model_prices["m"]["input_price"] == 1


@pytest.mark.parametrize("case", ["type", "directory", "parent", "lock"])
def test_impossible_checkpoint_path_cannot_trigger_live_probe(case, tmp_path):
    calls = []
    file = tmp_path / "file"
    file.write_text("existing")
    (tmp_path / "cells.lock").mkdir()
    path = {"type": 123, "directory": tmp_path, "parent": file / "cells", "lock": tmp_path / "cells"}[case]
    with pytest.raises((TypeError, ValueError), match="path|checkpoint"):
        search(object, {"solver": ["m"]}, method="gittins", preflight=probe_options(calls),
               checkpoint_path=path, checkpoint_id="v1")
    assert not calls
