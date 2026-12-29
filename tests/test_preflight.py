import pytest

from agentopt import (Check, CheckState, ModelSelector, Preflight, PreflightError, adapter_pair,
                      check_candidates)


class Local:
    harness = "python"
    harness_version = "1"
    harness_config_id = "default"

    def validate_local(self, model):
        if model == "offline":
            return Check(CheckState.FAILED, "Install the optional package")
        return Check(CheckState.PASS, "Available")

    def run(self, model, question, context):
        return model


@pytest.mark.parametrize("row", [
    "ok", b"ok", {"input": "sensitive", "expected": "secret"}, {"x", "y"},
    ("sensitive",), ["sensitive", "answer", "extra"], None,
])
@pytest.mark.parametrize("outer", [tuple, list])
def test_invalid_materialized_row_rejected_before_probe_without_echoing_data(row, outer):
    calls = []
    policy = Preflight("live", live_probe=lambda *args: calls.append(args), max_requests=1,
                       max_cost_usd=.01, per_request_usd=.01)
    with pytest.raises(TypeError, match=r"dataset\[1\].*input_data, expected_answer") as exc:
        ModelSelector(models={"solver": [adapter_pair("m", Local())]}, preflight=policy, upload=False,
                      dataset=outer([("first", 1), row]), eval_fn=lambda *_: 1)
    assert not calls and "sensitive" not in str(exc.value) and "secret" not in str(exc.value)


def test_dataset_validation_leaves_iterators_and_lazy_rows_untouched():
    import numpy as np
    from agentopt.base_models import validate_dataset

    once = iter(("question", 2))
    with pytest.raises(TypeError, match="reusable"):
        validate_dataset([once])
    assert tuple(once) == ("question", 2)
    validate_dataset(np.array([[0, 1], [2, 3]]))
    validate_dataset((["question", 1], ({"id": 2}, None), np.array([0, 1]), range(2)))

    class Lazy:
        def __len__(self):
            return 10_000

        def __getitem__(self, index):
            if index:
                pytest.fail("An offline structural check eagerly loaded the lazy dataset")
            return ["question", 1]

    validate_dataset(Lazy())

    class Broken(Lazy):
        def __getitem__(self, index):
            raise ValueError("sensitive credential in error")

    with pytest.raises(TypeError, match="integer indexing") as exc:
        validate_dataset(Broken())
    assert "sensitive" not in str(exc.value)


def test_local_precedes_warmup_and_checkpoint(tmp_path):
    adapter = Local()
    models = {"x": [adapter_pair(m, adapter) for m in ("ok", "offline")]}
    with pytest.raises(PreflightError, match="Install"):
        check_candidates(models, Preflight("local", adapters=(adapter,)))
    selector = ModelSelector(agent=Local, models=models, dataset=[(0, 1)], eval_fn=lambda *_: 1,
                             checkpoint_path=tmp_path / "run.db", checkpoint_id="local",
                             max_total_question_evaluations=1,
                             preflight=Preflight("local", "skip", adapters=(adapter,),
                                                 live_probe=lambda *args: pytest.fail("live request")))
    assert selector.cell_cap == len(selector._all_combos()) == 1
    assert selector.preflight_report.requests == 0
    assert models["x"][0].harness_config_id == "default"


def test_policy_and_expense():
    models = {"x": ["a", "b"]}
    assert check_candidates(models)[1].results[0].check.state == "UNCHECKED"
    with pytest.raises(ValueError, match="Live checks"):
        check_candidates(models, Preflight("live"))
    with pytest.raises(PreflightError, match="No candidates"):
        check_candidates(models, Preflight("local", "skip", lambda *_: Check(CheckState.FAILED, "missing")))
    calls = []

    def probe(role, model, request):
        calls.append((model, request.prompt))
        return Check(CheckState.PASS, "OK", .01)

    with pytest.raises(PreflightError, match="budget") as exc:
        check_candidates(models, Preflight("live", live_probe=probe, max_requests=2,
                                          max_cost_usd=.02, per_request_usd=.02))
    assert calls == [("a", "Reply OK.")]
    assert exc.value.report.cost_usd == .01
    assert exc.value.report.requests == 1
    with pytest.raises(PreflightError, match="Unknown") as exc:
        check_candidates(models, Preflight("live", live_probe=lambda *_: Check(CheckState.PASS, "ok"),
                                          max_requests=2, max_cost_usd=.02, per_request_usd=.01))
    assert exc.value.report.cost_usd is None


def test_probe_is_synthetic_and_separate_from_search():
    from agentopt import current_evaluation
    from tests.test_gittins import RecordingTracker

    requests = []

    class Agent:
        def __init__(self, models):
            self.model = models["solver"]

        def run(self, question):
            current_evaluation().report_usage("run", model=self.model, cost_usd=.02)
            return 1

    def probe(role, candidate, request):
        assert request.prompt == "Reply OK." and request.max_output_tokens == 4
        assert request.max_cost_usd == .01 and request.timeout_seconds == 10
        requests.append(candidate)
        if candidate == "unavailable":
            return Check(CheckState.FAILED, "No access", 0)
        return Check(CheckState.WARNING, "Near rate limit", .005)

    options = Preflight("live", "skip", live_probe=probe, max_requests=2, max_cost_usd=.02, per_request_usd=.01)
    selector = ModelSelector(agent=Agent, dataset=[("private question", None)], eval_fn=lambda _, x: x,
                             models={"solver": ["unavailable", "ok"]}, upload=False, method="random",
                             tracker=RecordingTracker(), preflight=options)
    assert requests == ["unavailable", "ok"]
    assert selector.preflight_report.cost_usd == .005
    assert selector.cell_cap == 1
    assert selector.select_best(show_ui=False).selection_cost == .02


@pytest.mark.parametrize("run", [
    lambda model, question, timeout, *, context=None: None,
    lambda model, context, question=None: None,
])
def test_explicit_context_must_bind_before_probe(run):
    harness = Local()
    harness.run = run
    probes = []
    options = Preflight("live", live_probe=lambda *args: probes.append(args), max_requests=1,
                        max_cost_usd=.01, per_request_usd=.01)
    with pytest.raises(TypeError, match=r"run\(model, question, context\)"):
        ModelSelector(models={"solver": [adapter_pair("m", harness)]}, preflight=options, upload=False,
                      dataset=[("q", 1)], eval_fn=lambda *_: 1)
    assert not probes


@pytest.mark.parametrize("run, with_context", [
    (lambda model, question: (model, question, None, 5), False),
    (lambda model, question, ctx: (model, question, ctx, 5), True),
    (lambda model, question, timeout=5, **kwargs: (model, question, kwargs or None, timeout), False),
    (lambda model, question, timeout=5, *, context=None: (model, question, context, timeout), True),
])
def test_bound_dispatch_respects_optional_arguments(run, with_context):
    from functools import wraps

    from agentopt import current_evaluation
    from tests.test_gittins import RecordingTracker

    calls = []

    @wraps(run)
    def measured(*args, **kwargs):
        model, question, context, timeout = run(*args, **kwargs)
        assert context is (current_evaluation() if with_context else None)
        calls.append((model, question, timeout))
        current_evaluation().report_usage("call", model=model, cost_usd=.01)
        return 1

    harness = Local()
    harness.run = measured
    selector = ModelSelector(models={"solver": [adapter_pair("m", harness)]}, upload=False,
                             dataset=[("q", 1)], eval_fn=lambda *_: 1, method="random",
                             tracker=RecordingTracker())
    assert selector.select_best(show_ui=False).selection_cost == .01
    assert calls == [("m", "q", 5)]


@pytest.mark.parametrize("field", ["harness", "harness_version", "harness_config_id"])
@pytest.mark.parametrize("registration", ["bound", "registry", "callback"])
def test_identity_rechecked_after_all_local_checks(field, registration):
    from agentopt import ModelHarnessPair

    untouched, first, second = Local(), Local(), Local()
    untouched.harness = "untouched"
    second.harness = "second"
    probes = []

    def validate(model):
        setattr(first, field, "changed")
        return Check(CheckState.PASS, "Available")

    second.validate_local = validate
    pairs = [adapter_pair("safe", untouched), adapter_pair("a", first), adapter_pair("b", second)]
    adapters = ()
    callback = None
    if registration == "registry":
        pairs = [ModelHarnessPair.from_label(pair) for pair in pairs]
        adapters = (untouched, first, second)
    if registration == "callback":
        def callback(role, pair):
            return validate(pair.model) if pair.model == "b" else Check(CheckState.PASS, "Available")
    options = Preflight("live", validate_local=callback, adapters=adapters,
                        live_probe=lambda *args: probes.append(args), max_requests=2,
                        max_cost_usd=.02, per_request_usd=.01)
    with pytest.raises(PreflightError, match="identity changed") as exc:
        check_candidates({"solver": pairs}, options)
    assert not probes and exc.value.report.requests == 0
    assert exc.value.report.cost_usd == 0


def test_identity_changed_during_probe_preserves_actual_charge():
    first, second = Local(), Local()
    probes = []

    def probe(role, candidate, request):
        probes.append(candidate.model)
        second.harness_version = "2"
        return Check(CheckState.PASS, "Available", .005)

    options = Preflight("live", live_probe=probe, max_requests=2, max_cost_usd=.02, per_request_usd=.01)
    with pytest.raises(PreflightError, match="identity changed") as exc:
        check_candidates({"solver": [adapter_pair("a", first), adapter_pair("b", second)]}, options)
    assert probes == ["a"] and exc.value.report.requests == 1
    assert exc.value.report.cost_usd == .005


@pytest.mark.parametrize("change_during", ["local", "probe"])
def test_identity_check_honors_skip_and_retains_charges(change_during):
    class Dynamic(Local):
        ready = True

        @property
        def harness_version(self):
            if not self.ready:
                raise RuntimeError("private configuration")
            return "1"

        def validate_local(self, model):
            if change_during == "local":
                self.ready = False
            return super().validate_local(model)

    dynamic = Dynamic()
    keep, drop = adapter_pair("a", Local()), adapter_pair("b", dynamic)
    probes = []

    def probe(role, candidate, request):
        probes.append(candidate.model)
        if candidate == drop:
            dynamic.ready = False
        return Check(CheckState.PASS, "Available", .005)

    options = Preflight("live", "skip", live_probe=probe, max_requests=2,
                        max_cost_usd=.02, per_request_usd=.01)
    filtered, report = check_candidates({"solver": (keep, drop)}, options)
    assert filtered == {"solver": (keep,)}
    assert probes == (["a"] if change_during == "local" else ["a", "b"])
    assert report.requests == len(probes) and report.cost_usd == len(probes) * .005
    assert [r.candidate for r in report.results if r.check.state == CheckState.FAILED] == [drop]
    assert "private configuration" not in repr(report)
