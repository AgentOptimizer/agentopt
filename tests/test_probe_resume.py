"""Synthetic connectivity checks should not be billed twice on a named resume."""
from contextlib import closing
import os
import sqlite3
import subprocess
import sys

import pytest

from agentopt import (Check, CheckState, ModelHarnessPair, ModelSelector, Preflight,
                      PreflightError, current_evaluation)
from agentopt.model_selection.checkpoint import CheckpointError, CheckpointInUseError
from agentopt.workflow_trace import existing_output_directory
from tests.test_gittins import RecordingTracker


@pytest.fixture(autouse=True)
def local_output(tmp_path):
    with existing_output_directory(tmp_path):
        yield


def selector(path, probe, *, name="v1", models=("m",), limit=3, local=None, policy="raise"):
    class Agent:
        def __init__(self, combo):
            self.model = combo["solver"].model

        def run(self, q):
            current_evaluation().report_usage("1", model=self.model, cost_usd=.05)
            return 1

    options = Preflight("live", on_failure=policy, live_probe=probe, validate_local=local,
                        max_requests=limit, max_cost_usd=.03, per_request_usd=.01)
    return ModelSelector(agent=Agent, models={"solver": [ModelHarnessPair(m, "runner") for m in models]},
                         dataset=[("private dataset row", None)], eval_fn=lambda _, a: a, method="gittins",
                         preflight=options, checkpoint_path=path, checkpoint_id=name,
                         tracker=RecordingTracker(), upload=False)


def test_named_resume_reuses_only_live_results_including_filtered_candidates(tmp_path):
    path = tmp_path / "run.db"
    local, probes = [], []

    def offline(role, candidate):
        local.append(candidate.model)
        return Check(CheckState.PASS, "ok")

    def probe(role, candidate, request):
        probes.append(candidate.model)
        state = CheckState.FAILED if candidate.model == "n" else CheckState.PASS
        return Check(state, "private provider response", .004)

    options = dict(models=("m", "n"), local=offline, policy="skip")
    first = selector(path, probe, **options)
    assert first.preflight_report.requests == 2
    assert first.select_best(show_ui=False).selection_cost == .05
    second = selector(path, probe, **options)
    assert probes == ["m", "n"] and local == probes * 2
    assert second.preflight_report.requests == second.preflight_report.cost_usd == 0
    assert second.preflight_report.restored_requests == 2
    assert second.preflight_report.restored_cost_usd == .008
    assert second.select_best(show_ui=False).selection_cost == .05
    assert second.restored_cells == 1
    data = (tmp_path / "run.db.probes.json").read_text()
    assert "private" not in data and "runner" not in data


def test_probe_budget_survives_failed_initialization_and_reopen(tmp_path):
    path = tmp_path / "run.db"
    probes = []

    def probe(role, candidate, request):
        probes.append(candidate.model)
        return Check(CheckState.PASS, "ok", .01)

    for _ in range(2):
        with pytest.raises(PreflightError, match="budget"):
            selector(path, probe, models=("m", "n"), limit=1)
    assert probes == ["m"]
    resumed = selector(path, probe, models=("m", "n"), limit=2)
    assert probes == ["m", "n"]
    assert resumed.preflight_report.requests == resumed.preflight_report.restored_requests == 1


@pytest.mark.parametrize("change", ["version", "models", "lock", "damaged", "missing", "truncated"])
def test_inconsistent_or_busy_explicit_checkpoint_never_triggers_probe(tmp_path, change):
    path = tmp_path / "run.db"
    probes = []

    def probe(*_):
        probes.append(1)
        return Check(CheckState.PASS, "ok", .01)

    selector(path, probe).select_best(show_ui=False)
    history = tmp_path / "run.db.probes.json"
    kwargs = {}
    with closing(sqlite3.connect(str(path) + ".lock")) as lock:
        if change == "version":
            kwargs["name"] = "other"
        elif change == "models":
            kwargs["models"] = ("n",)
        elif change == "lock":
            lock.execute("BEGIN EXCLUSIVE")
        elif change == "damaged":
            history.write_text("{}")
        elif change == "missing":
            history.unlink()
        elif change == "truncated":
            path.write_bytes(b"bad database")
        with pytest.raises((CheckpointError, CheckpointInUseError)):
            selector(path, probe, **kwargs).select_best(show_ui=False)
    assert probes == [1]


def test_hard_exit_during_probe_requires_reconciliation_before_spending(tmp_path):
    path = tmp_path / "run.db"
    script = """
import os, sys
from tests.test_probe_resume import selector
def interrupted(*_):
    os._exit(81)
selector(sys.argv[1], interrupted)
"""
    worker = subprocess.run([sys.executable, "-c", script, os.fspath(path)], timeout=60)
    assert worker.returncode == 81
    with pytest.raises(PreflightError, match="Unknown") as exc:
        selector(path, lambda *_: pytest.fail("repeated an interrupted probe"))
    assert exc.value.report.requests == 0
    assert exc.value.report.restored_requests == 1 and exc.value.report.restored_cost_usd is None


def test_standalone_live_checks_remain_fresh(tmp_path):
    calls = []

    def probe(*_):
        calls.append(1)
        return Check(CheckState.PASS, "ok", .01)
    for _ in range(2):
        assert selector(None, probe).preflight_report.requests == 1
    assert calls == [1, 1]


@pytest.mark.parametrize("stage", ["reserve", "settle"])
def test_probe_history_write_failure_preserves_the_receipt_and_blocks_replay(tmp_path, monkeypatch, stage):
    from agentopt.model_selection import probe_journal

    path = tmp_path / "run.db"
    probes = []

    def probe(*_):
        probes.append(1)
        return Check(CheckState.PASS, "ok", .01)

    original = probe_journal.save_json

    def fail_write(filename, doc):
        if (doc["checks"][-1] is None) == (stage == "reserve"):
            raise OSError("simulated disk full")
        return original(filename, doc)

    with monkeypatch.context() as patch:
        patch.setattr(probe_journal, "save_json", fail_write)
        with pytest.raises(PreflightError) as exc:
            selector(path, probe)
    expected = int(stage == "settle")
    assert exc.value.report.requests == len(probes) == expected
    assert exc.value.report.cost_usd == .01 * expected
    if stage == "settle":
        with pytest.raises(PreflightError, match="Unknown"):
            selector(path, probe)
    else:
        selector(path, probe)
    assert probes == [1]


def test_probe_expense_limit_covers_the_prefix_from_the_previous_process(tmp_path):
    path = tmp_path / "run.db"
    probes = []

    def probe(*_):
        probes.append(1)
        return Check(CheckState.PASS, "ok", .01)

    for _ in range(2):
        with pytest.raises(PreflightError, match="budget") as exc:
            selector(path, probe, models=("m", "n", "o", "p"), limit=4)
        report = exc.value.report
        assert report.restored_cost_usd + report.cost_usd == .03
    assert probes == [1, 1, 1]


def test_named_probe_lock_excludes_concurrent_selector_before_dispatch(tmp_path):
    path = tmp_path / "run.db"

    def probe(*_):
        with pytest.raises(CheckpointInUseError):
            selector(path, lambda *_: pytest.fail("concurrent probe"))
        return Check(CheckState.PASS, "ok", .01)

    assert selector(path, probe).preflight_report.requests == 1


def test_reopening_unknown_or_excessive_probe_does_not_retry(tmp_path):
    for amount, reason in [(None, "Unknown"), (.02, "per-request")]:
        probes = []

        def probe(*_):
            probes.append(1)
            return Check(CheckState.PASS, "ok", amount)

        for _ in range(2):
            with pytest.raises(PreflightError, match=reason):
                selector(tmp_path / reason, probe)
        assert probes == [1]


def test_changed_adapter_cannot_shift_the_next_candidates_receipt(tmp_path):
    from agentopt import adapter_pair

    class Runner:
        harness = "runner"
        harness_version = "1"

        def run(self, model, question):
            return 1

    invocations = []
    for _ in range(2):
        runner = Runner()

        def probe(role, candidate, request):
            invocations.append(candidate.model)
            if candidate.model == "a":
                runner.harness_version = "2"
            return Check(CheckState.PASS, "ok", .01)

        candidates = [adapter_pair("a", Runner()), adapter_pair("b", runner), adapter_pair("c", Runner())]
        options = Preflight("live", on_failure="skip", live_probe=probe, max_requests=2,
                            max_cost_usd=.02, per_request_usd=.01)
        result = ModelSelector(models={"solver": candidates}, dataset=[("q", None)], eval_fn=lambda _, a: a,
                               method="gittins", preflight=options, checkpoint_path=tmp_path / "cells",
                               checkpoint_id="v1", tracker=RecordingTracker(), upload=False)
        assert result._models["solver"] == [candidates[0], candidates[2]]
        report = result.preflight_report
        assert report.requests + report.restored_requests == 2
    assert invocations == ["a", "c"]


@pytest.mark.parametrize("changed_by, pause", [("a", False), ("b", False), ("a", True)])
def test_identity_failure_after_billed_probe_is_preserved_on_resume(tmp_path, changed_by, pause):
    from agentopt import adapter_pair

    class Runner:
        harness = "runner"
        harness_version = "1"

        def run(self, model, question, context):
            context.report_usage("r", model=model, cost_usd=.05)
            return 1

    calls = []
    for stage in (["pause"] if pause else []) + ["start", "resume"]:
        first = Runner()

        def probe(role, candidate, request):
            calls.append(candidate.model)
            if candidate.model == changed_by:
                first.harness_version = "2"
            return Check(CheckState.PASS, "ok", .01)

        options = Preflight("live", on_failure="skip", live_probe=probe, max_requests=1 if stage == "pause" else 2,
                            max_cost_usd=.02, per_request_usd=.01)
        pairs = [adapter_pair("a", first), adapter_pair("b", Runner())]
        kwargs = dict(models={"solver": pairs}, dataset=[("q", 1)], eval_fn=lambda a, b: a == b,
                      checkpoint_path=tmp_path / "run.db", checkpoint_id="v1",
                      preflight=options, tracker=RecordingTracker(), upload=False)
        if stage == "pause":
            with pytest.raises(PreflightError, match="budget"):
                ModelSelector(**kwargs)
            continue
        obj = ModelSelector(**kwargs)
        assert obj._models["solver"] == [pairs[1]]
        assert obj.select_best(show_ui=False).selection_cost == .05
        assert obj.restored_cells == int(stage == "resume")
        report = obj.preflight_report
        assert report.requests + report.restored_requests == 2
        assert report.cost_usd + report.restored_cost_usd == .02
        assert report.restored_requests == (2 if stage == "resume" else int(pause))
    assert calls == ["a", "b"]


@pytest.mark.parametrize("changed_by, count", [("a", 1), ("b", 2)])
def test_live_identity_change_stops_before_another_probe_and_retains_charge(tmp_path, changed_by, count):
    from agentopt import adapter_pair

    class Runner:
        harness = "runner"
        harness_version = "1"

        def run(self, model, question):
            return 1

    calls = []
    for attempt in range(2):
        runner = Runner()

        def probe(role, candidate, request):
            calls.append(candidate.model)
            if candidate.model == changed_by:
                runner.harness_version = "2"
            return Check(CheckState.PASS, "ok", .01)

        options = Preflight("live", live_probe=probe, max_requests=3, max_cost_usd=.03, per_request_usd=.01)
        pairs = [adapter_pair("a", runner), adapter_pair("b", Runner()), adapter_pair("c", Runner())]
        with pytest.raises(PreflightError) as exc:
            ModelSelector(models={"solver": pairs}, dataset=[("q", 1)], eval_fn=lambda a, b: a == b,
                          checkpoint_path=tmp_path / "run.db", checkpoint_id="v1",
                          preflight=options, tracker=RecordingTracker(), upload=False)
        report = exc.value.report
        assert report.results[-1].check.state == CheckState.FAILED
        assert report.results[-1].candidate == pairs[0]
        assert report.requests == count * (1 - attempt) and report.restored_requests == count * attempt
        assert report.cost_usd + report.restored_cost_usd == .01 * count
    assert calls == ["a", "b"][:count]


def test_nonserializable_dataset_does_not_trigger_named_probe(tmp_path):
    calls = []
    options = Preflight("live", live_probe=lambda *_: calls.append(1), max_requests=1,
                        max_cost_usd=.01, per_request_usd=.01)
    with pytest.raises(ValueError, match="JSON-serializable"):
        ModelSelector(agent=object, models={"solver": ["m"]}, dataset=[(object(), None)], eval_fn=lambda *_: 1,
                      method="gittins", preflight=options, checkpoint_path=tmp_path / "cells",
                      checkpoint_id="v1", tracker=RecordingTracker(), upload=False)
    assert not calls
