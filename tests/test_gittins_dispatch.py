"""Recovery of a dispatched, but not yet committed, Gittins cell."""

import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from agentopt import ModelSelector, adapter_pair
from agentopt.model_selection.checkpoint import CheckpointError, EvaluationCheckpoint
from agentopt.workflow_trace import existing_output_directory
from tests.test_gittins import RecordingTracker, make_selector


def _manual(path, calls, *, crash=False, limit=.025):
    class Local:
        harness = "local"

        def run(self, model, question, context):
            calls.append(question)

            def report():
                context.report_usage("private-id", model=model, cost_usd=.02)

            # The same context can be passed to workers without contextvars.
            with ThreadPoolExecutor(max_workers=2) as workers:
                reports = [workers.submit(report) for _ in range(2)]
                for future in reports:
                    future.result()
            context.report_usage("cached", model=model, cost_usd=.03, cached=True, latency_seconds=.1)
            context.report_usage("tokens", model=model, prompt_tokens=2, completion_tokens=1)
            if crash:
                os._exit(82)
            return question

    return ModelSelector(
        models={"solver": [adapter_pair("m", Local())]}, dataset=[("q", "q")],
        eval_fn=lambda expected, actual: float(expected == actual),
        model_prices={"m": {"input_price": 1000, "output_price": 3000}},
        checkpoint_path=path, checkpoint_id="manual", batch_size=1,
        max_search_cost_usd=limit, upload=False, tracker=RecordingTracker(),
    )


def test_process_death_retains_manual_receipts_without_rebilling(tmp_path):
    path = tmp_path / "crash.db"
    script = r"""
import sys
from pathlib import Path
from tests.test_gittins_dispatch import _manual, existing_output_directory
path = Path(sys.argv[1])
with existing_output_directory(path.parent):
    _manual(path, [], crash=True).select_best(show_ui=False)
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)], timeout=90)
    assert result.returncode == 82
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (5,)
        assert db.execute("SELECT charge, unmeasured FROM failed_attempts").fetchall() == [("1/40", 1)]
        assert "private-id" not in "".join(db.iterdump())
        assert db.execute("SELECT COUNT(*) FROM cells").fetchone() == (0,)
    calls = []
    with existing_output_directory(tmp_path):
        for limit in (.025, .25):
            resumed = _manual(path, calls, limit=limit).select_best(show_ui=False)
            assert not calls and resumed.total_evaluations == 0
            assert resumed.selection_cost == pytest.approx(.025)
            assert resumed.unmeasured_failed_attempts == 1 and resumed.stop_reason == "search_cost_unknown"
        # An uncapped run may retry the missing cell, but never forgets the
        # earlier attempt or charges again for a cell that already committed.
        for _ in range(2):
            resumed = _manual(path, calls, limit=None).select_best(show_ui=False)
            assert calls == ["q"] and resumed.total_evaluations == 1
            assert resumed.selection_cost == pytest.approx(.05)
            assert resumed.unmeasured_failed_attempts == 1


def test_undispatched_batch_and_legacy_checkpoint_are_resumable(tmp_path, monkeypatch):
    path = tmp_path / "reservation.db"
    calls = []
    original = EvaluationCheckpoint.begin_batch

    def reserve(journal, arm, questions):
        original(journal, arm, questions)
        raise InterruptedError("not yet dispatched")

    with existing_output_directory(tmp_path):
        with monkeypatch.context() as patch:
            patch.setattr(EvaluationCheckpoint, "begin_batch", reserve)
            with pytest.raises(InterruptedError):
                _manual(path, calls).select_best(show_ui=False)
        assert not calls
        with closing(sqlite3.connect(path)) as db:
            assert db.execute("PRAGMA user_version").fetchone() == (4,)
            assert db.execute("SELECT COUNT(*) FROM batches").fetchone() == (1,)
        for _ in range(2):
            resumed = _manual(path, calls).select_best(show_ui=False)
            assert calls == ["q"] and resumed.selection_cost == pytest.approx(.025)
            assert resumed.total_evaluations == 1 and resumed.unmeasured_failed_attempts == 0
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (4,)


@pytest.mark.parametrize("stage", ["before", "during", "after"])
@pytest.mark.parametrize("batch", [1, 2])
def test_failed_cell_commit_only_charges_once(tmp_path, monkeypatch, stage, batch):
    path = tmp_path / "commit.db"
    tracker = RecordingTracker()

    def run():
        search, _ = make_selector(
            tracker=tracker, count=2, outcomes={"m": .5}, tokens={"m": 1000},
            checkpoint_id="commit", checkpoint_path=path, batch_size=1,
            max_search_cost_usd=.01, upload=False,
        )
        return search.select_best(parallel=False, show_ui=False)

    original = EvaluationCheckpoint.save_cell_at

    def fail(journal, number, question, data):
        if number == batch:
            if stage == "before":
                raise OSError("write failed")
            if stage == "during":
                # Fail after the INSERT but before its receipt can settle.
                journal.db.execute("CREATE TEMP TRIGGER fail BEFORE DELETE ON failed_attempts "
                                   "BEGIN SELECT RAISE(ABORT, 'write failed'); END")
        original(journal, number, question, data)
        if number == batch and stage == "after":
            raise InterruptedError("already committed")

    with existing_output_directory(tmp_path):
        with monkeypatch.context() as patch:
            patch.setattr(EvaluationCheckpoint, "save_cell_at", fail)
            with pytest.raises(CheckpointError if stage == "during" else OSError):
                run()
        assert len(tracker.records) == batch
        with closing(sqlite3.connect(path)) as db:
            assert db.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == batch - int(stage != "after")
        for _ in range(2):
            result = run()
            if stage == "after":
                assert len(tracker.records) == result.total_evaluations == 2
                assert result.selection_cost == pytest.approx(.002)
                assert result.unmeasured_failed_attempts == 0
            else:
                assert len(tracker.records) == batch
                assert result.selection_cost == pytest.approx(batch * .001)
                assert result.unmeasured_failed_attempts == 1 and result.stop_reason == "search_cost_unknown"
