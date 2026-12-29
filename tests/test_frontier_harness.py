"""Replay measured attempts without converting missing USD into free evaluations."""
import csv
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentopt import ModelHarnessPair, ModelSelector, SharingOptions, current_evaluation
from agentopt.model_selection import base
from agentopt.submission_format import validate
from tests.test_gittins import RecordingTracker


SAMPLE = Path(__file__).parent / "fixtures" / "frontier_opencode.json"
ATTEMPTS = Path(os.getenv("FRONTIER_HARNESS_ATTEMPTS", Path(__file__).resolve().parents[2] /
                           "agentopt-research/data/frontier_harness_eval_v1_1/attempts"))


def identity(config):
    harness = config["config"]["harness"]
    if harness == "opencode-2.2.7":
        harness = "opencode"
    return ModelHarnessPair(config["model_id"], harness, config["harness_version"])


def test_full_attempts():
    if not ATTEMPTS.exists():
        pytest.skip("Set FRONTIER_HARNESS_ATTEMPTS to the FrontierHarness v1.1 attempts directory")
    configs = json.loads((ATTEMPTS / "configs.json").read_text())
    assert len(set(map(identity, configs))) == len(configs) == 110
    tables = []
    for filename in ("accuracy_matrix.csv", "cost_matrix_usd.csv", "latency_matrix_seconds.csv"):
        with (ATTEMPTS / filename).open(encoding="utf-8") as f:
            reader = csv.reader(f)
            assert next(reader) == ["model_name", *(f"question_{i}" for i in range(248))]
            rows = list(reader)
            assert [r[0] for r in rows] == [c["model_name"] for c in configs]
            assert all(len(r) == 249 for r in rows)
            tables.append({identity(c): [float(x) if x else None for x in r[1:]]
                           for c, r in zip(configs, rows)})
    accuracy, costs, seconds = tables
    assert sum(row.count(None) for row in costs.values()) == 208
    assert all(x in (0, 1) for row in accuracy.values() for x in row)
    assert all(math.isfinite(x) and x >= 0 for row in seconds.values() for x in row)
    assert all(x is None or math.isfinite(x) and x >= 0 for row in costs.values() for x in row)
    assert len([p for p in costs if p.harness == "opencode"]) == 10
    for c in json.loads(SAMPLE.read_text()):
        for i, values in c["attempts"].items():
            assert [table[identity(c)][int(i)] for table in tables] == values


def test_three_objective_attempt_replay(monkeypatch, tmp_path):
    # Drive only AgentOpt's evaluation timer with archived end-to-end seconds.
    # The optimizer, scheduling, charging, checkpoint and matrix code run unchanged.
    clock = SimpleNamespace(seconds=0)
    monkeypatch.setattr(base, "time", SimpleNamespace(monotonic=lambda: clock.seconds))
    observations = {identity(c): c["attempts"] for c in json.loads(SAMPLE.read_text())}
    questions = list(next(iter(observations.values())))

    class Replay:
        def __init__(self, models):
            self.pair = models["solver"]

        def run(self, question):
            score, cost, latency = observations[self.pair][question]
            current_evaluation().report_usage("trial", model=self.pair.model, cost_usd=cost)
            clock.seconds += latency
            return score

    for restored in (0, 8):
        search = ModelSelector(agent=Replay, models={"solver": list(observations)},
                               eval_fn=lambda _, x: x, dataset=[(q, None) for q in questions],
                               tracker=RecordingTracker(), upload=False, sharing=SharingOptions(True, False),
                               checkpoint_path=tmp_path / "replay.db", checkpoint_id="frontier-v1.1",
                               objective_mode="multi", report_latency=True, batch_size=2, grid_size=33)
        result = search.select_best(parallel=False, show_ui=False)
        assert search.restored_cells == restored and result.total_evaluations == 8
        assert {row.harness_versions["solver"] for row in result} == {"1.19.4", "2.2.7"}
        assert result.recommendations and all(c.harness_versions for c in result.recommendations)
        doc = result.build_submission(name="FrontierHarness Eval v1.1")
        assert validate(doc) == [] and len(doc["numerical_results"]) == 2
        for row in doc["numerical_results"]:
            pair = ModelHarnessPair(row["config"]["solver"], row["harnesses"]["solver"],
                                    row["harness_versions"]["solver"])
            for dp in row["datapoints"]:
                assert [dp["score"], dp["deployment_cost_usd"], dp["latency_seconds"]] == (
                    observations[pair][questions[dp["index"]]])
