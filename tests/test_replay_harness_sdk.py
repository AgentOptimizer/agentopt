"""Offline replay uses only archived observations, including measured zeroes."""
from pathlib import Path

import numpy as np
import pytest

from examples.selection.local.replay_harness_sdk import load_panel, replay


FRONTIER = Path(__file__).parent / "fixtures" / "frontier_opencode.json"


def test_frontier_replay_preserves_versions_and_distinguishes_measured_quality():
    result = replay(FRONTIER)
    assert result["evaluations"] == result["evaluation_limit"] == 4
    assert result["exhaustive_evaluations"] == 8
    assert result["exhaustive_usd"] == pytest.approx(6.7059)
    assert result["historical_usd"] == pytest.approx(4.3676)
    assert result["exhaustive_labels"] == [("zai-org/GLM-5.3", "opencode", "1.19.4", "")]
    assert result["hv_ratio"] == pytest.approx(1.0)
    assert result["saved_evaluation_fraction"] == 0.5
    assert any(r["estimated_score"] != r["full_score"] for r in result["recommendations"])


def panel(tmp_path, *, cost=((0.0, 0.0), (0.0, 0.0)), questions=("a", "b")):
    path = tmp_path / "panel.npz"
    np.savez(path, score=[[0, 0], [0, 1]], cost=cost, questions=questions,
             labels=[["m", "my-harness", "", "a"], ["m", "my-harness", "", "b"]])
    return path


@pytest.mark.parametrize("method,mode", [("random_questions", "multi"), ("random_configurations", "single"),
                                         ("ucb", None)])
def test_complete_replay_matches_exhaustive_with_free_attempts(tmp_path, method, mode):
    result = replay(panel(tmp_path), method, mode, fraction=1)
    assert result["mode"] == (mode or "single")
    assert result["evaluations"] == 4
    assert result["historical_usd"] == result["exhaustive_usd"] == 0
    assert result["saved_usd_fraction"] is None
    assert result["score_regret"] == 0
    assert [r["label"] for r in result["recommendations"]] == [("m", "my-harness", "", "b")]
    assert result["hv_ratio"] == (1 if mode == "multi" else None)


@pytest.mark.parametrize("price", [float("nan"), float("inf"), -1.0])
def test_missing_or_invalid_cost_is_never_free(tmp_path, price):
    with pytest.raises(ValueError, match="nonnegative USD"):
        load_panel(panel(tmp_path, cost=[[0, price], [1, 2]]))


@pytest.mark.parametrize("timings,winner", [({}, "a"), ({"latency": [[3, 4], [1, 2]]}, "b")])
def test_ucb_ties_use_archive_time_then_cost(tmp_path, timings, winner):
    path = tmp_path / "ties.npz"
    np.savez(path, score=[[1, 1], [1, 1]], cost=[[1, 1], [2, 2]], questions=["a", "b"],
             labels=[["m", "h", "", "a"], ["m", "h", "", "b"]], **timings)
    result = replay(path, "ucb", fraction=1)
    assert result["recommendations"][0]["label"][-1] == winner
    assert result["latency_source"] == ("archive" if timings else "unavailable")


def test_rejects_repeated_attempt_ids_and_infeasible_budget(tmp_path):
    with pytest.raises(ValueError, match="unique"):
        load_panel(panel(tmp_path, questions=["a", "a"]))
    with pytest.raises(ValueError, match="Insufficient budget"):
        replay(panel(tmp_path), method="bayesian", mode="single", fraction=0.5)
