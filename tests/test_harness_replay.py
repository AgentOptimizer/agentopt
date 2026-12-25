"""Small local matrices exercise the same CC-Gittins loop as the desktop replay."""

import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from agentopt.harness_replay import ReplayPlan, _ReplaySelector, candidates, load_ale, replay, resume_plan
from agentopt.visualization.live_pareto import LiveParetoPlot


@pytest.fixture
def ale(tmp_path):
    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")

    pairs = [("A", "X"), ("A", "Y"), ("B", "Y")]
    write("metadata.json", {"benchmark": "ALE-CLI", "shape": [3, 16], "source": "offline"})
    write("configs.json", [{"model_name": m+h, "config": {"model": m, "harness": h}} for m, h in pairs])
    tasks = {f"question_{i}": {"task_id": f"task-{i}"} for i in range(16)}
    write("questions.json", tasks)
    for name, values in [
        ("accuracy_matrix", [0, .5, 1]),
        ("cost_matrix_usd", [0, 2, 1]),
        ("latency_matrix_seconds", [2, 3, 0]),
    ]:
        with (tmp_path / f"{name}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model_name", *tasks])
            for (m, h), value in zip(pairs, values):
                writer.writerow([m+h] + [value] * len(tasks))
    return tmp_path


def test_default_starts_full_desktop_replay(ale, monkeypatch):
    from agentopt import harness_replay

    captured = []
    monkeypatch.setattr(harness_replay, "replay",
                        lambda data, plan, runs_dir, show_window: captured.append((plan, show_window)))
    harness_replay.main(["--data-dir", str(ale)])
    assert captured == [(ReplayPlan(load_ale(ale).pairs, 100), True)]


def test_measured_pairs_and_score_cost_frontier(ale, monkeypatch):
    # The source contains B/Y only. No B/X, even if the user chooses both models.
    data = load_ale(ale)
    assert data.harnesses("B") == ["Y"]
    assert candidates(data, [("B", "Y"), ("A", "Y"), ("B", "Y")]) == data.pairs[1:]
    for invalid in [[], [("B", "X")]]:
        with pytest.raises(ValueError):
            candidates(data, invalid)
    monkeypatch.setattr("agentopt.model_selection.base.LLMTracker.start", pytest.fail)
    monkeypatch.setattr("agentopt.submission_outbox.resume_pending", pytest.fail)
    monkeypatch.setattr("agentopt.model_selection.base.BaseModelSelector._resolve_run_sharing", pytest.fail)
    monkeypatch.setenv("AGENTOPT_SUBMISSION_URL", "https://mock.invalid")
    folder = replay(data, ReplayPlan(data.pairs, 100), ale, show_window=False)
    result = json.loads((folder / "results.json").read_bytes())
    assert result["new_api_spend_usd"] == 0
    assert result["historical_spend_usd"] == 48
    assert result["total_evaluations"] == 48
    assert result["results"][1]["latency_seconds"] == 3
    assert {tuple(r["combo"].values()) for r in result["recommendations"]} == {("A", "X"), ("B", "Y")}
    assert (folder / "frontier.png").stat().st_size > 0
    assert len(set(resume_plan(data, folder / "checkpoint.json").prefix)) == 48


@pytest.mark.parametrize("file,old,new", [
    ("accuracy_matrix.csv", "AX,0,", "AX,,"),
    ("accuracy_matrix.csv", "AX,0,", "AX,1.2,"),
    ("cost_matrix_usd.csv", "AY,2,", "AY,nan,"),
    ("latency_matrix_seconds.csv", "BY,0,", "BY,-1,"),
    ("latency_matrix_seconds.csv", "question_0", "question_1"),
    ("cost_matrix_usd.csv", "AY,2,", "BY,2,"),
    ("configs.json", '"harness": "X"', '"harness": "Y"'),
    ("questions.json", "task-0", "task-1"),
    ("metadata.json", "ALE-CLI", "TUA-Bench"),
])
def test_refuse_incomplete_or_misaligned_data(ale, file, old, new):
    path = ale / file
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        load_ale(ale)


@pytest.mark.parametrize("cut", [4, 16])
def test_early_finish_and_continue(ale, cut):
    data = load_ale(ale)
    plan = ReplayPlan(data.pairs, 100)
    partial = _ReplaySelector(data, plan, ale).search(on_update=lambda s: s.total_evaluations < cut)
    assert partial.stop_reason == "user_stopped" and partial.total_evaluations == cut
    saved = resume_plan(data, ale / "checkpoint.json")
    assert len(saved.prefix) == cut
    updates = []
    restored = _ReplaySelector(data, saved, ale)
    end = restored.search(on_update=lambda s: updates.append(s.total_evaluations))
    assert updates[0] == cut
    assert len(restored.order) == len(set(restored.order)) == 48
    full = _ReplaySelector(data, plan, ale)
    assert full.search() == end
    assert full.order == restored.order


def test_changed_data_or_order_never_overwrites_checkpoint(ale):
    data = load_ale(ale)
    path = ale / "checkpoint.json"
    _ReplaySelector(data, ReplayPlan(data.pairs, 50), ale).search()
    old = path.read_bytes()
    saved = resume_plan(data, path)
    with pytest.raises(ValueError, match="changed"):
        resume_plan(replace(data, digest="other"), path)
    with pytest.raises(ValueError, match="order"):
        _ReplaySelector(data, replace(saved, prefix=saved.prefix[::-1]), ale).search()
    assert path.read_bytes() == old


def test_reopen_checkpoint_in_new_process_with_larger_budget(ale):
    data = load_ale(ale)
    _ReplaySelector(data, ReplayPlan(data.pairs, 50), ale).search()
    checkpoint = ale / "checkpoint.json"
    before = checkpoint.read_bytes()
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"), MPLBACKEND="Agg")
    out = ale / "out"
    subprocess.run([sys.executable, "-m", "agentopt.harness_replay", "--data-dir", str(ale),
                    "--runs-dir", str(out), "--resume", str(checkpoint), "--no-window",
                    "--coverage", "100"], env=env, cwd=ale, timeout=60, check=True)
    result = json.loads(next(out.glob("*/results.json")).read_bytes())
    assert result["restored_cells"] == 24 and result["total_evaluations"] == 48
    assert result["historical_spend_usd"] == 48
    assert checkpoint.read_bytes() == before


def test_replay_prices_are_per_task_and_live_defaults_are_unchanged(ale):
    data = load_ale(ale)
    plan = ReplayPlan((("A", "Y"),), 100)
    result = _ReplaySelector(data, plan, ale).search()
    for offline, price, label in [(True, 2, "USD / task"), (False, 2000, "USD / 1,000 queries")]:
        view = LiveParetoPlot(total_questions=16, total_combinations=1, show_window=False,
                              offline_replay=offline, score_bounds=(0, 1))
        view.update(result)
        assert view._frontier_point(result.recommendations[0]) == (price, .5)
        assert label in view.axis.get_xlabel()
        assert view.metric_values[1].get_text() == "$32.0000"
        assert [x.get_text() for x in view.recommendation_axis.texts if "Harness:" in x.get_text()] == ["Harness: Y"]


@pytest.mark.skipif(os.getenv("AGENTOPT_TEST_TK") != "1", reason="Requires a native Tk desktop")
def test_picker_filters_by_model_and_keeps_a_unique_shortlist(ale):
    import tkinter as tk
    from agentopt.visualization.harness_picker import HarnessPicker

    data = load_ale(ale)
    root = tk.Tk()
    root.withdraw()
    try:
        picker = HarnessPicker(root, data, ale)
        assert picker.selected == set(data.pairs)
        picker.clear.invoke()
        assert picker.start.instate(["disabled"])
        picker.model.set("B")
        picker.change_model()
        assert tuple(picker.harness["values"]) == ("Y",)
        picker.add.invoke()
        assert picker.add.instate(["disabled"])
        picker.model.set("A")
        picker.change_model()
        picker.add.invoke()
        assert picker.selected == {("B", "Y"), ("A", "X")}
        picker.only.invoke()
        assert picker.selected == {("A", "X")}
    finally:
        root.destroy()
