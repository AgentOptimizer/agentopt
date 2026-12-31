"""Small local matrices exercise the same CC-Gittins loop as the desktop replay."""

import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from agentopt import ModelHarnessPair
from agentopt.harness import display_combo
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
    assert {(r["combo"]["pair"], r["harnesses"]["pair"]) for r in result["recommendations"]} == {
        ("A", "X"), ("B", "Y")}
    assert result["pairs"] == [["A", "X"], ["A", "Y"], ["B", "Y"]]
    assert [(r["combo"]["pair"], r["harnesses"]["pair"]) for r in result["results"]] == [
        ("A", "X"), ("A", "Y"), ("B", "Y")]
    assert {tuple(pair.values()) for pair in result["updates"][-1]["recommended"]} == {("A", "X"), ("B", "Y")}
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
        lines = [x.get_text() for x in view.recommendation_axis.texts]
        if offline:
            assert "Model: A" in lines and "Harness: Y" in lines
        else:
            assert "Pair: A @ Y" in lines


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
        assert picker.selected == {ModelHarnessPair("B", "Y"), ModelHarnessPair("A", "X")}
        picker.only.invoke()
        assert picker.selected == {ModelHarnessPair("A", "X")}
    finally:
        root.destroy()


def test_old_replay_checkpoint_uses_original_pair_and_task_order(ale):
    data = load_ale(ale)
    fixture = {
        "settings": {"format": "ale-cli-replay-v1", "seed": 42, "batch_size": 4},
        "data_sha256": data.digest, "pairs": [["A", "X"], ["A", "Y"], ["B", "Y"]],
        "coverage": 50, "order": [[0, 2], [0, 10], [0, 0], [0, 3], [1, 2], [1, 13], [1, 9], [1, 15]],
    }
    checkpoint = ale / "legacy.json"
    checkpoint.write_text(json.dumps(fixture))
    plan = resume_plan(data, checkpoint)
    selector = _ReplaySelector(data, plan, ale)
    combos = selector._all_combos()
    assert len(combos) == 3
    for combo, original in zip(combos, data.pairs, strict=True):
        assert list(combo) == ["pair"]
        assert isinstance(combo["pair"], ModelHarnessPair)
        assert combo["pair"] is original
    restored = selector.search()
    assert restored.total_evaluations == 24
    assert selector.order[:8] == list(plan.prefix)
    assert json.loads((ale / "checkpoint.json").read_bytes())["pairs"] == fixture["pairs"]
    for broken in (["AX"], ["A @ X"], [["A", "X", "unknown"]]):
        checkpoint.write_text(json.dumps(dict(fixture, pairs=broken)))
        with pytest.raises(ValueError, match="Invalid checkpoint"):
            resume_plan(data, checkpoint)


def test_variant_identity_survives_search_history_export_and_resume(ale):
    path = ale / "configs.json"
    configs = json.loads(path.read_bytes())
    for row, identity in zip(configs[:2], ("lite", "full"), strict=True):
        row["config"].update(harness="X", harness_version="v2", harness_config_id=identity)
    path.write_text(json.dumps(configs))
    data = load_ale(ale)
    with pytest.raises(ValueError, match="Multiple measured variants"):
        candidates(data, [("A", "X")])
    plan = ReplayPlan(data.pairs[:2])
    folder = replay(data, plan, ale, show_window=False)
    result = json.loads((folder / "results.json").read_bytes())
    assert resume_plan(data, folder / "checkpoint.json").pairs == plan.pairs
    for records in (result["results"], result["recommendations"]):
        assert len(records) == 2
        assert {r["harness_config_ids"]["pair"] for r in records} == {"lite", "full"}
        for r in records:
            assert r["combo"] == {"pair": "A"} and r["harnesses"] == {"pair": "X"}
            assert r["harness_versions"] == {"pair": "v2"}
    assert {r["harness_config_id"] for r in result["updates"][-1]["recommended"]} == {"lite", "full"}


@pytest.mark.skipif(os.getenv("AGENTOPT_TEST_TK") != "1", reason="Requires a native Tk desktop")
def test_picker_selects_the_exact_supplied_variant(ale):
    import tkinter as tk
    from agentopt.visualization.harness_picker import HarnessPicker

    path = ale / "configs.json"
    configs = json.loads(path.read_bytes())
    for item, profile in zip(configs[:2], ("standard", "extended"), strict=True):
        item["config"].update(harness="Example Harness", harness_version="1", harness_config_id=profile)
    path.write_text(json.dumps(configs))
    data = load_ale(ale)
    root = tk.Tk()
    root.withdraw()
    try:
        picker = HarnessPicker(root, data, ale)
        picker.tree.selection_set("1")
        picker.choose_row(None)
        assert picker.pair is data.pairs[1]
        assert picker.tree.set("1", "Harness") == "Example Harness"
        assert picker.tree.set("1", "Version") == "1"
        assert picker.tree.set("1", "Config ID") == "extended"
        assert "extended" in picker.available["text"]
        picker.only.invoke()
        assert picker.selected == {data.pairs[1]}
        picker.harness.current(0)
        picker.focus_pair()
        picker.add.invoke()
        assert picker.selected == set(data.pairs[:2])
    finally:
        root.destroy()


@pytest.mark.skipif(os.getenv("AGENTOPT_TEST_TK") != "1", reason="Requires a native Tk desktop")
def test_picker_distinguishes_long_ids_with_the_same_prefix_and_suffix(ale):
    import tkinter as tk
    from agentopt.visualization.harness_picker import HarnessPicker

    ids = [f"research-code-editing-large-context-{name}-with-tools-2026.12.30" for name in ("a", "b")]
    pairs = tuple(ModelHarnessPair("A", "DSH", "0.2.1-rc.3", p) for p in ids)
    root = tk.Tk()
    root.withdraw()
    try:
        picker = HarnessPicker(root, replace(load_ale(ale), pairs=pairs), ale)
        assert len(set(picker.harness["values"])) == 2
        for i, pair in enumerate(pairs):
            picker.harness.current(i)
            picker.focus_pair()
            assert picker.pair is pair
            assert ids[i] in picker.available["text"]
            assert picker.tree.set(str(i), "Config ID") == ids[i]
    finally:
        root.destroy()


@pytest.mark.parametrize("offline", [True, False])
def test_same_model_dsh_profiles_are_readable_and_individually_selectable(offline):
    from types import SimpleNamespace
    from matplotlib.backend_bases import MouseEvent

    ids = ("Minimal", "Standard", "Code", "Creator")
    model = "DeepSeek V4 Pro"
    pairs = [ModelHarnessPair(model, "DSH", "0.2.1-rc.3", profile) for profile in ids]
    items = [SimpleNamespace(
        model_name=str(p), combo={"pair": model}, harnesses={"pair": p.harness},
        harness_versions={"pair": p.harness_version}, harness_config_ids={"pair": p.harness_config_id},
        conservative_accuracy=.4 + i*.1, conservative_cost_usd=.0003 * (i+1), observed_samples=4,
    ) for i, p in enumerate(pairs)]
    view = LiveParetoPlot(total_questions=48, total_combinations=4, show_window=False, offline_replay=offline)
    try:
        view.update(SimpleNamespace(stop_reason="running", total_evaluations=16, selection_cost=.01,
                                    is_final=False, get_recommendations=lambda: items))
        view.figure.canvas.draw()
        assert len(view._card_regions) == 4
        assert view._legend_scroll_limit == pytest.approx(0)
        for profile, pair in zip(ids, pairs, strict=True):
            lines = view.recommendation_axis.texts
            text = next(t for t in lines if f"Config ID: {profile}" in t.get_text())
            assert "Harness Version: 0.2.1-rc.3" in text.get_text()
            box = text.get_window_extent()
            assert text.get_tightbbox(view.figure.canvas.get_renderer()).bounds == pytest.approx(box.bounds)
            assert not any(box.overlaps(other.get_window_extent()) for other in lines if other is not text)
            event = MouseEvent("button_press_event", view.figure.canvas, *box.get_points().mean(axis=0), button=1)
            assert view._card_at(event) == str(pair)
    finally:
        view.plt.close(view.figure)


def test_callback_cannot_mutate_historical_observations(ale):
    data = load_ale(ale)
    selector = _ReplaySelector(data, ReplayPlan(data.pairs), ale)

    def inspect(snapshot):
        snapshot.results[0].datapoint_results[0].score = 0.9
        if snapshot.recommendations:
            snapshot.recommendations[0].harnesses["pair"] = "overwritten"

    result = selector.search(on_update=inspect)
    assert result.results[0].datapoint_results[0].score == 0
    assert {display_combo(r)["pair"] for r in result.recommendations} == {"A @ X", "B @ Y"}
    assert "overwritten" not in json.dumps(selector.frames)


def test_live_adapter_cards_and_checkpoint_use_the_real_model(tmp_path, monkeypatch):
    """Run the live SDK path through the same plot, with no external HTTP."""
    import httpx
    from agentopt import Check, CheckState, ModelSelector, adapter_pair
    from agentopt.proxy import LLMTracker

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("AGENTOPT_GATEWAY_URL", raising=False)
    sent = []

    def provider(request):
        body = json.loads(request.content)
        sent.append(body["model"])
        review = body["messages"][0]["content"].startswith("review")
        return httpx.Response(200, json={"model": body["model"], "answer": int(review),
                                         "usage": {"prompt_tokens": 20 if review else 10, "completion_tokens": 2}})

    class Adapter:
        harness = "rewrite"
        harness_version = "1"

        def __init__(self, profile):
            self.harness_config_id = profile

        def validate_local(self, model):
            return Check(CheckState.PASS, "Ready")

        def run(self, model, question):
            message = {"role": "user", "content": f"{self.harness_config_id} {question}"}
            with httpx.Client(transport=httpx.MockTransport(provider), trust_env=False) as client:
                response = client.post("https://mock.invalid/v1/chat/completions",
                                       json={"model": model, "messages": [message]})
            return response.json()["answer"]

    for restoring in (False, True):
        pairs = [adapter_pair("local", Adapter(profile)) for profile in ("fast", "review")]
        selector = ModelSelector(
            models={"solver": pairs}, dataset=[("a", 1), ("b", 1)],
            eval_fn=lambda expected, actual: float(expected == actual), tracker=LLMTracker(cache=False, cache_dir=None),
            model_prices={"local": {"input_price": 1, "output_price": 2}},
            method="gittins", objective_mode="multi", batch_size=1, upload=False,
            checkpoint_id="mock-1", checkpoint_path=tmp_path / "live.sqlite3",
        )
        plot = LiveParetoPlot(total_questions=2, show_window=False)
        result = selector.select_best(show_ui=plot, parallel=False)
        assert selector.restored_cells == (4 if restoring else 0)
        assert sent == ["local"] * 4
        assert result.selection_cost == pytest.approx(0.000076)
        assert len(result.recommendations) == 2
        for rec in result.recommendations:
            assert rec.combo == {"solver": "local"} and rec.harnesses == {"solver": "rewrite"}
            assert rec.harness_versions == {"solver": "1"}
            assert rec.harness_config_ids["solver"] in ("fast", "review")
            assert display_combo(rec)["solver"] in " ".join(t.get_text() for t in plot.recommendation_axis.texts)
