"""The graphical view consumes real selector snapshots without model APIs."""

import sys
import threading
import time
from types import SimpleNamespace

import pytest

matplotlib = pytest.importorskip("matplotlib")

matplotlib.use("Agg", force=True)

from agentopt import ModelSelector
from agentopt.visualization.live_pareto import LiveParetoPlot, local_desktop_available
from tests.test_gittins import RecordingTracker, make_selector


@pytest.mark.parametrize(("method", "mode", "target"), [
    ("gittins", "single", 4), ("gittins", "multi", 4),
    ("random_configurations", "single", 4), ("random_configurations", "multi", 4),
    ("random_questions", "single", 2), ("random_questions", "multi", 2),
    ("ucb", "single", 2), ("bayesian", "single", 4),
])
def test_first_recommendation_progress(method, mode, target, tmp_path):
    if method == "bayesian":
        pytest.importorskip("botorch")
    release = threading.Event()
    tracker = RecordingTracker()
    scored = []

    class Agent:
        def __init__(self, models):
            self.model = models["solver"]

        def run(self, question):
            tracker.record(self.model, 100)
            return .8

    def evaluate(expected, actual):
        if len(scored) == 1:
            assert release.wait(8), "first cell was not displayed before the second score"
        scored.append(actual)
        return actual

    options = dict(batch_size=2, grid_size=33, checkpoint_path=None) if method == "gittins" else {}
    selector = ModelSelector(agent=Agent, models={"solver": ["a", "b"]}, dataset=[(q, None) for q in range(4)],
                             eval_fn=evaluate, tracker=tracker, method=method, objective_mode=mode, upload=False,
                             model_prices={m: {"input_price": 1, "output_price": 0} for m in ("a", "b")}, **options)
    plot = LiveParetoPlot(total_questions=4, objective_mode=mode, show_window=False, output=tmp_path / "run.png")
    progress = []

    def inspect():
        if plot.progress_axis.get_visible():
            assert not plot.axis.get_visible()
            assert plot.empty_title.get_text() == "Collecting initial samples…"
            progress.append(plot.progress_fill.get_width())
            if plot.empty_detail.get_text().startswith(f"1 / {target} evaluations"):
                release.set()

    plot.pump_events = inspect
    try:
        final = plot.run(selector, parallel=False, max_concurrent=2)
        assert final.is_final and release.is_set() and 1 / target in progress
        assert plot.axis.get_visible() and not plot.progress_axis.get_visible()
        if method.startswith("random_"):
            assert plot._subtitle.get_text().endswith("Algorithm: " + method.replace("_", " ").capitalize())
        if mode == "multi":
            assert any(t.get_text() == "Ordered by deployment cost" for t in plot.recommendation_axis.texts)
            assert plot.axis.get_ylabel() == "Estimated quality"
            if method.startswith("random_"):
                assert any(t.get_text().startswith("Mean quality ") for t in plot.recommendation_axis.texts)
                assert "Based on tested questions" in plot._chart_note.get_text()
    finally:
        release.set()
        plot.plt.close(plot.figure)


def test_interactive_shell_with_non_gui_backend_stays_headless(monkeypatch):
    monkeypatch.setattr(sys, "ps1", ">>> ", raising=False)
    for key in ("CI", "SSH_TTY", "SSH_CONNECTION"):
        monkeypatch.delenv(key, raising=False)
    with matplotlib.rc_context({"backend": "Agg"}):
        assert not local_desktop_available()


@pytest.mark.parametrize("installed", [True, False])
def test_script_inheriting_terminal_uses_desktop_backend(monkeypatch, installed):
    for key in ("CI", "SSH_TTY", "SSH_CONNECTION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delattr(sys, "ps1", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(matplotlib.cbook, "_get_running_interactive_framework", lambda: None)
    monkeypatch.setattr(matplotlib, "get_backend", lambda: "TkAgg")
    # Simulate the backend together with the display. Native Tk lifecycle
    # coverage lives in test_live_pareto_tk.py.
    backend = SimpleNamespace(FigureCanvas=SimpleNamespace(required_interactive_framework="tk"))
    monkeypatch.setitem(sys.modules, "matplotlib.backends.backend_tkagg", backend if installed else None)
    assert local_desktop_available() is installed


@pytest.mark.parametrize("mode, desktop, options", [
    ("single", False, {}), ("multi", False, {}), ("multi", True, {"show_ui": False}),
])
def test_selection_without_auto_window(monkeypatch, mode, desktop, options):
    monkeypatch.setattr("agentopt.visualization.live_pareto.local_desktop_available", lambda: desktop)
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "figure", lambda **kwargs: pytest.fail("selection opened a window"))
    selector, tracker = make_selector(mode=mode, count=1)
    result = selector.select_best(**options)
    assert result.total_evaluations == len(tracker.records) == 4


@pytest.mark.parametrize("mode,chart", [("single", "selection.png"), ("multi", "frontier.png")])
@pytest.mark.parametrize("fail", [False, True])
def test_run_folder_contains_live_trace_and_reports_path(tmp_path, monkeypatch, capsys, mode, chart, fail):
    import json
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

    def evaluate(question):
        trace, = tmp_path.rglob("*.jsonl")
        assert json.loads(trace.read_text(encoding="utf8"))["event"] == "evaluation_started"
        if fail:
            raise RuntimeError("mock provider failed")
        return 1

    selector, _ = make_selector(count=1, mode=mode, outcomes={"cheap": evaluate})
    if fail:
        with pytest.raises(RuntimeError, match="Evaluation failed"):
            selector.select_best(show_ui=False)
    else:
        selector.select_best(show_ui=False)
    trace, = tmp_path.rglob("*.jsonl")
    folder = trace.parent.parent
    assert trace.parent.name == "traces"
    terminal = capsys.readouterr()
    assert f"Run folder: {folder}" in (terminal.err if fail else terminal.out)
    if fail:
        assert "evaluation_failed" in trace.read_text(encoding="utf8")
        assert not (folder / "results.json").exists()
    else:
        assert json.loads((folder / "results.json").read_text(encoding="utf8"))["is_final"]
        assert (folder / chart).read_bytes().startswith(b"\x89PNG")


def test_live_plot_runs_user_supplied_two_role_workflow(tmp_path):
    tracker = RecordingTracker()
    models = {"draft": ["cheap", "strong"], "review": ["cheap", "strong"]}
    dataset = [(f"question-{i}", None) for i in range(4)]

    class Agent:
        def __init__(self, selected):
            self.selected = selected

        def run(self, question):
            tracker.record(self.selected["draft"], 1000)
            tracker.record(self.selected["review"], 1000)
            return 0.4 + 0.2 * (self.selected["draft"] == "strong") + 0.2 * (
                self.selected["review"] == "strong"
            )

    selector = ModelSelector(
        agent=Agent, models=models, dataset=dataset,
        eval_fn=lambda expected, actual: actual,
        method="gittins", objective_mode="multi",
        tracker=tracker, model_prices={
            "cheap": {"input_price": 1, "output_price": 0},
            "strong": {"input_price": 4, "output_price": 0},
        },
        warm_start_batch_size=2, batch_size=2, grid_size=33,
    )
    output = tmp_path / "frontier.png"
    plot = LiveParetoPlot(total_questions=len(dataset), warm_total=8,
                          show_window=False, output=output)
    updates = []
    result = plot.run(selector, max_concurrent=2, on_update=updates.append)

    assert result.is_final and result.total_evaluations == 16
    assert all(set(r.combo) == {"draft", "review"} for r in result.get_recommendations())
    assert updates[-1].is_final and plot.finished
    assert plot._last_evaluations == result.total_evaluations
    assert output.read_bytes().startswith(b"\x89PNG")


def test_callback_stop_also_applies_in_plot_mode():
    selector, tracker = make_selector()
    plot = LiveParetoPlot(total_questions=8, show_window=False)
    try:
        result = plot.run(selector, warm_start_max_concurrent=1, on_update=lambda snapshot: snapshot.total_evaluations < 2)
        assert result.stop_reason == "user_stopped"
        assert result.total_evaluations == len(tracker.records) == 2
    finally:
        plot.plt.close(plot.figure)


def test_single_score_history_uses_full_coverage_and_unpenalized_scores():
    from types import SimpleNamespace

    view = LiveParetoPlot(total_questions=10, objective_mode="single", show_window=False)
    best = SimpleNamespace(model_name="chosen", combo={"planner": "large", "solver": "small"},
                           accuracy=.7, combined_objective=-.2, datapoint_results=[None] * 3)
    candidate = SimpleNamespace(model_name="chosen", accuracy=.76, conservative_objective=-.3, observed_samples=3)
    snapshot = SimpleNamespace(stop_reason="running", selection_cost=None, is_final=False,
                               total_evaluations=5, get_best=lambda: best, recommendations=[candidate],
                               estimates_full_dataset_score=True)
    try:
        view.update(snapshot)
        assert view.axis.get_xlabel() == "Entries evaluated (%)"
        assert not view.axis.lines  # Wait for a real denominator before plotting percentages.
        assert list(view.axis.get_xticks()) == [0]
        snapshot.matrix = SimpleNamespace(configurations=["A", "B"], question_ids=list(range(10)))
        view.update(snapshot)
        assert view.axis.get_xlim()[0] == 25
        assert view.axis.get_xticklabels()[-1].get_text() == "25%"
        assert list(view.axis.lines[0].get_xdata()) == [25]
        assert list(view.axis.lines[0].get_ydata()) == [.76]
        assert view.metric_values[-1].get_text() == "0.7600"
        assert view.score_heading.get_text() == "ESTIMATED MEAN SCORE"
        assert view.axis.get_ylabel() == "Estimated mean score"
        assert "10/10 tested" not in {t.get_text() for t in view.axis.texts}
        assert view._chart_note.get_text() == "Latest recommendation: estimated mean score over all 10 questions"
        assert not view.axis.patches
        assert view.score_scope.get_text() == "All 10 questions"
        assert {"Planner: large", "Solver: small", "Estimated mean 0.7600", "Observed mean 0.7000  ·  3/10 tested"} <= {
            item.get_text() for item in view.recommendation_axis.texts}
        snapshot.estimates_full_dataset_score = False
        candidate.observed_samples = 2
        view.update(snapshot)
        assert view.score_heading.get_text() == "MEAN SCORE"
        assert view.score_scope.get_text() == "2 tested questions"
        card_text = [item.get_text() for item in view.recommendation_axis.texts]
        assert [line for line in card_text if line.startswith("Mean score ")] == ["Mean score 0.7600 · 2/10 tested"]
        assert not any(line.startswith(("Average score ", "Observed mean ")) for line in card_text)
        assert view.axis.get_ylabel() == "Mean score on tested questions"
        assert view._chart_note.get_text() == "Latest recommendation: mean score on 2 tested questions"
        snapshot.total_evaluations = 10
        snapshot.recommendations = []
        snapshot.is_final = True
        view.update(snapshot)
        assert list(view.axis.lines[0].get_xdata()) == [25, 50]
        assert view.axis.get_xlim() == (25, 50)
        assert list(view.axis.lines[0].get_ydata()) == [.76, .7]
        assert view.score_scope.get_text() == "3 tested questions"
        best.datapoint_results = [None] * 10
        candidate.observed_samples = 10
        candidate.accuracy = best.accuracy
        snapshot.estimates_full_dataset_score = True
        snapshot.total_evaluations = 16
        snapshot.recommendations = [candidate]
        view.update(snapshot)
        assert next(t for t in view.axis.texts if t.get_text() == "10/10 tested").xy == (80, .7)
        snapshot.total_evaluations = 20
        view.update(snapshot)
        assert view.score_heading.get_text() == "MEAN SCORE"
        assert view.score_scope.get_text() == "All 10 questions"
        assert view.axis.get_xlim() == (25, 100)
        assert view.axis.get_ylabel() == "Estimated mean score"
        assert next(t for t in view.axis.texts if t.get_text() == "10/10 tested").xy == (100, .7)
    finally:
        view.plt.close(view.figure)


def test_one_question_gittins_chart_shows_both_ranks(tmp_path):
    selector, _ = make_selector(mode="single", count=1, outcomes={"cheap": .6, "middle": .8})
    view = LiveParetoPlot(total_questions=1, total_combinations=2, objective_mode="single",
                          show_window=False, output=tmp_path / "selection.png")
    try:
        view.run(selector)
        runner_up = next(line for line in view.axis.lines if line.get_label() == "Rank 2")
        assert list(runner_up.get_xdata()) == [100]
        assert list(runner_up.get_ydata()) == pytest.approx([.6])
        assert runner_up.get_marker() == "_" and runner_up.get_markevery() == [0]
        assert view.output.read_bytes().startswith(b"\x89PNG")
    finally:
        view.plt.close(view.figure)


def test_rank_bands_follow_current_configuration_in_live_and_exported_chart(tmp_path, monkeypatch):
    from types import SimpleNamespace

    view = LiveParetoPlot(total_questions=10, total_combinations=2, objective_mode="single",
                          show_window=False, output=tmp_path / "selection.png")

    def update(count, ranked, final=False):
        rows = [SimpleNamespace(model_name=name, combo={"solver": name}, accuracy=mean,
                                datapoint_results=[None] * n) for name, mean, sd, n in ranked]
        candidates = [SimpleNamespace(model_name=name, accuracy=mean, accuracy_std=sd, observed_samples=n)
                      for name, mean, sd, n in ranked]
        view.update(SimpleNamespace(total_evaluations=count, stop_reason="user_stopped" if final else "running",
                                    get_best=lambda: rows[0], recommendations=candidates[:1], results=rows,
                                    _runner_up=candidates[1] if len(rows) > 1 else None,
                                    estimates_full_dataset_score=True, is_final=final, selection_cost=0))

    saved_bands = []
    save = view._save_plot

    def capture_export():
        saved_bands.extend(band.get_paths()[0].vertices.copy() for band in view.axis.collections)
        save()

    monkeypatch.setattr(view, "_save_plot", capture_export)
    try:
        update(2, [("A", .65, .1, 2)])
        assert len(view.axis.collections) == 1 and view._score_history[-1].second is None
        update(6, [("A", .68, .12, 3), ("B", .63, .1, 3)])
        assert view.axis.lines[1].get_markevery() == [1]
        band_label = "Uncertainty bands: benchmark mean ± 1 posterior std"
        assert view._chart_note.get_text() == band_label
        update(14, [("B", .82, .02, 8), ("A", .65, .04, 6)], final=True)
        assert view._chart_note.get_text() == band_label
        assert [row.combo["solver"] for row, _ in view._ranked] == ["B", "A"]
        assert [point.first.model_name for point in view._score_history] == ["A", "A", "B"]
        card_text = [t.get_text() for t in view.recommendation_axis.texts]
        assert "Posterior mean 0.8200  ·  Posterior std 0.0200" in card_text
        assert all("LCB" not in line and "UCB" not in line for line in card_text)
        for vertices, expected in zip(saved_bands, [(.56, .80, .80, .84), (.53, .73, .61, .69)], strict=True):
            for x, bounds in [(30, expected[:2]), (70, expected[2:])]:
                ys = [y for xx, y in vertices if xx == x]
                assert (min(ys), max(ys)) == pytest.approx(bounds)
        update(18, [("B", .80, 0., 10), ("A", .78, .01, 8)])
        endpoint = view.axis.lines[-1]
        assert endpoint.get_marker() == "D" and list(endpoint.get_xdata()) == [90]
        assert endpoint.get_markerfacecolor() != endpoint.get_markeredgecolor()
        update(19, [("A", .81, .01, 9), ("B", .80, 0., 10)])
        endpoint = view.axis.lines[-1]
        assert endpoint.get_marker() == "o" and endpoint.get_markerfacecolor() == endpoint.get_color()
        assert all(line.get_marker() != "D" for line in view.axis.lines)
        assert all(t.get_text() != "10/10 tested" for t in view.axis.texts)
        assert list(view.axis.lines[0].get_xdata()) == [10, 30, 70, 90, 95]
        assert not view.axis.lines[0].get_marker() and not view.axis.lines[1].get_marker()
        assert view.output.read_bytes().startswith(b"\x89PNG")
    finally:
        view.plt.close(view.figure)


def test_single_arm_predictive_band_uses_only_evaluated_questions():
    import math
    from agentopt.model_selection.score_history import ScoreCheckpoint

    selector, _ = make_selector(mode="single", outcomes={"cheap": lambda q: .2 * q}, count=6,
                                batch_size=2, recommendation_min_samples=3)
    history = []

    def check(snapshot):
        best = snapshot.get_best()
        if best is None:
            assert not snapshot.recommendations
            return
        point = ScoreCheckpoint.from_snapshot(snapshot, best)
        assert point.second is None
        n = len(best.datapoint_results)
        observed = sum(dp.score for dp in best.datapoint_results)
        latent_var = 1 / (1 / .04 + n / .25)
        latent_mean = latent_var * (.5 / .04 + observed / .25)
        mean = (observed + (6-n) * latent_mean) / 6
        sd = math.sqrt((6-n)**2 * latent_var + (6-n) * .25) / 6
        assert (point.first.mean, point.first.sd, point.first.lower, point.first.upper) == pytest.approx(
            (mean, sd, mean-sd, mean+sd))
        history.append(point)

    selector.select_best(parallel=False, show_ui=False, on_update=check)
    assert history[0].first.samples == 4 and history[0].first.sd > 0
    assert history[-1].first.samples == 6 and history[-1].first.sd == 0


@pytest.mark.parametrize("warm_cells", [3, 6, 12])
def test_single_chart_marks_observed_warmup_coverage(warm_cells):
    from types import SimpleNamespace

    view = LiveParetoPlot(total_questions=8, total_combinations=3, warm_total=warm_cells,
                          objective_mode="single", show_window=False)
    snapshot = SimpleNamespace(stop_reason="warming_up", selection_cost=None, is_final=False,
                               total_evaluations=2, get_best=lambda: None, recommendations=[])
    try:
        view.update(snapshot)
        assert view.progress_axis.get_visible() and not view.axis.get_visible()
        assert view.progress_fill.get_width() == pytest.approx(2 / warm_cells)
        assert view.empty_detail.get_text().startswith(f"2 / {warm_cells} evaluations")
        first = SimpleNamespace(model_name="one", combo={"solver":"A"}, accuracy=.7,
                                datapoint_results=[None] * 2)
        second = SimpleNamespace(model_name="two", combo={"solver":"B"}, accuracy=.6,
                                 datapoint_results=[None] * 2)
        snapshot.get_best = lambda: first
        snapshot.results = [first, second]
        snapshot._runner_up = SimpleNamespace(model_name="two", accuracy=.62, observed_samples=2)
        snapshot.stop_reason = "running"
        snapshot.total_evaluations = warm_cells
        view.update(snapshot)
        snapshot.total_evaluations = 18
        snapshot._first_stop = 16
        view.update(snapshot)
        assert view.axis.get_visible() and not view.progress_axis.get_visible()
        lines = {line.get_label(): line for line in view.axis.lines}
        for rank, score in (("Rank 1", .7), ("Rank 2", .62)):
            assert list(lines[rank].get_xdata()) == pytest.approx([100 * warm_cells / 24, 75])
            assert list(lines[rank].get_ydata()) == [score, score]
        stop, = [line for line in view.axis.lines if line.get_linestyle() == "--"]
        assert list(stop.get_xdata()) == pytest.approx([100 * 16 / 24] * 2)
        label = next(t for t in view.axis.texts if t.get_text() == "Suggested stop")
        assert label.xy == pytest.approx((stop.get_xdata()[0], 1))
        assert label.get_ha() == "center" and label.get_va() == "bottom"
        assert {"1", "2", "Solver: A", "Solver: B"} <= {t.get_text() for t in view.recommendation_axis.texts}
    finally:
        view.plt.close(view.figure)


@pytest.mark.parametrize("mode", ["single", "multi"])
def test_pause_continue_and_finish_control_real_selection(tmp_path, mode):
    def measured(score):
        def run(_question):
            time.sleep(0.04)
            return score
        return run

    selector, tracker = make_selector(count=12, mode=mode, outcomes={
        "cheap": measured(0.6), "middle": measured(0.8),
        "expensive": measured(0.9), "dominated": measured(0.5),
    })
    plot = LiveParetoPlot(total_questions=12, warm_total=8, objective_mode=mode,
                          show_window=False, output=tmp_path / "stopped.png")
    plot.toggle_pause(None)
    updates = []

    def inspect(snapshot):
        assert threading.current_thread() is threading.main_thread()
        updates.append(snapshot)
        if len(updates) == 1:
            assert plot._pause_active
            plot.toggle_pause(None)
        elif len(updates) == 2:
            plot.finish_search(None)

    result = plot.run(selector, max_concurrent=2, on_update=inspect)

    assert result.is_final and result.stop_reason == "user_stopped"
    assert result.total_evaluations < 4 * 12
    assert tracker.stopped and updates[-1].is_final
    assert (tmp_path / "stopped.png").read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("mode", ["single", "multi"])
def test_evaluation_limit_explained_in_window_and_terminal(mode, capsys):
    from types import SimpleNamespace
    from agentopt.benchmark_runner import show_progress

    snapshot = SimpleNamespace(
        is_final=True, stop_reason="question_budget", total_evaluations=36, selection_cost=0.,
        matrix=SimpleNamespace(configurations=range(6), question_ids=range(12)),
        objective_mode=mode, get_best=lambda: None, get_recommendations=lambda: [],
        stop_recommended=False, search_cost_overshoot_usd=0.,
    )
    view = LiveParetoPlot(total_questions=12, objective_mode=mode, show_window=False)
    try:
        view.update(snapshot)
        message = "The next batch would exceed the evaluation limit. Completed 36 of 72 evaluations (50%)."
        assert " ".join(view.detail_text.get_text().split()) == message
        show_progress(snapshot, total_questions=12)
        assert f"Reason: {message}" in capsys.readouterr().out
    finally:
        view.plt.close(view.figure)


@pytest.mark.parametrize(("reason", "message"), [
    ("user_stopped", "You requested a stop."),
    ("direction_eta_numerical_floor", "The search reached its numerical stopping limit."),
])
def test_final_export_survives_closed_window_dimensions(tmp_path, reason, message):
    from types import SimpleNamespace
    from PIL import Image

    plot = LiveParetoPlot(total_questions=4, warm_total=8, show_window=False,
                          output=tmp_path / "closed.png")
    plot.figure.set_size_inches(0, 0, forward=False)
    plot.update(SimpleNamespace(stop_reason=reason, total_evaluations=2,
                                selection_cost=0.01, is_final=True,
                                get_recommendations=lambda: []))
    assert plot.status_text.get_text() == "Finished"
    assert plot.detail_text.get_text() == message
    with Image.open(plot.output) as image:
        assert image.size == (1888, 1152)
    assert not plot.pause_button.active
    assert not plot.finish_button.active


@pytest.mark.parametrize("finish_while_paused", [False, True])
def test_pause_freezes_work_and_spend_then_resume_or_finish(tmp_path, finish_while_paused):
    selector, tracker = make_selector(count=8)
    plot = LiveParetoPlot(total_questions=8, total_combinations=4, warm_total=8,
                          show_window=False, output=tmp_path / "controlled.png")
    original_update = plot.update
    snapshots = []
    pause_requested = False
    paused_at = None
    frozen = None
    continued = False

    def update(snapshot):
        nonlocal pause_requested
        original_update(snapshot)
        snapshots.append(snapshot)
        assert plot.metric_values[0].get_text() == f"{snapshot.total_evaluations / 32 * 100:.2f}%"
        expected_spend = f"${snapshot.selection_cost:.4f}"
        if snapshot.selection_cost == 0:
            expected_spend = "$0"
        elif snapshot.selection_cost < .0001:
            expected_spend = "<$0.0001"
        assert plot.metric_values[1].get_text() == expected_spend
        assert plot.metric_values[2].get_text() == str(len(snapshot.get_recommendations()))
        if snapshot.get_recommendations():
            expected = sorted(snapshot.get_recommendations(), key=lambda r: r.conservative_cost_usd)
            assert list(plot.axis.lines[0].get_xdata()) == pytest.approx([r.conservative_cost_usd * 1000 for r in expected])
        if not pause_requested and snapshot.get_recommendations() and not snapshot.is_final:
            plot.pause_button._observers.process("clicked", None)
            assert plot.status_text.get_text() == "Pausing…"
            pause_requested = True
        elif continued and not snapshot.is_final:
            plot.finish_button._observers.process("clicked", None)
            assert plot.status_text.get_text() == "Finishing…"

    def pump():
        nonlocal paused_at, frozen, continued
        plot._render_status()
        if plot._pause_active:
            current = (len(tracker.records), plot._last_evaluations, plot._last_spent)
            if paused_at is None:
                paused_at, frozen = time.monotonic(), current
            assert current == frozen
            assert plot.status_text.get_text() == "Paused"
            if time.monotonic() - paused_at >= .2:
                if finish_while_paused:
                    plot.finish_button._observers.process("clicked", None)
                else:
                    plot.pause_button._observers.process("clicked", None)
                    continued = True
                    assert plot.status_text.get_text() == "Searching"

    plot.update = update
    plot.pump_events = pump
    result = plot.run(selector, max_concurrent=2)
    assert paused_at is not None
    assert result.is_final and result.stop_reason == "user_stopped"
    assert len(tracker.records) == result.total_evaluations
    assert result.selection_cost == pytest.approx(sum(r.prompt_tokens / 1_000_000 for r in tracker.records))
    assert plot.status_text.get_text() == "Finished"
    assert not plot.pause_button.active and not plot.finish_button.active
    assert not plot.paused and not plot._pause_active
    assert result.total_evaluations < 32
    assert snapshots[-1].model_dump() == result.model_dump()
    assert all(a.selection_cost <= b.selection_cost for a, b in zip(snapshots, snapshots[1:]))


def test_spend_card_distinguishes_free_and_subprecision_prices():
    from types import SimpleNamespace

    view = LiveParetoPlot(total_questions=1, show_window=False)
    try:
        for cost, label in [(0, "$0"), (.000018, "<$0.0001"), (.0001, "$0.0001"), (None, "Unavailable")]:
            view.update(SimpleNamespace(stop_reason="running", total_evaluations=0, selection_cost=cost,
                                        is_final=False, get_recommendations=lambda: []))
            assert view.metric_values[1].get_text() == label
    finally:
        view.plt.close(view.figure)


def test_percentage_and_green_metrics_fit_fixed_canvas():
    from types import SimpleNamespace
    from agentopt.visualization.live_pareto import MINT

    plot = LiveParetoPlot(total_questions=200, total_combinations=100, warm_total=400, show_window=False)
    recommendations = [SimpleNamespace(model_name=str(i), combo={
        "planner": "Qwen3 Next 80B A3B", "solver": "GPT-5.6 Luna", "reviewer": "Claude Haiku 4.5"
    }, conservative_accuracy=.429+i*.02, conservative_cost_usd=.000851+i*.0002,
        observed_samples=8+i*4) for i in range(8)]
    snapshot = SimpleNamespace(stop_reason="", total_evaluations=424, selection_cost=1.279058,
                               is_final=False, get_recommendations=lambda: recommendations)
    plot.update(snapshot)
    assert plot.metric_values[0].get_text() == "2.12%"
    assert plot.evaluation_count.get_text() == "424 / 20,000"
    plot.figure.canvas.draw()
    renderer = plot.figure.canvas.get_renderer()
    panel_bounds = plot.recommendation_axis.get_window_extent(renderer)
    for artist in plot.recommendation_axis.texts:
        bounds = artist.get_tightbbox(renderer)
        if bounds is None:
            continue
        assert bounds.x0 >= panel_bounds.x0 and bounds.x1 <= panel_bounds.x1
        assert bounds.y0 >= panel_bounds.y0 and bounds.y1 <= panel_bounds.y1
    metrics = [t for t in plot.recommendation_axis.texts if t.get_color() == MINT]
    assert metrics and all("tested" in t.get_text() and "/ 1k" in t.get_text() for t in metrics)
    wheel = SimpleNamespace(inaxes=plot.recommendation_axis, button="down")
    first_card = next(t for t in plot.recommendation_axis.texts if t.get_text() == "1")
    original_y = first_card.get_position()[1]
    plot._on_scroll(wheel)
    first_card = next(t for t in plot.recommendation_axis.texts if t.get_text() == "1")
    assert first_card.get_position()[1] == pytest.approx(original_y + .09)
    for _ in range(35):
        plot._on_scroll(wheel)
    assert plot._legend_offset == plot._legend_scroll_limit
    low, high = plot.scroll_thumb.get_ydata()
    assert low == pytest.approx(0) and high < 1
    assert any("36/200 tested" in t.get_text() for t in plot.recommendation_axis.texts)
    recommendations[:] = recommendations[:2]
    plot.update(snapshot)
    plot._on_scroll(wheel)
    assert plot._legend_offset == 0
    assert plot.scroll_axis.get_visible()
    assert list(plot.scroll_thumb.get_ydata()) == [0, 1]
    assert {"1", "2"} <= {t.get_text() for t in plot.recommendation_axis.texts}
    recommendations[:] = [
        SimpleNamespace(model_name=str(i), combo={"planner": "Planner model", "solver": "Solver model"},
                        conservative_accuracy=.4+i*.05, conservative_cost_usd=.001+i*.0001,
                        observed_samples=8)
        for i in range(4)
    ]
    plot.update(snapshot)
    assert {"1", "2", "3", "4"} <= {t.get_text() for t in plot.recommendation_axis.texts}
    assert list(plot.scroll_thumb.get_ydata()) == [0, 1]
    snapshot.is_final = True
    snapshot.stop_reason = "user_stopped"
    plot.update(snapshot)
    assert plot.metric_values[0].get_text() == "2.12%"
    assert not plot.progress_axis.get_visible()


def test_complete_run_reaches_full_coverage():
    selector, tracker = make_selector(count=2)
    plot = LiveParetoPlot(total_questions=2, total_combinations=4, warm_total=8, show_window=False)
    result = plot.run(selector)
    assert result.stop_reason == "all_arms_completed"
    assert plot.metric_values[0].get_text() == "100.00%"
    assert plot.evaluation_count.get_text() == "8 / 8"
    assert plot.status_text.get_text() == "Finished"


def test_finish_before_first_evaluation_exports_empty_frontier(tmp_path):
    selector, tracker = make_selector(count=1, outcomes={"only": 0.0}, tokens={"only": 0})
    output = tmp_path / "empty.png"
    plot = LiveParetoPlot(total_questions=1, total_combinations=1, warm_total=1,
                          show_window=False, output=output)
    try:
        plot.finish_button._observers.process("clicked", None)
        result = plot.run(selector)

        assert result.stop_reason == "user_stopped"
        assert result.total_evaluations == len(tracker.records) == 0
        assert result.get_recommendations() == []
        assert plot.evaluation_count.get_text() == "0 / 1"
        assert [metric.get_text() for metric in plot.metric_values] == ["0.00%", "$0", "0"]
        assert plot.empty_title.get_visible() and plot.empty_title.get_text() == "No recommendation available"
        assert not plot.axis.get_visible() and not plot.progress_axis.get_visible()
        assert plot.status_text.get_text() == "Finished"
        assert output.read_bytes().startswith(b"\x89PNG")
    finally:
        plot.plt.close(plot.figure)


def test_single_zero_cost_zero_score_point_is_selectable():
    from matplotlib.backend_bases import MouseEvent

    selector, tracker = make_selector(count=1, outcomes={"only": 0.0}, tokens={"only": 0})
    plot = LiveParetoPlot(total_questions=1, total_combinations=1, warm_total=1, show_window=False)
    try:
        result = plot.run(selector)
        candidate, = result.get_recommendations()
        assert result.total_evaluations == len(tracker.records) == 1
        assert plot.evaluation_count.get_text() == "1 / 1"
        assert [metric.get_text() for metric in plot.metric_values] == ["100.00%", "$0", "1"]
        assert plot.axis.get_visible() and not plot.empty_title.get_visible()
        point, = plot.axis.collections[0].get_offsets()
        assert tuple(point) == pytest.approx((0, 0))

        left, right = plot.axis.get_xlim()
        assert -left / (right - left) == pytest.approx(.1)
        assert [tick.get_text() for tick in plot.axis.get_xticklabels()] == ["$0"]
        formatter = plot.axis.xaxis.get_major_formatter()
        assert [formatter(x) for x in (-.06, -.03, -0.0, 0, .000002)] == ["", "", "$0", "$0", "$2e-06"]

        canvas = plot.figure.canvas
        canvas.draw()
        x, y = plot.axis.transData.transform(point)
        for action in ("button_press_event", "button_release_event"):
            canvas.callbacks.process(action, MouseEvent(action, canvas, x, y, button=1))
        assert plot._selected_combination == candidate.model_name
        assert any("1/1 tested" in text.get_text() for text in plot.recommendation_axis.texts)
    finally:
        plot.plt.close(plot.figure)


@pytest.mark.parametrize("bounds,shown", [((0, 1), 0.0), ((-1, 1), -0.096), (None, -0.096)])
def test_partial_frontier_displays_feasible_score_and_small_positive_cost(bounds, shown, tmp_path):
    from types import SimpleNamespace

    rec = SimpleNamespace(model_name="solver", combo={"solver": "small"}, observed_samples=7,
                          accuracy_std=.096, conservative_accuracy=-.096, conservative_cost_usd=.000000203)
    snapshot = SimpleNamespace(stop_reason="question_budget", total_evaluations=19, selection_cost=0.0,
                               is_final=True, get_recommendations=lambda: [rec],
                               matrix=SimpleNamespace(configurations=range(3), question_ids=range(10)))
    view = LiveParetoPlot(total_questions=10, score_bounds=bounds, show_window=False, output=tmp_path / "frontier.png")
    try:
        view.update(snapshot)
        assert tuple(view.axis.collections[0].get_offsets()[0]) == pytest.approx((.000203, shown))
        assert view._chart_labels[0][0] == pytest.approx((.000203, shown))
        left, right = view.axis.get_xlim()
        assert (.000203 - left) / (right - left) == pytest.approx(.1)
        bottom, top = view.axis.get_ylim()
        assert bottom <= shown < top
        assert [tick.get_text() for tick in view.axis.get_xticklabels()] == ["$0.000203"]
        assert (tmp_path / "frontier.png").is_file()
        assert view.metric_values[0].get_text() == "63.33%"
        assert view.evaluation_count.get_text() == "19 / 30"
        assert " ".join(view.detail_text.get_text().split()) == (
            "The next batch would exceed the evaluation limit. Completed 19 of 30 evaluations (63.33%)."
        )
        assert view.axis.get_ylabel() == "Estimated quality"
        assert any(f"Estimated quality {shown:.3f}  ·  $0.000203 / 1k" in t.get_text()
                   for t in view.recommendation_axis.texts)
        assert view.metric_values[1].get_text() == "$0"
        assert ("Quality limited to" in view._chart_note.get_text()) == (shown == 0)
        assert rec.conservative_accuracy == -.096
    finally:
        view.plt.close(view.figure)


def test_groups_and_hits_follow_displayed_frontier_at_zero():
    from matplotlib.backend_bases import MouseEvent
    from types import SimpleNamespace

    recs = [SimpleNamespace(model_name=f"m{i}", combo={"solver": f"m{i}"}, observed_samples=1,
                            conservative_accuracy=-.01 * i, conservative_cost_usd=0) for i in range(5)]
    # A more expensive configuration also makes the mixed zero/positive axis exercise its normal locator.
    recs.append(SimpleNamespace(model_name="positive", combo={"solver": "positive"}, observed_samples=1,
                                conservative_accuracy=.6, conservative_cost_usd=.000002))
    snapshot = SimpleNamespace(stop_reason="running", total_evaluations=6, selection_cost=0.0,
                               is_final=False, get_recommendations=lambda: recs)
    view = LiveParetoPlot(total_questions=10, score_bounds=(0, 1), show_window=False)
    try:
        view.update(snapshot)
        canvas = view.figure.canvas
        canvas.draw()
        assert view.axis.get_xlim()[0] == 0 and min(view.axis.get_xticks()) >= 0
        group, = view._group_labels
        assert group == frozenset(r.model_name for r in recs[:5])
        x, y = view.axis.transData.transform((0, 0))
        for action in ("button_press_event", "button_release_event"):
            canvas.callbacks.process(action, MouseEvent(action, canvas, x, y, button=1))
        assert view._active_group == group
    finally:
        view.plt.close(view.figure)


@pytest.mark.parametrize("score", [0.0, 1.0])
def test_three_tied_numbers_remain_separate_at_chart_edge(score):
    from types import SimpleNamespace
    from matplotlib.backend_bases import MouseEvent

    recs = [SimpleNamespace(model_name=f"m{i}", combo={"solver": f"m{i}"}, observed_samples=10,
                            conservative_accuracy=score, conservative_cost_usd=0) for i in range(3)]
    snapshot = SimpleNamespace(stop_reason="completed", total_evaluations=30, selection_cost=0.0,
                               is_final=True, get_recommendations=lambda: recs)
    view = LiveParetoPlot(total_questions=10, score_bounds=(0, 1), show_window=False)
    try:
        view.update(snapshot)
        canvas = view.figure.canvas
        for size in [(11.8, 7.2), (8.2, 5.6)]:
            view.figure.set_size_inches(*size)
            view._layout_chart_labels()
            canvas.draw()
            assert len([line for line in view._chart_leaders if line.get_visible()]) == 1
            boxes = [label.get_window_extent() for _, label, _ in view._chart_labels]
            assert all(view.axis.bbox.contains(*b.min) and view.axis.bbox.contains(*b.max) for b in boxes)
            assert all(a.x1 + 2 < b.x0 for a, b in zip(boxes, boxes[1:]))
            for i, box in enumerate(boxes):
                x, y = box.get_points().mean(axis=0)
                for action in ("button_press_event", "button_release_event"):
                    canvas.callbacks.process(action, MouseEvent(action, canvas, x, y, button=1))
                assert view._selected_combination == recs[i].model_name
    finally:
        view.plt.close(view.figure)


def test_chart_number_reveals_matching_card_without_panning(monkeypatch):
    from types import SimpleNamespace
    from matplotlib.backend_bases import MouseEvent
    from matplotlib.backend_tools import Cursors

    plot = LiveParetoPlot(total_questions=200, total_combinations=8, show_window=False)
    recommendations = [SimpleNamespace(
        model_name=f"option {i}", combo={"planner": f"Model {i}", "solver": "Solver"},
        conservative_accuracy=.4 + i*.03, conservative_cost_usd=.001 + i*.0002,
        observed_samples=i+1) for i in range(8)]
    snapshot = SimpleNamespace(stop_reason="running", total_evaluations=80, selection_cost=.5,
                               is_final=False, get_recommendations=lambda: recommendations)
    plot.update(snapshot)
    plot.figure.canvas.draw()
    initial_limits = (plot.axis.get_xlim(), plot.axis.get_ylim())
    _, label, name = plot._chart_labels[-1]
    bounds = label.get_window_extent()
    x, y = (bounds.x0+bounds.x1)/2, (bounds.y0+bounds.y1)/2
    cursors = []
    monkeypatch.setattr(plot.figure.canvas, "set_cursor", cursors.append)
    point_x, point_y = plot.axis.transData.transform(plot._chart_labels[-1][0])
    for mouse_x, mouse_y, expected in ((point_x, point_y, Cursors.HAND),
                                        (0, 0, Cursors.POINTER), (x, y, Cursors.HAND)):
        event = MouseEvent("motion_notify_event", plot.figure.canvas, mouse_x, mouse_y)
        plot.figure.canvas.callbacks.process(event.name, event)
        assert cursors[-1] == expected
    for action in ("button_press_event", "button_release_event"):
        event = MouseEvent(action, plot.figure.canvas, x, y, button=1)
        plot.figure.canvas.callbacks.process(action, event)
    assert plot._selected_combination == name
    assert plot._legend_offset > 0
    assert plot._legend_offset == pytest.approx(plot._legend_scroll_limit)
    assert initial_limits == (plot.axis.get_xlim(), plot.axis.get_ylim())
    renderer = plot.figure.canvas.get_renderer()
    metric = next(t for t in plot.recommendation_axis.texts if "8/200 tested" in t.get_text())
    assert metric.get_tightbbox(renderer).height == metric.get_window_extent(renderer).height

    recommendations.pop()
    plot.update(snapshot)
    assert plot._selected_combination is None


def test_results_actions_follow_successful_export(tmp_path, monkeypatch):
    plot = LiveParetoPlot(total_questions=10, show_window=False)
    try:
        assert not plot.open_results_button.active
        results = tmp_path / "results.json"
        results.write_text("{}", encoding="utf-8")
        opened = []
        monkeypatch.setattr(plot, "_open_path", opened.append)
        plot.show_saved_results(results)
        assert not plot.finish_button.ax.get_visible()
        assert plot.open_results_button.ax.get_visible()
        plot.open_results_button._observers.process("clicked", None)
        plot.open_folder_button._observers.process("clicked", None)
        assert opened == [results, tmp_path]
        assert "Saved: results.json" in plot.detail_text.get_text()
    finally:
        plot.plt.close(plot.figure)


def test_ui_start_failure_leaves_other_tracker_hooks_owned_by_caller(tmp_path, monkeypatch):
    import httpx
    from agentopt.proxy import LLMTracker, interceptor
    monkeypatch.chdir(tmp_path)
    matplotlib.use("Agg", force=True)
    original = httpx.Client.send
    refs = interceptor._install_refcount, interceptor._subprocess_install_refcount
    with LLMTracker(cache=False, cache_dir=None):
        external = httpx.Client.send
        selector, tracker = make_selector(count=2)
        with pytest.raises(RuntimeError, match="interactive Matplotlib"):
            selector.select_best(show_ui=True)
        assert not tracker.started and httpx.Client.send is external
        assert (interceptor._install_refcount, interceptor._subprocess_install_refcount) == (refs[0]+1, refs[1]+1)
        assert selector.select_best().total_evaluations == len(tracker.records)
    assert httpx.Client.send is original
    assert (interceptor._install_refcount, interceptor._subprocess_install_refcount) == refs


def test_export_layout_is_independent_of_window_size(tmp_path):
    from types import SimpleNamespace
    from PIL import Image, ImageChops

    model = "customer-model-with-a-long-name"
    row = SimpleNamespace(model_name=model, combo={"solver": model}, observed_samples=1,
                          conservative_accuracy=.75, conservative_cost_usd=.001)
    snapshot = SimpleNamespace(total_evaluations=1, selection_cost=.001, is_final=True,
                               stop_reason="direction_eta_numerical_floor", get_recommendations=lambda: [row])
    plot = LiveParetoPlot(total_questions=1, show_window=False, output=tmp_path / "result.png")
    try:
        plot.update(snapshot)
        with Image.open(plot.output) as image:
            standard_image = image.convert("RGB")
        for size in ((8, 4.8), (0, 0)):
            plot.figure.set_size_inches(size, forward=False)
            plot.update(snapshot)
            assert tuple(plot.figure.get_size_inches()) == size
            with Image.open(plot.output) as image:
                assert ImageChops.difference(standard_image, image.convert("RGB")).getbbox() is None
    finally:
        plot.plt.close(plot.figure)


def test_reject_unknown_plot_extension_before_opening_window(tmp_path):
    import matplotlib.pyplot as plt
    figures = plt.get_fignums()
    try:
        with pytest.raises(ValueError, match="format"):
            LiveParetoPlot(total_questions=1, output=tmp_path / "chart.zzzz", show_window=False)
        assert plt.get_fignums() == figures
    finally:
        for fig in set(plt.get_fignums()) - set(figures):
            plt.close(fig)


def test_interrupted_png_export_preserves_previous_chart(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pathlib import Path
    path = tmp_path / "chart.png"
    plot = LiveParetoPlot(total_questions=1, output=path, show_window=False)
    snapshot = SimpleNamespace(total_evaluations=0, selection_cost=0., stop_reason="user_stopped",
                               is_final=True, get_recommendations=lambda: [])
    canvas = plot.figure.canvas
    size = tuple(plot.figure.get_size_inches())
    try:
        plot.update(snapshot)
        previous = path.read_bytes()
        def interrupted(filename, **kwargs):
            Path(filename).write_bytes(b"partial PNG")
            raise OSError("simulated disk full")
        with monkeypatch.context() as m:
            m.setattr(plot.figure, "savefig", interrupted)
            with pytest.raises(OSError, match="disk full"):
                plot.update(snapshot)
        assert path.read_bytes() == previous
        assert list(tmp_path.iterdir()) == [path]
        assert plot.figure.canvas is canvas and tuple(plot.figure.get_size_inches()) == size
        plot.update(snapshot)
        assert path.read_bytes().startswith(b"\x89PNG")
    finally:
        plot.plt.close(plot.figure)
