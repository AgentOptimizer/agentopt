"""User benchmark loading and a terminal stop through the real selection loop."""

import asyncio
import json
import signal
import socket
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
import httpx

import agentopt
from agentopt import benchmark_runner as runner, submission_outbox
from tests.test_gittins import RecordingTracker, make_selector


SCRIPT = Path(__file__).parents[1] / "examples" / "selection" / "benchmark_runner.py"


@pytest.mark.parametrize("entry", [[str(SCRIPT)], ["-m", "agentopt.benchmark_runner"]])
def test_runner_help_outside_checkout(entry, tmp_path):
    result = subprocess.run(
        [sys.executable, *entry, "--help"], cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    assert "--objective-mode" in result.stdout


def test_progress_displays_model_alias_verbatim(capsys):
    alias = "local + review"
    selector, _ = make_selector(mode="single", count=2, outcomes={alias: .9}, tokens={alias: 10})
    result = selector.select_best()
    runner.show_progress(result, total_questions=2)
    assert str({"solver": alias}) in capsys.readouterr().out


@pytest.mark.parametrize("contents,detail", [
    ("\n", "at least one example"),
    ('{"input": "question", "expected": "answer"}\ninvalid\n', ":2: invalid JSON"),
    ('{"input": "question", "expected": 3}\n', ":1: input and expected"),
    ('[]\n', ":1: input and expected"),
    ('{"input": " ", "expected": "answer"}\n', ":1: input and expected"),
])
def test_bad_dataset_reports_location_before_selection(tmp_path, contents, detail):
    source = tmp_path / "bad.jsonl"
    source.write_text(contents)
    with pytest.raises(ValueError, match=detail):
        runner.load_dataset(str(source))


@pytest.mark.parametrize("mode,stop_at,has_recommendation", [
    ("single", 2, False), ("single", 12, True), ("multi", 12, True),
])
def test_terminal_sigint_saves_real_partial_run(monkeypatch, tmp_path, capsys, mode, stop_at, has_recommendation):
    tracker = RecordingTracker()
    source = SCRIPT.with_name("benchmark_sample.jsonl")
    answers = dict(runner.load_dataset(source))
    assert len(answers) > 4  # The sample includes work beyond the default warm start.

    class FakeOpenAI:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, *, model, messages):
            tracker.record(model, 1000)
            answer = answers[messages[-1]["content"]]
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    original_factory = agentopt.ModelSelector
    constructed = []

    def tracked_factory(**kwargs):
        selector = original_factory(
            **kwargs, tracker=tracker,
            model_prices={name: {"input_price": 1, "output_price": 0} for name in ("first", "second")},
        )
        constructed.append(selector)
        return selector

    monkeypatch.setattr(agentopt, "ModelSelector", tracked_factory)
    original_display = runner.show_progress
    updates = []

    def display_and_interrupt(snapshot, **kwargs):
        original_display(snapshot, **kwargs)
        updates.append(snapshot)
        if snapshot.total_evaluations >= stop_at and not snapshot.is_final:
            signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(runner, "show_progress", display_and_interrupt)
    previous_handler = signal.getsignal(signal.SIGINT)
    output = tmp_path / "results.json"
    final = runner.main([
        "--dataset", str(source), "--models", "first", "second",
        "--objective-mode", mode, "--output", str(output), "--max-concurrent", "2", "--no-upload",
    ])
    saved = json.loads(output.read_text())
    assert final.is_final and saved["is_final"]
    assert final.stop_reason == saved["stop_reason"] == "user_stopped"
    assert stop_at <= final.total_evaluations < len(answers) * 2
    assert final.total_evaluations == len(tracker.records) == saved["total_evaluations"]
    assert final == constructed[0].latest_results == updates[-1]
    assert bool(saved["recommendations"]) == has_recommendation
    assert tracker.stopped
    assert signal.getsignal(signal.SIGINT) is previous_handler
    displayed = capsys.readouterr().out
    assert "No recommendation available yet." in displayed
    stop_message = "Stop requested. Waiting for the current batch to finish…"
    assert displayed.count(stop_message) == 1
    assert displayed.index(stop_message) < displayed.index("Status: Finished")
    assert "Status: Finished" in displayed
    assert "Reason: You requested a stop." in displayed
    if has_recommendation:
        assert "Current recommendation" in displayed
        for candidate in final.get_recommendations():
            assert f"score={candidate.conservative_accuracy:.4f}" in displayed
            assert f"cost=${candidate.conservative_cost_usd:.6f}" in displayed
            assert f"evaluated={candidate.observed_samples}/{len(answers)}" in displayed


@pytest.mark.parametrize("flags", [
    ["--method", "random_questions", "--max-search-cost-usd", "1"],
    ["--objective-mode", "multi", "--method", "ucb"],
    ["--method", "ucb", "--stop-on-recommendation"],
    ["--method", "bayesian", "--seed", "42"],
    ["--evaluation-fraction", "nan"],
])
def test_invalid_options_fail_before_loading_sdk_or_constructing_selector(monkeypatch, tmp_path, flags):
    constructed = []
    monkeypatch.setattr(agentopt, "ModelSelector", lambda **kwargs: constructed.append(kwargs))
    with pytest.raises(SystemExit) as error:
        runner.main(["--dataset", str(tmp_path / "missing.jsonl"), "--models", "first", *flags])
    assert error.value.code == 2
    assert constructed == []


@pytest.mark.parametrize("flags, expected_window", [([], True), (["--no-live-plot"], False)])
@pytest.mark.parametrize("mode", ["single", "multi"])
def test_runner_saves_live_view(monkeypatch, tmp_path, flags, expected_window, mode):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg", force=True)
    from agentopt.visualization import LiveParetoPlot
    monkeypatch.setattr("agentopt.visualization.live_pareto.local_desktop_available", lambda *, cli: cli)
    initialize = LiveParetoPlot.__init__
    windows = []
    def offscreen(plot, *, show_window, **kwargs):
        windows.append(show_window)
        initialize(plot, show_window=False, **kwargs)
    monkeypatch.setattr(LiveParetoPlot, "__init__", offscreen)

    tracker = RecordingTracker()
    source = SCRIPT.with_name("benchmark_sample.jsonl")
    answers = dict(runner.load_dataset(source))

    class FakeOpenAI:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, *, model, messages):
            tracker.record(model, 1000)
            answer = answers[messages[-1]["content"]]
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    factory = agentopt.ModelSelector
    monkeypatch.setattr(agentopt, "ModelSelector", lambda **kwargs: factory(
        **kwargs, tracker=tracker,
        model_prices={name: {"input_price": 1, "output_price": 0} for name in ("first", "second")},
    ))
    output = tmp_path / "results.json"
    figure = tmp_path / "frontier.png"
    result = runner.main([
        "--dataset", str(source), "--models", "first", "second",
        "--objective-mode", mode, "--plot-output", str(figure), "--no-upload", *flags,
        "--output", str(output),
    ])

    assert result.is_final
    assert json.loads(output.read_text())["total_evaluations"] == result.total_evaluations
    assert windows == [expected_window]
    assert figure.read_bytes().startswith(b"\x89PNG")
    assert len(tracker.records) == result.total_evaluations


def test_stop_handler_restored_if_selection_fails(tmp_path):
    class BrokenSelector:
        def select_best(self, **kwargs):
            raise RuntimeError("provider error")

    previous_handler = signal.getsignal(signal.SIGINT)
    with pytest.raises(runner.BenchmarkRunError, match="benchmark failed"):
        runner.run_selection(BrokenSelector(), max_concurrent=1, output=tmp_path / "result.json")
    assert signal.getsignal(signal.SIGINT) is previous_handler


@pytest.mark.parametrize("status,detail", [
    (0, "No API key is configured"), (401, "Authentication failed"), (403, "Access denied"),
    (429, "rate limit or quota"),
])
def test_provider_failures_are_reported_without_raw_response(monkeypatch, tmp_path, capsys, status, detail):
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(status, request=request)
    error_class = {0: openai.OpenAIError, 401: openai.AuthenticationError, 403: openai.PermissionDeniedError,
                   429: openai.RateLimitError}[status]
    error = (error_class("The api_key client option must be set") if status == 0 else
             error_class("private-provider-response", response=response, body={}))
    tracker = RecordingTracker()

    class FailingAgent:
        def __init__(self, models):
            if status == 0:
                raise error
            self.model = models["answer"]

        def run(self, question):
            raise error

    monkeypatch.setattr(runner, "AnswerAgent", FailingAgent)
    original = agentopt.ModelSelector
    monkeypatch.setattr(agentopt, "ModelSelector", lambda **kwargs: original(
        **kwargs, tracker=tracker,
        model_prices={"first": {"input_price": 1, "output_price": 0}},
    ))
    output = tmp_path / "results.json"
    output.write_text("previous complete result")
    with pytest.raises(SystemExit) as failure:
        runner.main(["--dataset", str(SCRIPT.with_name("benchmark_sample.jsonl")),
                     "--models", "first", "--output", str(output)])
    assert failure.value.code == 1
    terminal = capsys.readouterr()
    assert "Status: Failed" in terminal.err and detail in terminal.err
    assert "No evaluation results were saved" in terminal.err
    assert "private-provider-response" not in terminal.out + terminal.err
    assert "Traceback" not in terminal.err
    assert output.read_text() == "previous complete result"
    assert not output.with_name("results.partial.json").exists()
    assert tracker.stopped


@pytest.mark.parametrize("mode,fail_at,scoring", [
    ("single", 3, False), ("single", 9, False),
    ("multi", 9, False), ("single", 3, True),
])
def test_failure_saves_last_snapshot_and_preserves_complete_output(monkeypatch, tmp_path, capsys, mode, fail_at, scoring):
    tracker = RecordingTracker()
    calls = 0
    answers = dict(runner.load_dataset(SCRIPT.with_name("benchmark_sample.jsonl")))

    class FailingAgent:
        def __init__(self, models):
            self.model = models["answer"]

        def run(self, question):
            nonlocal calls
            calls += 1
            tracker.record(self.model, 1000)
            if calls >= fail_at and not scoring:
                raise RuntimeError("private-agent-input")
            return answers[question]

    original_score = runner.eval_fn
    def failing_score(expected, actual):
        if calls >= fail_at:
            raise ValueError("private-reference-answer")
        return original_score(expected, actual)

    monkeypatch.setattr(runner, "AnswerAgent", FailingAgent)
    if scoring:
        monkeypatch.setattr(runner, "eval_fn", failing_score)
    original = agentopt.ModelSelector
    selectors = []
    def factory(**kwargs):
        selector = original(**kwargs, tracker=tracker,
                            model_prices={name: {"input_price": 1, "output_price": 0}
                                          for name in ("first", "second")})
        selectors.append(selector)
        return selector
    monkeypatch.setattr(agentopt, "ModelSelector", factory)
    output = tmp_path / "results.json"
    output.write_text("previous complete result")
    with pytest.raises(SystemExit) as failure:
        runner.main(["--dataset", str(SCRIPT.with_name("benchmark_sample.jsonl")),
                     "--models", "first", "second", "--objective-mode", mode,
                     "--max-concurrent", "1", "--no-upload", "--share-text", "--output", str(output)])
    assert failure.value.code == 1
    terminal = capsys.readouterr()
    partial = json.loads(output.with_name("results.partial.json").read_text())
    assert partial["is_partial"] and partial["is_final"]
    assert partial["stop_reason"] == "evaluation_failed"
    archived, = tmp_path.glob("submission.failed-*.json")
    doc = json.loads(archived.read_bytes())
    answers = [a for q in doc["questions_and_responses"] for a in q["responses"]]
    assert answers and all(a["workflow_trace"][-1]["event"] == "evaluation_failed" for a in answers)
    assert all((a["response"] is not None) == scoring for a in answers)
    assert "numerical_results" not in doc
    latest = selectors[0].latest_results
    assert partial["total_evaluations"] == latest.total_evaluations
    assert partial["results"] == latest.model_dump(mode="json")["results"]
    assert bool(partial["recommendations"]) == (fail_at == 9)
    assert "Saved partial results" in terminal.err
    assert "charges may be missing" in terminal.err
    assert ("Scoring failed" if scoring else "benchmark failed") in terminal.err
    assert "Status: Finished" not in terminal.out
    assert "private-agent-input" not in terminal.out + terminal.err
    assert "private-reference-answer" not in terminal.out + terminal.err
    assert output.read_text() == "previous complete result"
    assert tracker.stopped


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 2, "not a score"])
def test_invalid_scores_are_classified_as_scoring_errors(value):
    state = runner.FailureState()
    with pytest.raises(runner.BenchmarkRunError, match="Scoring failed"):
        state.wrap_scorer(lambda expected, actual: value)("reference", "answer")
    assert state.stop_event.is_set()


def test_partial_save_error_does_not_claim_results_were_saved(monkeypatch, tmp_path, capsys):
    from agentopt.model_selection.base import SelectionResults, ModelResult
    snapshot = SelectionResults(results=[ModelResult(model_name="answer=first", accuracy=1,
                                latency_seconds=1, attribute="combination")])
    def failed_save(*args):
        raise OSError("disk full")
    monkeypatch.setattr(runner, "save_json", failed_save)
    runner.report_failure("Scoring failed.", output=tmp_path / "results.json", snapshot=snapshot)
    output = capsys.readouterr().err
    assert "Partial results could not be saved" in output
    assert "Saved partial results" not in output


@pytest.mark.parametrize("method", ["random_configurations", "ucb"])
def test_skipped_scoring_errors_still_fail_terminal_run(monkeypatch, tmp_path, capsys, method):
    tracker = RecordingTracker()
    class Agent:
        def __init__(self, models):
            self.model = models["answer"]
        def run(self, question):
            tracker.record(self.model, 1000)
            return "answer"
    def score(expected, actual):
        raise ValueError("private-reference")
    monkeypatch.setattr(runner, "AnswerAgent", Agent)
    monkeypatch.setattr(runner, "eval_fn", score)
    original = agentopt.ModelSelector
    monkeypatch.setattr(agentopt, "ModelSelector", lambda **kwargs: original(
        **kwargs, tracker=tracker,
        model_prices={"first": {"input_price": 1, "output_price": 0}},
    ))
    output = tmp_path / "results.json"
    with pytest.raises(SystemExit) as failure:
        runner.main(["--dataset", str(SCRIPT.with_name("benchmark_sample.jsonl")),
                     "--models", "first", "--method", method, "--output", str(output)])
    assert failure.value.code == 1
    terminal = capsys.readouterr()
    assert "Scoring failed" in terminal.err
    assert "Status: Finished" not in terminal.out
    assert not output.exists()
    assert tracker.stopped


def test_normal_save_failure_preserves_existing_output_and_reports_partial(monkeypatch, tmp_path, capsys):
    from agentopt.model_selection.base import SelectionResults, ModelResult
    final = SelectionResults(results=[ModelResult(model_name="answer=first", accuracy=1,
                             latency_seconds=1, attribute="combination")], is_final=True)
    class Selector:
        latest_results = final
        def select_best(self, **kwargs):
            return final
    output = tmp_path / "results.json"
    output.write_text("previous complete result")
    real_save = runner.save_json
    def denied_complete(path, payload):
        if Path(path) == output:
            raise PermissionError("write denied")
        real_save(path, payload)
    monkeypatch.setattr(runner, "save_json", denied_complete)
    with pytest.raises(runner.BenchmarkRunError, match="required file"):
        runner.run_selection(Selector(), max_concurrent=1, output=output)
    assert output.read_text() == "previous complete result"
    assert output.with_name("results.partial.json").exists()
    terminal = capsys.readouterr()
    assert "Saved partial results" in terminal.err
    assert f"Saved results to {output}" not in terminal.out


def test_atomic_result_write_keeps_existing_file_if_serialization_fails(tmp_path):
    output = tmp_path / "results.json"
    output.write_text("previous complete result")
    with pytest.raises(ValueError):
        runner.save_json(output, {"invalid": float("nan")})
    assert output.read_text() == "previous complete result"
    assert not list(tmp_path.glob("*.tmp"))


def test_cli_text_only_resume_without_text_skips_file_and_upload(tmp_path, mock_upstream, monkeypatch, caplog):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    monkeypatch.setenv("OPENAI_BASE_URL", mock_upstream.base_url + "/v1")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(runner, "enqueue_submission", lambda *a, **kw: pytest.fail("Unexpected upload"))
    monkeypatch.setattr(runner, "resume_pending", lambda: None)
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "one.jsonl"
    dataset.write_text(json.dumps({"input": "Capital of France?", "expected": "Paris"}))
    args = ["--dataset", str(dataset), "--models", "gpt-4o-mini", "--output", str(tmp_path / "result.json")]
    runner.main([*args, "--no-upload"])
    resumed = runner.main([*args, "--submission-port", "8765", "--confirm-sharing", "--share-text"])
    assert resumed.total_evaluations == mock_upstream.request_count == 1
    assert "Captured text for 0 of 1 completed cells" in caplog.text
    assert not (tmp_path / "submission.json").exists()


def test_sdk_guide_records_each_cell_once_on_reopen(tmp_path, mock_upstream, monkeypatch):
    import sqlite3
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    monkeypatch.setenv("OPENAI_BASE_URL", mock_upstream.base_url + "/v1")
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "one.jsonl"
    dataset.write_text(json.dumps({"input": "Capital of France?", "expected": "Paris"}))
    args = ["--dataset", str(dataset), "--models", "gpt-4o-mini", "gpt-4.1-nano",
            "--output", str(tmp_path / "result.json"), "--no-upload"]
    first = runner.main(args)
    assert first.total_evaluations == mock_upstream.request_count == 2
    assert first.selection_cost > 0
    with sqlite3.connect(tmp_path / "result.json.checkpoint.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM cells").fetchone() == (2,)
    resumed = runner.main(args)
    assert resumed.selection_cost == first.selection_cost
    assert resumed.total_evaluations == mock_upstream.request_count == 2


@pytest.fixture
def submission_receiver(tmp_path):
    from aiohttp.test_utils import TestServer
    from agentopt.submission_api import create_app

    db = tmp_path / "submissions.db"
    loop = asyncio.new_event_loop()
    server = TestServer(create_app(db))
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(loop.run_forever)
        try:
            asyncio.run_coroutine_threadsafe(server.start_server(), loop).result(timeout=10)
            yield db, server.port
        finally:
            asyncio.run_coroutine_threadsafe(server.close(), loop).result(timeout=10)
            loop.call_soon_threadsafe(loop.stop)
    loop.close()


@pytest.mark.parametrize("use_default", [True, False])
def test_team_upload_retries_saved_file_after_lost_receipt(tmp_path, mock_upstream, submission_receiver,
                                                           monkeypatch, capsys, use_default):
    database, port = submission_receiver
    monkeypatch.setattr(submission_outbox, "_launch", lambda path: None)
    monkeypatch.delenv("AGENTOPT_SUBMISSION_URL")
    team_url = ("https://agentopt-submissions.agentopt-lab.workers.dev/v1/submissions"
                if use_default else "https://team.example/v1/submissions")
    local_receiver = f"http://127.0.0.1:{port}/v1/submissions"
    post = httpx.post
    responses = []

    def forward_to_receiver(url, **kwargs):
        assert url == team_url
        response = post(local_receiver, **kwargs)
        responses.append(response.status_code)
        if len(responses) == 1:
            # The receiver committed the submission, but the caller never got the receipt.
            raise httpx.ReadTimeout("Simulated lost receipt", request=response.request)
        return response

    monkeypatch.setattr(httpx, "post", forward_to_receiver)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    monkeypatch.setenv("OPENAI_BASE_URL", mock_upstream.base_url + "/v1")
    monkeypatch.setattr("agentopt.sharing_preferences.Path.home", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "qa.jsonl"
    dataset.write_text('{"input":"Capital of France?","expected":"Paris"}\n')
    runner.main(["--dataset", str(dataset), "--models", "gpt-4o-mini", "--output", "results.json",
                 "--no-checkpoint", "--confirm-sharing", "--share-numerical-results", "--share-text",
                 *([] if use_default else ["--submission-url", team_url, "--experiment-name", "Pilot run"])])
    output = capsys.readouterr().out
    assert "Queued background upload" in output
    expected_name = "qa" if use_default else "Pilot run"
    assert f"Dataset: {expected_name}\n" in output and team_url in output
    assert not responses
    submission_outbox.drain(submission_outbox._database())
    submission = json.loads((tmp_path / "submission.json").read_text(encoding="utf-8"))
    sid = submission["submission_id"]
    assert submission["benchmark"]["name"] == expected_name
    assert responses == [201, 200]
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("SELECT submission_id FROM submissions").fetchall() == [(sid,)]
        assert db.execute("SELECT submission_id FROM submission_text").fetchall() == [(sid,)]


@pytest.mark.parametrize("answer,flags,numbers,text,delivery", [
    (("y", "y"), [], True, True, "stored"),
    (("y", "n"), [], True, False, "stored"),
    (("n", "y"), [], False, True, "stored"),
    (("n", "n"), [], False, False, "off"),
    (None, ["--confirm-sharing", "--share-numerical-results", "--share-text"], True, True, "stored"),
    (None, ["--confirm-sharing", "--share-text"], False, True, "stored"),
    (None, ["--no-share-numerical-results", "--no-share-text"], False, False, "off"),
    (None, ["--confirm-sharing", "--share-numerical-results"], True, False, "stored"),
    ((), ["--no-upload"], False, False, "off"),
    ((), ["--no-upload", "--share-numerical-results", "--share-text", "--submission-output", "custom.json"], True, True, "off"),
    (("y", "y"), [], True, True, "offline"),
])
def test_cli_sharing_writes_only_selected_sections(tmp_path, monkeypatch, capsys, answer, flags, numbers, text,
                                                  delivery, submission_receiver, request):
    db, port = submission_receiver
    monkeypatch.setattr(submission_outbox, "_launch", lambda path: None)
    monkeypatch.chdir(tmp_path)
    if delivery == "offline":
        # Reserve an unused local port without starting a listener.
        unavailable = socket.socket()
        request.addfinalizer(unavailable.close)
        unavailable.bind(("127.0.0.1", 0))
        port = unavailable.getsockname()[1]
    elif delivery == "off":
        monkeypatch.setattr(runner, "enqueue_submission", lambda *a, **kw: pytest.fail("Unexpected upload"))
    tracker = RecordingTracker()
    monkeypatch.setattr("agentopt.sharing_preferences.Path.home", lambda: tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: answer is not None)
    replies = iter(answer or ())
    prompts = []

    def confirm(prompt):
        prompts.append(prompt)
        assert not tracker.started and not tracker.records
        return next(replies)

    monkeypatch.setattr("builtins.input", confirm)
    source, output = tmp_path / "qa.jsonl", tmp_path / "results.json"
    share = tmp_path / ("custom.json" if "--submission-output" in flags else "submission.json")
    source.write_text('{"input":"input marker","expected":"reference marker"}\n')
    factory = agentopt.ModelSelector
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace())
    monkeypatch.setattr(agentopt, "ModelSelector", lambda **kw: factory(**kw, tracker=tracker,
                        model_prices={"local": {"input_price": 1, "output_price": 0}}))

    class LocalAgent:
        def __init__(self, models):
            self.model = models["answer"]

        def run(self, item):
            tracker.record(self.model, 5)
            return "answer marker"

    monkeypatch.setattr(runner, "AnswerAgent", LocalAgent)
    args = ["--dataset", str(source), "--output", str(output), "--models", "local",
            "--submission-port", str(port), "--no-checkpoint", *flags]
    runner.main(args)
    displayed = capsys.readouterr()
    if answer:
        assert len(prompts) == 2 and all("[y/n]" in prompt for prompt in prompts)
        assert "frontier" in prompts[0] and "Privately" in prompts[1]
    else:
        assert prompts == []
    assert list((tmp_path / "traces").rglob("*.jsonl"))
    if delivery == "off":
        assert not submission_outbox._database().exists()
    assert "Each evaluation runs" in displayed.out
    assert ("Queued background upload" in displayed.out) == (delivery != "off")
    if delivery != "off":
        assert displayed.out.index("Queued background upload") < displayed.out.index("Status: Finished")
    if delivery == "stored":
        submission_outbox.drain(submission_outbox._database())
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute("SELECT result_json FROM submissions").fetchall()
        texts = conn.execute("SELECT records_json FROM submission_text").fetchall()
    assert len(rows) == int(delivery == "stored")
    assert len(texts) == int(delivery == "stored" and text)
    assert "input marker" not in output.read_text() and "answer marker" not in output.read_text()
    assert share.exists() == (numbers or text)
    if share.exists():
        payload = share.read_text(encoding="utf-8")
        doc = json.loads(payload)
        assert doc["consent"] == {"numerical_results": numbers, "questions_and_responses": text}
        assert ("numerical_results" in doc) == numbers
        assert ("input marker" in payload) == ("answer marker" in payload) == text
        assert "reference marker" not in payload
        if rows:
            stored = json.loads(rows[0][0])
            if texts:
                stored["questions_and_responses"] = json.loads(texts[0][0])
            assert stored == doc
    if delivery == "stored" or answer == ("n", "n"):
        monkeypatch.setattr("builtins.input", lambda _: pytest.fail("Asked again for an unchanged choice"))
        runner.main(args)
        if delivery == "stored":
            submission_outbox.drain(submission_outbox._database())
        with closing(sqlite3.connect(db)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM submissions").fetchone()[0] == 2 * int(numbers or text)
            assert conn.execute("SELECT COUNT(*) FROM submission_text").fetchone()[0] == 2 * int(text)
        if numbers or text:
            assert json.loads(share.read_text())["consent"] == doc["consent"]


@pytest.mark.parametrize("flags", [[], ["--confirm-sharing"]])
def test_ci_missing_choices_stops_before_evaluation(tmp_path, monkeypatch, capsys, mock_upstream, flags):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(agentopt, "ModelSelector", lambda **kw: pytest.fail("created a selection task"))
    monkeypatch.setattr(runner, "resume_pending", lambda: pytest.fail("woke the outbox"))
    monkeypatch.setenv("OPENAI_BASE_URL", mock_upstream.base_url + "/v1")
    source = tmp_path / "dataset.jsonl"
    source.write_text('{"input":"q","expected":"a"}\n')
    with pytest.raises(SystemExit) as error:
        runner.main(["--dataset", str(source), "--models", "local", "--submission-port", "8765",
                     "--output", str(tmp_path / "results.json"), *flags])
    assert error.value.code == 2
    message = capsys.readouterr().err
    for option in ("--confirm-sharing --share-numerical-results --no-share-text",
                   "--confirm-sharing --share-numerical-results --share-text", "--no-upload"):
        assert option in message and option in runner.make_parser().format_help()
    assert "A sharing choice is required" in message
    assert mock_upstream.request_count == 0 and list(tmp_path.iterdir()) == [source]
