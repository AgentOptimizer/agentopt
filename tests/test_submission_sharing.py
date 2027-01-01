"""Local evaluation through both agent invocation paths, including checkpoint replay."""
import asyncio
import json
import sqlite3

import pytest

from agentopt import ModelSelector, SharingChoiceRequired, SharingOptions, record_trace_event
from agentopt.submission_format import validate
from tests.test_gittins import RecordingTracker


def local_selector(sharing, *, asynchronous=False, checkpoint=None, structured=False, **options):
    tracker = RecordingTracker()
    questions = ["Question 伪", "Question 尾", "Question 纬"]

    class Agent:
        def __init__(self, models):
            self.model = models["solver"]

        def run(self, item):
            question = item["question"] if structured else item
            record_trace_event({"event": "fallback", "question": question, "reason": "retry"})
            for role in ("selector", "decomposer", "refiner"):
                tracker.record(self.model, 4)
                tracker.records[-1].request_body = {"messages": [{"role": "user", "content": question}]}
                tracker.records[-1].agent_id = role
                tracker.records[-1].response_body = {"choices": [{"message": {"content": f"{role} for {self.model}"}}]}
            question = item["question"] if structured else item
            answer = f"{self.model} answered {question}"
            return {"answer": answer, "private": "internal context"} if structured else answer

    class AsyncAgent(Agent):
        async def run(self, item):
            await asyncio.sleep(0.005 if item == questions[0] else 0)
            return super().run(item)

    inputs = [{"question": q, "private": "internal prompt"} for q in questions] if structured else questions
    return ModelSelector(
        agent=AsyncAgent if asynchronous else Agent, models={"solver": ["cheap", "strong"]},
        eval_fn=lambda expected, actual: float(expected == actual),
        dataset=[(item, "withheld reference") for item in inputs],
        tracker=tracker, model_prices={m: {"input_price": 1, "output_price": 2} for m in ["cheap", "strong"]},
        sharing=sharing, **options, batch_size=2, checkpoint_path=checkpoint, checkpoint_id="local-sharing-test",
    ), tracker


def check_submission(doc, numbers, text):
    if not numbers and not text:
        assert doc is None
        return
    encoded = json.dumps(doc, ensure_ascii=False)
    assert validate(doc) == []
    assert "withheld reference" not in encoded and "internal " not in encoded
    assert doc["consent"] == {"numerical_results": numbers, "questions_and_responses": text}
    assert ("matrix" in doc) == ("numerical_results" in doc) == numbers
    assert ("selection_cost_usd" in doc["run"]) == numbers
    assert ("selection_wall_time_seconds" in doc["run"]) == numbers
    assert ('"score"' in encoded) == numbers
    assert ("questions_and_responses" in doc) == text
    assert ("Question " in encoded) == text
    if numbers:
        assert sum(len(row["datapoints"]) for row in doc["numerical_results"]) == 6
    if text:
        for item in doc["questions_and_responses"]:
            for entry in item["responses"]:
                model = entry["config"]["solver"]
                assert entry["workflow_trace"] == [{"event": "fallback", "question": item["question"], "reason": "retry"}]
                assert entry["transcript"] == [
                    {"role": role, "model": model, "output": f"{role} for {model}",
                     "input": {"messages": [{"role": "user", "content": item["question"]}]}}
                    for role in ("selector", "decomposer", "refiner")
                ]
        pairs = [(item["datapoint_index"], item["question"], entry["config"]["solver"], entry["response"])
                 for item in doc["questions_and_responses"] for entry in item["responses"]]
        assert sorted(pairs) == sorted((i, q, m, f"{m} answered {q}")
                                       for i, q in enumerate(["Question 伪", "Question 尾", "Question 纬"])
                                       for m in ("cheap", "strong"))


def test_selector_dataset_names():
    from types import SimpleNamespace

    class NamedDataset(list):
        info = SimpleNamespace(dataset_name="HotpotQA")

    def name(dataset, **options):
        return ModelSelector(agent=object, models={"solver": ["a", "b"]}, dataset=dataset,
                             eval_fn=lambda expected, actual: 1, method="random",
                             upload=False, **options)._benchmark_name

    rows = [("question", "answer")]
    dataset = NamedDataset(rows)
    assert name(rows) == "Custom dataset"
    assert name(dataset) == "HotpotQA"
    dataset.name = "hotpotqa_dev"
    assert name(dataset) == "hotpotqa_dev"
    assert name(dataset, benchmark_name="QA pilot") == "QA pilot"
    dataset.name = "/private/datasets/hotpotqa_dev.jsonl"
    assert name(dataset) == "hotpotqa_dev"


@pytest.mark.parametrize("numbers,text", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_live_sharing_choices(tmp_path, monkeypatch, numbers, text, asynchronous):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    path = tmp_path / "run.sqlite3"
    selector, tracker = local_selector(SharingOptions(numbers, text), asynchronous=asynchronous, checkpoint=path)
    result = selector.select_best(parallel=asynchronous, max_concurrent=3, show_ui=False)
    assert len(tracker.records) == 18
    assert "Question " not in result.model_dump_json()
    check_submission(result.build_submission(name="Local QA"), numbers, text)
    with sqlite3.connect(path) as db:
        cells = [json.loads(payload) for (payload,) in db.execute("SELECT data FROM cells")]
    logs = list((tmp_path / ".agentopt/runs").rglob("*.jsonl"))
    assert len(logs) == result.total_evaluations == 6
    for log in logs:
        events = [json.loads(line) for line in log.read_bytes().splitlines()]
        assert [e["event"] for e in events] == [
            "evaluation_started", "fallback", "evaluation_answer", "evaluation_scored", "tracked_model_calls"]
        start, fallback, answer, scored, tracked = events
        assert start["question"] == fallback["question"]
        assert scored["score"] == 0 and answer["response"].endswith(start["question"])
        assert [s["role"] for s in tracked["calls"]] == ["selector", "decomposer", "refiner"]
        assert all(s["input"]["messages"][0]["content"] == start["question"] and s["output"] for s in tracked["calls"])
    assert all(("workflow_trace" in cell) == text for cell in cells)
    assert all(("shared_text" in cell) == text and ("transcript" in cell) == text for cell in cells)


def test_private_uninstrumented_agent_keeps_its_log_and_failed_calls(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    user_log = tmp_path / "my-agent.log"
    tracker = RecordingTracker()

    class Agent:
        def __init__(self, models):
            self.model = models["solver"]

        def run(self, question):
            with user_log.open("a", encoding="utf-8") as f:
                f.write("my own format\n")
            tracker.record(self.model, 2)
            tracker.records[-1].output_text = "intermediate reply"
            if question == "fail":
                raise ValueError("workflow stopped")
            return "final reply"

    selector = ModelSelector(agent=Agent, models={"solver": ["cheap"]}, dataset=[("ok", ""), ("fail", "")],
                             eval_fn=lambda *_: 1.0, tracker=tracker, method="random_configurations",
                             model_prices={"cheap": {"input_price": 1, "output_price": 0}},
                             sharing=SharingOptions(False, False), upload=False)
    with pytest.raises(RuntimeError, match="Evaluation failed"):
        selector.select_best(parallel=False, show_ui=False)
    logs = [[json.loads(line) for line in p.read_bytes().splitlines()]
            for p in (tmp_path / ".agentopt/runs").rglob("*.jsonl")]
    assert logs and user_log.read_text().splitlines() == ["my own format"] * len(logs)
    assert all(events[-1]["calls"][0]["output"] == "intermediate reply" for events in logs)
    assert any(any(e["event"] == "evaluation_failed" for e in events) for events in logs)
    assert any(any(e.get("response") == "final reply" for e in events) for events in logs)
    assert not (tmp_path / ".agentopt/submissions").exists()


@pytest.mark.parametrize("initial,resume", [(True, True), (True, False), (False, True)])
def test_resume_respects_choices_for_old_and_new_cells(tmp_path, initial, resume):
    path = tmp_path / "run.sqlite3"
    selector, _ = local_selector(SharingOptions(True, initial), checkpoint=path)
    first = selector.select_best(parallel=False, on_update=lambda s: s.total_evaluations < 2)
    selector, tracker = local_selector(SharingOptions(True, resume), checkpoint=path)
    doc = selector.select_best(parallel=False).build_submission(name="Local QA")
    assert validate(doc) == []
    assert 0 < len(tracker.records) == 3 * (6 - first.total_evaluations) < 18
    if resume:
        captured = {(r["datapoint_index"], a["config"]["solver"]) for r in doc["questions_and_responses"]
                    for a in r["responses"]}
        expected = {(i, model) for i in range(3) for model in ("cheap", "strong")}
        if not initial:
            expected -= {(d.datapoint_index, r.combo["solver"]) for r in first for d in r.datapoint_results}
        assert captured == expected
    else:
        assert "questions_and_responses" not in doc


@pytest.mark.parametrize("mode", ["custom-question", "custom-response", "from-custom", "legacy", "unknown"])
def test_restored_text_requires_matching_builtin_policy(tmp_path, monkeypatch, mode):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    path = tmp_path / "run.sqlite3"
    default = SharingOptions(True, True)
    custom = SharingOptions(True, True, question_text=lambda _: "private selector result")
    initial = custom if mode == "from-custom" else default
    resume = {"custom-question": custom,
              "custom-response": SharingOptions(True, True, response_text=lambda _: "masked")}.get(mode, default)
    selector, _ = local_selector(initial, checkpoint=path, upload=False)
    first = selector.select_best(parallel=False, show_ui=False)
    assert first.build_submission(name="Local QA")["questions_and_responses"]
    with sqlite3.connect(path) as db:
        for rowid, data in db.execute("SELECT rowid, data FROM cells").fetchall():
            item = json.loads(data)
            if initial is custom:
                assert not {"shared_text", "transcript", "workflow_trace", "text_policy"} & item.keys()
                assert "private selector result" not in data
            elif mode in ("legacy", "unknown"):
                assert item.pop("text_policy") and item["shared_text"] and item["transcript"]
                if mode == "unknown":
                    item["text_policy"] = "unrecognized-version"
                db.execute("UPDATE cells SET data=? WHERE rowid=?", (json.dumps(item), rowid))
    selector, tracker = local_selector(resume, checkpoint=path, upload=False)
    result = selector.select_best(parallel=False, show_ui=False)
    assert not tracker.records and result.total_evaluations == first.total_evaluations == 6
    assert result.selection_cost == first.selection_cost
    doc = result.build_submission(name="Local QA")
    assert not validate(doc) and doc["questions_and_responses"] == []
    assert all(dp._shared_text is None and not dp._workflow_trace and not dp._transcript
               for row in result for dp in row.datapoint_results)


def test_mutable_extractors_after_interruption_only_share_new_cells(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    path = tmp_path / "run.sqlite3"
    fields = ["private", "private"]
    options = SharingOptions(True, True, question_text=lambda item: item[fields[0]],
                             response_text=lambda item: item[fields[1]])
    selector, _ = local_selector(options, checkpoint=path, structured=True, upload=False)
    first = selector.select_best(parallel=False, show_ui=False, on_update=lambda s: s.total_evaluations < 2)
    assert "internal prompt" in json.dumps(first.build_submission(name="Local QA"))
    fields[:] = ["question", "answer"]
    selector, tracker = local_selector(options, checkpoint=path, structured=True, upload=False)
    result = selector.select_best(parallel=False, show_ui=False)
    assert 0 < len(tracker.records) == 3 * (6 - first.total_evaluations) < 18
    doc = result.build_submission(name="Local QA")
    assert not validate(doc) and "internal " not in json.dumps(doc)
    restored = {(d.datapoint_index, row.combo["solver"]) for row in first for d in row.datapoint_results}
    shared = {(q["datapoint_index"], r["config"]["solver"]) for q in doc["questions_and_responses"]
              for r in q["responses"]}
    assert shared == {(i, model) for i in range(3) for model in ("cheap", "strong")} - restored


def test_partial_batch_preserves_only_current_custom_text_and_failed_attempts(tmp_path):
    from agentopt import ModelHarnessPair, current_evaluation
    from agentopt.workflow_trace import existing_output_directory

    calls = []

    class Agent:
        def __init__(self, models):
            pass

        def run(self, question):
            calls.append(question)
            current_evaluation().report_usage("call", model="m", cost_usd=.025)
            if len(calls) == 4:
                raise TimeoutError("lost after dispatch")
            return "answer"

    selector = ModelSelector(agent=Agent, models={"solver": [ModelHarnessPair("m", "local")]},
                             dataset=[(str(i), "ok") for i in range(4)], eval_fn=lambda *_: 1,
                             checkpoint_path=tmp_path / "partial.db", checkpoint_id="partial", batch_size=2,
                             max_search_cost_usd=.5, upload=False, tracker=RecordingTracker(),
                             sharing=SharingOptions(True, True, response_text=lambda _: "selected answer"))
    with existing_output_directory(tmp_path):
        first = selector.select_best(show_ui=False, parallel=False)
        resumed = selector.select_best(show_ui=False, parallel=False)
    assert len(calls) == 4 and first.total_evaluations == resumed.total_evaluations == 3
    assert first.selection_cost == resumed.selection_cost == pytest.approx(.1)
    doc = first.build_submission(name="Local QA")
    assert doc["run"]["selection_cost_usd"] is None
    answers = [entry["response"] for q in doc["questions_and_responses"] for entry in q["responses"]]
    assert answers.count("selected answer") == 3 and answers.count(None) == 1
    assert resumed.build_submission(name="Local QA")["questions_and_responses"] == []


def test_text_only_resume_without_replayable_cells_queues_nothing(tmp_path, monkeypatch, caplog):
    from agentopt import submission_outbox
    from agentopt.workflow_trace import existing_output_directory

    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setenv("AGENTOPT_SUBMISSION_URL", "https://test.invalid/submit")
    monkeypatch.setattr(submission_outbox, "_launch", lambda _: None)
    selector, tracker = local_selector(SharingOptions(False, True, response_text=lambda _: "selected"),
                                       checkpoint=tmp_path / "local.db", upload=True)
    with existing_output_directory(tmp_path):
        selector.select_best(show_ui=False, parallel=False)
        before = {p.name: p.read_bytes() for p in (tmp_path / ".agentopt/submissions").glob("*.json")}
        assert len(before) == 1 and len(tracker.records) == 18
        result = selector.select_best(show_ui=False, parallel=False)
    assert result.build_submission(name="Local QA") is None and len(tracker.records) == 18
    assert "Captured text for 0 of 6 completed cells" in caplog.text
    assert {p.name: p.read_bytes() for p in (tmp_path / ".agentopt/submissions").glob("*.json")} == before
    with sqlite3.connect(submission_outbox._database()) as db:
        assert db.execute("SELECT COUNT(*) FROM pending").fetchone() == (1,)


def test_default_sharing_and_structured_field_selection(monkeypatch, tmp_path):
    monkeypatch.setattr("agentopt.sharing_preferences.Path.home", lambda: tmp_path)
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    monkeypatch.setenv("AGENTOPT_SUBMISSION_URL", "https://test.invalid/submit")
    monkeypatch.setattr("agentopt.submission_outbox._launch", lambda _: None)
    for options in [None, SharingOptions(True, True, question_text=lambda x: x["question"], response_text=lambda x: x["answer"])]:
        selector, _ = local_selector(options, structured=options is not None)
        result = selector.select_best()
        check_submission(result.build_submission(name="QA"), True, True)

def test_retry_keeps_failed_attempt_separate_from_scored_answer(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    tracker = RecordingTracker()
    attempts = []

    class Agent:
        def __init__(self, models):
            self.model = models["solver"]

        def run(self, question):
            tracker.record(self.model, 2)
            attempts.append(question)
            if question == "retry" and attempts.count(question) == 1:
                tracker.records[-1].output_text = "first attempt"
                raise ValueError("SQL failed")
            tracker.records[-1].output_text = "second or successful attempt"
            return "answer"

    selector = ModelSelector(agent=Agent, models={"solver": ["cheap"]}, dataset=[("retry", ""), ("ok", "")],
                             method="ucb", eval_fn=lambda *_: 0, tracker=tracker,
                             model_prices={"cheap": {"input_price": 1, "output_price": 0}},
                             sharing=SharingOptions(True, True), upload=False)
    doc = selector.select_best(parallel=True, max_concurrent=2).build_submission(name="retry")
    assert validate(doc) == [] and doc["run"]["evaluated_cells"] == 2
    q, = [q for q in doc["questions_and_responses"] if q["question"] == "retry"]
    answers = q["responses"]
    assert len(answers) == 2 and q["datapoint_index"] == 0
    assert {a["response"] for a in answers} == {None, "answer"}
    for entry in answers:
        step, = entry["transcript"]
        assert step["role"] == "solver"
        if entry["response"] is None:
            assert step["output"] == "first attempt"
            assert entry["workflow_trace"][-1]["event"] == "evaluation_failed"
        else:
            assert step["output"] == "second or successful attempt"


def test_streamed_transcript_uses_visible_text_in_order():
    from agentopt.proxy.output_text import streamed_text
    frames = [
        {"choices": [{"delta": {"reasoning_content": "private"}}]},
        {"choices": [{"delta": {"content": "SELECT "}}]},
        {"choices": [{"delta": {"content": "1"}}]},
        {"usage": {"completion_tokens": 2}},
    ]
    wire = b"\n\n".join(b"data: " + json.dumps(f).encode() for f in frames)
    assert streamed_text(wire + b"\n\ndata: [DONE]") == "SELECT 1"


def test_sdk_requires_consent_before_model_checkpoint_or_outbox(tmp_path, monkeypatch):
    from agentopt import submission_outbox

    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: False)
    monkeypatch.setenv("AGENTOPT_SUBMISSION_URL", "https://test.invalid/submit")
    monkeypatch.setattr(submission_outbox, "resume_pending", lambda: pytest.fail("woke the outbox"))
    checkpoint = tmp_path / "checkpoint.sqlite3"
    selector, tracker = local_selector(None, checkpoint=checkpoint)
    monkeypatch.chdir(tmp_path)
    for show_ui in (False, True):
        with pytest.raises(SharingChoiceRequired):
            selector.select_best(show_ui=show_ui)
    assert not tracker.started and not tracker.records and not list(tmp_path.iterdir())

    monkeypatch.setenv("AGENTOPT_SUBMISSION_URL", "invalid")
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("prompted for local evaluation"))
    selector, tracker = local_selector(None, checkpoint=checkpoint, upload=False)
    result = selector.select_best(show_ui=False)
    assert result.is_final and tracker.records and checkpoint.is_file()
    assert list((tmp_path / ".agentopt/runs").rglob("*.jsonl"))
    assert result.build_submission(name="local") is None and not submission_outbox._database().exists()
