"""Local evaluation through both agent invocation paths, including checkpoint replay."""
import asyncio
import json
import sqlite3

import pytest

from agentopt import ModelSelector, SharingOptions
from agentopt.submission_format import validate
from tests.test_gittins import RecordingTracker


def local_selector(sharing, *, asynchronous=False, checkpoint=None, structured=False, **options):
    tracker = RecordingTracker()
    questions = ["Question α", "Question β", "Question γ"]

    class Agent:
        def __init__(self, models):
            self.model = models["solver"]

        def run(self, item):
            tracker.record(self.model, 12)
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
        pairs = [(item["datapoint_index"], item["question"], entry["config"]["solver"], entry["response"])
                 for item in doc["questions_and_responses"] for entry in item["responses"]]
        assert sorted(pairs) == sorted((i, q, m, f"{m} answered {q}")
                                       for i, q in enumerate(["Question α", "Question β", "Question γ"])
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
def test_live_sharing_choices(tmp_path, numbers, text, asynchronous):
    path = tmp_path / "run.sqlite3"
    selector, tracker = local_selector(SharingOptions(numbers, text), asynchronous=asynchronous, checkpoint=path)
    result = selector.select_best(parallel=asynchronous, max_concurrent=3, show_ui=False)
    assert len(tracker.records) == 6
    assert "Question " not in result.model_dump_json()
    check_submission(result.build_submission(name="Local QA"), numbers, text)
    with sqlite3.connect(path) as db:
        cells = [json.loads(payload) for (payload,) in db.execute("SELECT data FROM cells")]
    assert all(("shared_text" in cell) == text for cell in cells)


@pytest.mark.parametrize("initial,resume", [(True, True), (True, False), (False, True)])
def test_resume_respects_choices_for_old_and_new_cells(tmp_path, initial, resume):
    path = tmp_path / "run.sqlite3"
    selector, _ = local_selector(SharingOptions(True, initial), checkpoint=path)
    first = selector.select_best(parallel=False, on_update=lambda s: s.total_evaluations < 2)
    selector, tracker = local_selector(SharingOptions(True, resume), checkpoint=path)
    doc = selector.select_best(parallel=False).build_submission(name="Local QA")
    assert validate(doc) == []
    assert 0 < len(tracker.records) == 6 - first.total_evaluations < 6
    if resume:
        captured = {(r["datapoint_index"], a["config"]["solver"]) for r in doc["questions_and_responses"]
                    for a in r["responses"]}
        expected = {(i, model) for i in range(3) for model in ("cheap", "strong")}
        if not initial:
            expected -= {(d.datapoint_index, r.combo["solver"]) for r in first for d in r.datapoint_results}
        assert captured == expected
    else:
        assert "questions_and_responses" not in doc


def test_default_sharing_and_structured_field_selection(monkeypatch, tmp_path):
    import sys
    monkeypatch.setattr("agentopt.sharing_preferences.Path.home", lambda: tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "1,2")
    for options in [None, SharingOptions(question_text=lambda x: x["question"], response_text=lambda x: x["answer"])]:
        selector, _ = local_selector(options, structured=options is not None)
        result = selector.select_best()
        check_submission(result.build_submission(name="QA"), True, True)
