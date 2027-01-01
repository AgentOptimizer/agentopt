import copy
import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from agentopt import ModelHarnessPair, ModelSelector, SharingOptions, current_evaluation
from agentopt.submission_api import _initialize, _receive
from agentopt.submission_client import SubmissionUploadError, upload_submission
from agentopt.submission_explorer import read_explorer_runs
from agentopt.submission_format import validate
from agentopt.submission_outbox import _snapshot_digest
from tests.test_gittins import RecordingTracker


def harness_selector(numbers, text, **options):
    class Agent:
        def __init__(self, combo):
            self.pair = combo["solver"]

        def run(self, question):
            current_evaluation().report_usage("one", model=self.pair.model, cost_usd=.01)
            return "private answer"

    pairs = [ModelHarnessPair("glm-5.3", "opencode", v, c)
             for v, c in [("1.19.4", "default"), ("2.2.7", "default"), ("2.2.7", "fast")]]
    return ModelSelector(method="random", agent=Agent, models={"planner": ["p"], "solver": pairs},
                         eval_fn=lambda *_: 1, dataset=[("private question", None)],
                         sharing=SharingOptions(numbers, text), tracker=RecordingTracker(), **options)


def run(numbers=True, text=True):
    selector = harness_selector(numbers, text, upload=False)
    return selector.select_best(show_ui=False).build_submission(name="offline")


@pytest.mark.parametrize("numbers,text", [(True, True), (False, True), (True, False), (False, False)])
def test_consents(numbers, text):
    doc = run(numbers, text)
    if not numbers and not text:
        assert doc is None
        return
    assert doc["schema_version"] == "1.2" and validate(doc) == []
    assert ("matrix" in doc) == numbers
    assert ("private" in json.dumps(doc)) == text
    if text:
        responses = doc["questions_and_responses"][0]["responses"]
        assert len(responses) == 3
        for r in responses:
            assert r["transcript"][0]["role"] == "solver"
            assert r["harnesses"] == {"solver": "opencode"}
            assert r["config"] == {"planner": "p", "solver": "glm-5.3"}
    if numbers:
        for row in doc["numerical_results"]:
            assert "input_tokens" not in row and "output_tokens" not in row["datapoints"][0]
            assert row["cost_usd_per_sample"] == .01
    else:
        assert "cost_usd" not in json.dumps(doc)


def test_validation_and_receiver(tmp_path, monkeypatch):
    doc = run()
    for field, value in [("harnesses", {}), ("harness_versions", {"other": "1"}),
                         ("harness_config_ids", {"solver": " "}), ("harnesses", {"solver": "different"})]:
        bad = copy.deepcopy(doc)
        bad["numerical_results"][0][field] = value
        assert validate(bad)
        assert _snapshot_digest(doc) != _snapshot_digest(bad)
    bad = copy.deepcopy(doc)
    bad["numerical_results"][1] = bad["numerical_results"][0]
    assert any("duplicate configuration" in e for e in validate(bad))
    for old in ("1.0", "1.1"):
        assert validate({**doc, "schema_version": old})

    database = tmp_path / "receiver.db"
    _initialize(database)
    status, receipt = _receive(database, json.dumps(doc).encode())
    assert status == 201 and receipt["schema_version"] == "1.2"
    feed, = read_explorer_runs(database)
    assert len(feed["configs"]) == 3
    assert feed["configuration_axis"] == doc["matrix"]["configurations"]
    assert "private" not in json.dumps(feed)

    def old_receiver(*args, **kwargs):
        return httpx.Response(201, json={"submission_id": doc["submission_id"], "status": "stored"})

    monkeypatch.setattr(httpx, "post", old_receiver)
    with pytest.raises(SubmissionUploadError, match="1.2") as exc:
        upload_submission(doc, port=8765)
    assert not exc.value.retryable


def test_incomparable_snapshots_same_model(tmp_path):
    source = run(True, False)
    database = tmp_path / "receiver.db"
    _initialize(database)
    for row in source["numerical_results"]:
        doc = {**source, "submission_id": str(uuid4()), "numerical_results": [row],
               "run": {**source["run"], "evaluated_cells": 1, "results_kind": "estimate"}}
        assert _receive(database, json.dumps(doc).encode())[0] == 201
    assert len(read_explorer_runs(database)) == 3


def test_split_archive_preserves_private_identity(monkeypatch):
    from agentopt import trace_archive
    doc = run()
    for entry in doc["questions_and_responses"][0]["responses"]:
        entry["workflow_trace"] = [{"event": "attempt", "message": "x" * 1600} for _ in range(4)]
    monkeypatch.setattr(trace_archive, "MAX_UPLOAD_BYTES", 5500)
    parts = trace_archive.archive_documents(doc)
    assert len(parts) > 1
    for part in parts:
        assert part["schema_version"] == "1.2" and validate(part) == []
        for response in part["questions_and_responses"][0]["responses"]:
            assert response["harness_versions"]["solver"] in ("1.19.4", "2.2.7")


def test_schema_matches_public_harness_ids():
    jsonschema = pytest.importorskip("jsonschema")
    schema = Path(__file__).parents[1] / "schemas" / "submission.schema.json"
    validator = jsonschema.Draft202012Validator(json.loads(schema.read_text(encoding="utf8")))
    doc = run()
    assert validate(doc) == [] and validator.is_valid(doc)
    # Keep the row and its matrix identity in sync so the invalid characters
    # are the only reason to reject the document.
    for field in ("harness_versions", "harness_config_ids"):
        invalid = copy.deepcopy(doc)
        for row in (invalid["numerical_results"][0], invalid["matrix"]["configurations"][0],
                    invalid["questions_and_responses"][0]["responses"][0]):
            row[field]["solver"] = "fast?debug"
        assert any(f"invalid {field}" in error for error in validate(invalid))
        assert not validator.is_valid(invalid)


def detailed_submission(numbers=True, text=False, paired=True):
    from agentopt import LLMTracker

    def reply(request):
        body = json.loads(request.content)
        details = {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 4}
        if body["model"] == "helper":
            details = {"prompt_tokens": 10, "completion_tokens": 8,
                       "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 2},
                       "completion_tokens_details": {"reasoning_tokens": 3, "audio_tokens": 1}}
        return httpx.Response(200, json={"model": body["model"], "usage": details, "opaque": "hidden"})

    class Agent:
        def __init__(self, models):
            pass

        def run(self, question):
            with httpx.Client(transport=httpx.MockTransport(reply)) as client:
                for model in ("main", "helper", "main"):
                    client.post("https://fixture.invalid/v1/messages", json={"model": model})
            return "private answer"

    choice = ModelHarnessPair("main", "test", "v1") if paired else "main"
    prices = {k: {"input_price": 1, "output_price": 2} for k in ("main", "helper")}
    selector = ModelSelector(agent=Agent, models={"solver": [choice]}, eval_fn=lambda *_: 1,
                             dataset=[("private question", None)], tracker=LLMTracker(cache=False),
                             model_prices=prices, sharing=SharingOptions(numbers, text),
                             upload=False, checkpoint_path=None)
    return selector.select_best(show_ui=False).build_submission(name="local test")


@pytest.mark.parametrize("paired", [True, False])
def test_token_breakdown_numerical_consent_and_limits(paired, monkeypatch):
    jsonschema = pytest.importorskip("jsonschema")
    schema = Path(__file__).parents[1] / "schemas" / "submission.schema.json"
    validator = jsonschema.Draft202012Validator(json.loads(schema.read_text(encoding="utf8")))
    doc = detailed_submission(paired=paired)
    assert doc["schema_version"] == "1.3" and not validate(doc) and validator.is_valid(doc)
    point = doc["numerical_results"][0]["datapoints"][0]
    assert point["input_tokens"] == {"main": 30, "helper": 10}
    assert point["token_details"] == {"main": {"cache_read": 10},
                                      "helper": {"cache_read": 0, "input_audio": 2,
                                                 "output_audio": 1, "reasoning": 3}}
    assert not any(key in json.dumps(doc) for key in ("private", "hidden", "request_body", "transcript"))
    for version in ("1.0", "1.1", "1.2"):
        old = {**doc, "schema_version": version}
        assert validate(old) and not validator.is_valid(old)
    for bad in ({"cache_read": -1}, {"reasoning": True}, {"extra": 1}, {}, {"cache_write": 1.5}):
        corrupt = copy.deepcopy(doc)
        corrupt["numerical_results"][0]["datapoints"][0]["token_details"]["main"] = bad
        assert validate(corrupt) and not validator.is_valid(corrupt)
    for bad in ({"other": {"cache_read": 2}}, {"main": {"cache_read": 31}},
                {"helper": {"reasoning": 9}}, {"main": {"cache_write": 1, "cache_write_5m": 2}}):
        corrupt = copy.deepcopy(doc)
        corrupt["numerical_results"][0]["datapoints"][0]["token_details"] = bad
        assert validate(corrupt)
    private = detailed_submission(False, True, paired)
    assert not validate(private) and validator.is_valid(private)
    assert "token_details" not in json.dumps(private) and "numerical_results" not in private

    def stale(*args, **kwargs):
        return httpx.Response(201, json={"submission_id": doc["submission_id"],
                                         "status": "stored", "schema_version": "1.2"})

    monkeypatch.setattr(httpx, "post", stale)
    with pytest.raises(SubmissionUploadError, match="1.3") as exc:
        upload_submission(doc, port=8765)
    assert not exc.value.retryable


def test_token_breakdown_stays_on_manifest(monkeypatch):
    from agentopt import trace_archive
    doc = detailed_submission(text=True)
    doc["questions_and_responses"][0]["responses"][0]["workflow_trace"] = [
        {"event": "attempt", "message": "x" * 1800} for _ in range(6)]
    monkeypatch.setattr(trace_archive, "MAX_UPLOAD_BYTES", 5300)
    *parts, manifest = trace_archive.archive_documents(doc)
    assert parts and manifest["schema_version"] == "1.3" and not validate(manifest)
    assert "token_details" in json.dumps(manifest)
    for part in parts:
        assert part["schema_version"] == "1.2" and not validate(part)
        assert "token_details" not in json.dumps(part)


def test_manifest_checks_private_content_even_with_expected_part_ids(tmp_path, monkeypatch):
    from agentopt import trace_archive

    database = tmp_path / "receiver.db"
    _initialize(database)
    source = detailed_submission(text=True)
    source["questions_and_responses"][0]["responses"][0]["workflow_trace"] = [
        {"event": "attempt", "message": "x" * 1800} for _ in range(6)]
    monkeypatch.setattr(trace_archive, "MAX_UPLOAD_BYTES", 5300)
    mutations = [
        lambda part, q, r: part.update(run_id=str(uuid4())),
        lambda part, q, r: part["benchmark"].update(name="another benchmark"),
        lambda part, q, r: part["consent"].update(notice_version="another notice"),
        lambda part, q, r: q.update(question="another question"),
        lambda part, q, r: q.update(reference_answer="another reference"),
        lambda part, q, r: r.update(response="another answer"),
        lambda part, q, r: r["harness_versions"].update(solver="v99"),
        lambda part, q, r: r.update(transcript=[], workflow_trace=[]),
        None,
    ]
    for mutate in mutations:
        doc = copy.deepcopy(source)
        doc["submission_id"] = str(uuid4())
        *parts, manifest = trace_archive.archive_documents(doc)
        assert len(parts) > 1
        if mutate:
            # Simulate independent HTTP documents, even where the in-memory
            # splitter shares an immutable benchmark or harness mapping.
            parts[0] = copy.deepcopy(parts[0])
            q = parts[0]["questions_and_responses"][0]
            mutate(parts[0], q, q["responses"][0])
        for part in reversed(parts):
            assert _receive(database, trace_archive.encode_document(part))[0] == 201
        status, response = _receive(database, trace_archive.encode_document(manifest))
        assert status == (422 if mutate else 201)
        assert "private question" not in json.dumps(response) and "another answer" not in json.dumps(response)


def test_partial_timeout_charge_survives_resume_without_claiming_exact_total(tmp_path, monkeypatch):
    import sqlite3
    from agentopt import LLMTracker

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    requests = []

    def respond(request):
        requests.append(request)
        if len(requests) == 1:
            raise httpx.ReadTimeout("Lost receipt", request=request)
        return httpx.Response(200, json={"model": "main", "usage": {
            "prompt_tokens": 10, "completion_tokens": 4, "completion_tokens_details": {"reasoning_tokens": 2}}})

    class Agent:
        def __init__(self, models):
            pass

        def run(self, question):
            with httpx.Client(transport=httpx.MockTransport(respond)) as client:
                for _ in range(2):
                    try:
                        client.post("http://127.0.0.1/v1/chat/completions", json={"model": "main"})
                        return "answer"
                    except httpx.ReadTimeout:
                        continue
            raise AssertionError("No receipt after retry")

    for _ in range(2):
        selector = ModelSelector(method="gittins", agent=Agent, models={"solver": [ModelHarnessPair("main", "test")]},
                                 eval_fn=lambda *_: 1, dataset=[("q1", None), ("q2", None)],
                                 tracker=LLMTracker(cache=False), sharing=SharingOptions(True, False), upload=False,
                                 max_search_cost_usd=.01, model_prices={"main": {"input_price": 1, "output_price": 2}},
                                 checkpoint_path=tmp_path / "partial.db", checkpoint_id="partial-timeout")
        result = selector.select_best(parallel=False, show_ui=False)
        local = json.loads(result.model_dump_json())
        assert len(requests) == 2 and local["unmeasured_failed_attempts"] == 1
        assert local["selection_cost"] == pytest.approx(18 / 1e6)
        doc = result.build_submission(name="Partial timeout")
        assert doc["schema_version"] == "1.3" and doc["run"]["selection_cost_usd"] is None
        assert doc["numerical_results"][0]["datapoints"][0]["token_details"]["main"]["reasoning"] == 2

    database = tmp_path / "receiver.db"
    _initialize(database)
    assert _receive(database, json.dumps(doc).encode())[0] == 201
    with sqlite3.connect(database) as db:
        saved, = db.execute("SELECT result_json FROM submissions").fetchone()
        assert json.loads(saved)["run"]["selection_cost_usd"] is None


def test_receiver_reconciles_numerical_receipts(tmp_path):
    database = tmp_path / "local.db"
    _initialize(database)
    doc = detailed_submission()
    for field, value in (("input_tokens", {"main": 99}), ("output_tokens", {"helper": 8}),
                         ("cost_usd_per_sample", 1), ("latency_seconds", 1000)):
        corrupt = copy.deepcopy(doc)
        corrupt["numerical_results"][0][field] = value
        assert _receive(database, json.dumps(corrupt).encode())[0] == 422
    assert _receive(database, json.dumps(doc).encode())[0] == 201
    assert _receive(database, json.dumps(doc).encode())[0] == 200
