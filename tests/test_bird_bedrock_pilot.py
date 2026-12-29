"""Offline acceptance with the optional BIRD SQLite snapshot and MAC-SQL checkout."""
import asyncio
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
from threading import Lock

import pytest

from agentopt import SharingOptions
from agentopt.submission_api import create_app
from agentopt.submission_format import validate
from agentopt.submission_outbox import enqueue_submission
from agentopt.submission_projection import explorer_run


class FixtureBedrock:
    def __init__(self, pilot):
        from botocore.session import Session
        self.input_shape = Session().get_service_model("bedrock-runtime").operation_model("Converse").input_shape
        self.ids = pilot.IDS
        self.selector_models = {pilot.IDS[m] for m in pilot.MODELS["selector"]}
        self.calls = []
        self._lock = Lock()

    def converse(self, *, modelId, messages, inferenceConfig, system=None):
        from botocore.validate import validate_parameters
        payload = dict(modelId=modelId, messages=messages, inferenceConfig=inferenceConfig)
        if system:
            payload["system"] = system
        validate_parameters(payload, self.input_shape)
        assert modelId in self.ids.values() and inferenceConfig["maxTokens"] > 0
        assert all(m["role"] in ("user", "assistant") and m["content"][0]["text"] for m in messages)
        with self._lock:
            self.calls.append(modelId)
            number = len(self.calls)
        if "ACCEPT" in str(messages):
            reply = "ACCEPT\nThe SQL executes."
        elif modelId in self.selector_models:
            reply = '{"income":"keep_all"}'
        else:
            reply = "```sql\nSELECT 1\n```"
        response = {"usage": {"inputTokens": 40, "outputTokens": 15}, "stopReason": "end_turn",
                    "output": {"message": {"content": [{"text": reply}]}}}
        response["ResponseMetadata"] = {"RequestId": f"fixture-{number}"}
        if number != 2:
            response["metrics"] = {"latencyMs": 1000 * number}
        return response


def test_scoring_hint_leaves_other_references_unchanged(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "selection"))
    import bird_bedrock_pilot as pilot

    reference = SimpleNamespace(db_id="california_schools", sql="WITH cohort AS (SELECT random()) SELECT * FROM cohort")
    assert pilot._scoring_reference(reference) is reference


def test_bedrock_budget_survives_restart_and_missing_response(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "selection"))
    import bird_bedrock_pilot as pilot

    path = tmp_path / "charges.sqlite3"
    budget = pilot.CallBudget(path, .005)
    messages = [{"role": "user", "content": "Test"}]
    first = budget.reserve(pilot.LUNA, messages, 100)
    budget.settle(first, pilot.LUNA, 50, 20)
    # One request may have reached Bedrock when a process loses its response.
    pilot.CallBudget(path, .005).reserve(pilot.LUNA, messages, 100)
    with pytest.raises(RuntimeError, match="budget cannot cover"):
        pilot.CallBudget(path, .005).reserve(pilot.LUNA, messages, 100)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT nanodollars FROM charges ORDER BY id").fetchall() == [
            (37400,), (3736480,)]


async def deliver_locally(documents, directory):
    from aiohttp.test_utils import TestClient, TestServer

    database = directory / "receiver.sqlite3"
    async with TestClient(TestServer(create_app(database))) as receiver:
        port = receiver.server.port
        for doc in documents:
            enqueue_submission(doc, port=port)
        for _ in range(240):
            response = await receiver.get("/v1/explorer/runs")
            feed = (await response.json())["benchmarks"]
            with closing(sqlite3.connect(database)) as db:
                stored = db.execute("SELECT COUNT(*) FROM submissions").fetchone()[0]
            if len(feed) == 1 and feed[0]["evaluated_cells"] == 12 and stored == 2:
                assert feed[0]["total_cells"] == 24 and feed[0]["frontier"]
                assert feed[0]["submission_id"] == documents[-1]["submission_id"]
                return
            await asyncio.sleep(.1)
        pytest.fail("The detached uploader did not deliver the partial and completed snapshots")


def test_real_workflow_stop_resume_and_reuse(tmp_path, monkeypatch):
    names = ("BIRD_WORKFLOW_ROOT", "BIRD_DATA_DIR", "BIRD_METADATA")
    if any(not os.getenv(n) for n in names):
        pytest.skip("requires a local BIRD snapshot and the three-role workflow")
    import matplotlib
    matplotlib.use("Agg")
    from agentopt.visualization.live_pareto import LiveParetoPlot
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "selection"))
    import bird_bedrock_pilot as pilot

    for k in ("USERPROFILE", "HOME"):
        monkeypatch.setenv(k, str(tmp_path))
    paths = [Path(os.environ[n]) for n in names]
    rows, tools, version = pilot.prepare(*paths, pilot.QUESTION_IDS, pilot.IDS, "offline-fixture")
    # Exercise the default concurrent selector with the original 30 s limit.
    assert tools.limits.timeout_seconds == 30
    original_sql = rows["40"][1].sql
    client = FixtureBedrock(pilot)
    archive = pilot.Observations(tmp_path / "observations.sqlite3")
    documents = []
    def capture(doc, *, endpoint):
        assert endpoint == pilot.PILOT_SUBMISSION_URL and not validate(doc)
        documents.append(doc)

    prompts = []
    def answer(prompt):
        prompts.append(prompt)
        return "y"
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: True)
    monkeypatch.setattr("builtins.input", answer)
    from agentopt.sharing_preferences import choose_sharing
    choice = choose_sharing(endpoint=pilot.PILOT_SUBMISSION_URL, benchmark_name=pilot.NAME)
    assert choice == SharingOptions(True, True)
    assert len(prompts) == 2 and "score" in prompts[0] and "questions" in prompts[1]
    def run(dataset, output, ui=False, callback=None):
        return pilot.select(dataset, tools, version, client, pilot.IDS, archive, output, choice, budget_usd=20,
                            show_ui=ui, on_update=callback, send=capture)

    view = LiveParetoPlot(total_questions=6, objective_mode="multi", warm_total=8, show_window=False)
    def stop(snapshot):
        if snapshot.total_evaluations and not view.finish_requested:
            view.toggle_pause(None)
            assert view.paused
            view.toggle_pause(None)
            assert not view.paused
            view.finish_search(None)
    output = tmp_path / "first"
    first = run(rows, output, view, stop)
    view.plt.close(view.figure)
    assert first.stop_reason == "user_stopped" and 0 < first.total_evaluations < 12
    assert run(rows, output).total_evaluations == 12
    assert rows["40"][1].sql == original_sql
    completed_calls = len(client.calls)
    assert set(client.calls) == set(pilot.IDS.values())
    assert run(rows, output).total_evaluations == 12 and len(client.calls) == completed_calls
    assert documents[0]["run_id"] == documents[1]["run_id"] and documents[1] == documents[2]
    assert documents[1]["matrix"]["question_ids"] == list(rows)
    assert documents[1]["questions_and_responses"] and explorer_run(documents[1])["frontier"]
    def cells():
        with closing(sqlite3.connect(archive.path)) as db:
            return [json.loads(r[0]) for r in db.execute("SELECT record FROM cells")]
    original = cells()
    assert len(original) == 12 and sum(len(r["calls"]) for r in original) == completed_calls
    assert all(r["question_id"] in rows and r["db_id"] and r["configuration"] and "sql" in r for r in original)
    with closing(sqlite3.connect(archive.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM bedrock_calls").fetchone()[0] == completed_calls
        for record in original:
            history = db.execute("""SELECT request_id, server_latency_ms FROM bedrock_calls
                                 WHERE workflow=? AND question_id=? AND configuration=? AND attempt_id=?
                                 ORDER BY call_index""", (version, record["question_id"],
                                 json.dumps(record["configuration"], sort_keys=True), record["attempt_id"])).fetchall()
            assert history == [(c["request_id"], c["server_latency_ms"]) for c in record["calls"]]
            numbers = [int(rid.removeprefix("fixture-")) for rid, _ in history]
            expected = None if 2 in numbers else sum(numbers)
            assert record["cumulative_llm_server_seconds"] == expected
    document = documents[1]
    assert sum(len(item["responses"]) for item in document["questions_and_responses"]) == 12
    for item in document["questions_and_responses"]:
        for answer in item["responses"]:
            qid = document["matrix"]["question_ids"][item["datapoint_index"]]
            saved = next(row for row in original if row["question_id"] == qid
                         and row["configuration"] == answer["config"])
            events = answer["workflow_trace"]
            assert events == saved["workflow_trace"]
            assert events[0]["event"] == "workflow_started" and events[-1]["event"] == "score"
            assert any(e["event"] == "execution" and "feedback" in e for e in events)
            replies = {e["call_id"]: e["response"] for e in events if e["event"] == "call_completed"}
            for event in (e for e in events if e["event"] == "call_started"):
                assert event["messages"] and replies[event["call_id"]]
    assert document["matrix"]["latency_metric"] == "agent_runtime_with_cache_adjustment_seconds"
    assert "server_latency_ms" not in json.dumps(document)
    assert "cumulative_llm_server_seconds" not in json.dumps(document)
    for config in document["numerical_results"]:
        for dp in config["datapoints"]:
            qid = document["matrix"]["question_ids"][dp["index"]]
            record = next(r for r in original if r["question_id"] == qid and r["configuration"] == config["config"])
            assert dp["latency_seconds"] >= record["workflow_seconds"]
            assert dp["latency_seconds"] != record["cumulative_llm_server_seconds"]
    asyncio.run(deliver_locally(documents[:3], tmp_path))

    # Change the question axis, retaining the same workflow and physical ledger.
    expanded, _, same_version = pilot.prepare(*paths, (*pilot.QUESTION_IDS, "55"), pilot.IDS, "offline-fixture")
    assert same_version == version and len(expanded) == 7
    run(expanded, tmp_path / "expanded")
    combined = cells()
    assert len(combined) < 24
    assert sum(len(r["calls"]) for r in combined) == len(client.calls)
    print(f"Stopped at {first.total_evaluations}; resumed to 12; reused {24-len(combined)} cells in expanded search")

    # Go past the former four adaptive cells, then check that a near-empty budget
    # still produces an uploadable partial snapshot at a batch boundary.
    longer = pilot.select(rows, tools, version, client, pilot.IDS, archive, output, choice,
                          cap=20, budget_usd=20, show_ui=False, send=capture)
    assert longer.total_evaluations == 20
    before = len(client.calls)
    limited = pilot.select(rows, tools, version, client, pilot.IDS, archive, tmp_path / "low-budget", choice,
                           cap=20, budget_usd=.005, show_ui=False, send=capture)
    assert limited.stop_reason == "search_cost_budget" and 0 < limited.total_evaluations < 20
    assert len(client.calls) == before
    assert documents[-1]["run"]["evaluated_cells"] == limited.total_evaluations

    # A fresh private run still records the real workflow's complete native events locally.
    private_archive = pilot.Observations(tmp_path / "private-cells.sqlite3")
    files_before = set((tmp_path / "local-only/traces").rglob("*.jsonl"))
    pilot.select(dict(list(rows.items())[:1]), tools, version, client, pilot.IDS,
                 private_archive, tmp_path / "local-only", SharingOptions(False, False),
                 models={r: m[:1] for r, m in pilot.MODELS.items()}, batch_size=1, cap=1,
                 show_ui=False, send=lambda *a, **kw: pytest.fail("unexpected upload"))
    with closing(sqlite3.connect(private_archive.path)) as db:
        private_record = json.loads(db.execute("SELECT record FROM cells").fetchone()[0])
    log, = set((tmp_path / "local-only/traces").rglob("*.jsonl")) - files_before
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    assert events[1:-3] == private_record["workflow_trace"]
    assert any(e["event"] == "execution" and "feedback" in e for e in events)
    assert all(call["output"] for call in private_record["calls"])
    assert not list((tmp_path / "local-only").glob("submission-*.json"))


@pytest.mark.parametrize("flags,expected", [
    ([], None),
    (["--confirm-sharing"], None),
    (["--confirm-sharing", "--share-numerical-results"], SharingOptions(True, False)),
    (["--no-upload", "--share-text"], SharingOptions(False, True)),
])
def test_pilot_checks_consent_before_bedrock_and_uses_its_own_sender(tmp_path, monkeypatch, flags, expected):
    from unittest.mock import Mock
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "selection"))
    import bird_bedrock_pilot as pilot

    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: False)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)
    profile = tmp_path / "profile.json"
    profile.write_text("{}")
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["bird_pilot", "--live", "--output", str(output),
                        "--profile-map", str(profile), "--data-dir", ".", "--metadata", ".", "--workflow-root", ".", *flags])
    monkeypatch.setattr(pilot, "prepare", lambda *args: (dict.fromkeys(pilot.QUESTION_IDS), None, "fixture"))
    session, select, resume = Mock(), Mock(), Mock()
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(Session=session))
    monkeypatch.setitem(sys.modules, "botocore.config", SimpleNamespace(Config=Mock()))
    monkeypatch.setattr(pilot, "select", select)
    monkeypatch.setattr(pilot, "resume_pending", resume)
    if expected is None:
        with pytest.raises(SystemExit) as error:
            pilot.main()
        assert error.value.code == 2 and not output.exists()
        session.assert_not_called()
        select.assert_not_called()
        resume.assert_not_called()
    else:
        pilot.main()
        assert select.call_args.args[7] == expected
        local = "--no-upload" in flags
        assert select.call_args.kwargs["send"] is (None if local else pilot.enqueue_submission)
        assert resume.call_count == int(not local)


def test_pilot_local_export_and_later_remote_consent(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "selection"))
    import bird_bedrock_pilot as pilot

    def make_agent(rows, tools, client, model_ids, usage, archive, version, budget):
        class Agent:
            def __init__(self, models):
                self.model = models["solver"]

            def run(self, item):
                usage.record(dict(role="solver", model=self.model, input_tokens=2, output_tokens=2,
                                  seconds=0.01, output="SELECT 1"))
                return {"score": 1, "sql": "SELECT 1"}
        return Agent

    monkeypatch.setattr(pilot, "make_agent", make_agent)
    archive = pilot.Observations(tmp_path / "observations.sqlite3")
    rows = {"1": (SimpleNamespace(question="Private pilot question"), None)}
    args = (rows, None, "fixture", None, pilot.IDS, archive, tmp_path, SharingOptions(numerical_results=True))
    options = dict(cap=1, batch_size=1, models={"solver": [pilot.LUNA]}, show_ui=False)
    pilot.select(*args, send=None, **options)
    local, = tmp_path.glob("submission-local-*.json")
    local_doc = json.loads(local.read_bytes())
    assert "notice_version" not in local_doc["consent"]
    assert (tmp_path / "results.json").exists() and not (tmp_path / ".agentopt/outbox").exists()
    sender = Mock()
    pilot.select(*args, send=sender, **options)
    remote, = sender.call_args.args
    assert remote["consent"]["notice_version"] == pilot.PUBLIC_NOTICE
    assert remote["submission_id"] != local_doc["submission_id"]
    assert "Private pilot question" not in json.dumps(remote) and "questions_and_responses" not in remote


def test_pilot_reuses_only_its_own_approved_text_policy(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "selection"))
    import bird_bedrock_pilot as pilot

    rows = {"id": (SimpleNamespace(question="original question"), None)}
    bind = lambda choice: pilot._pilot_sharing(choice, rows)
    standard = bind(SharingOptions(True, True))
    assert standard.question_text("id") == "original question"
    assert standard.response_text({"sql": "SELECT 1"}) == "SELECT 1"
    assert standard._checkpoint_text_policy == bind(SharingOptions(False, True))._checkpoint_text_policy
    assert standard._checkpoint_text_policy not in (None, SharingOptions(True, True)._checkpoint_text_policy)
    assert bind(SharingOptions(True, False))._checkpoint_text_policy is None
    custom = bind(SharingOptions(True, True, question_text=lambda _: "filtered"))
    assert custom.question_text("id") == "filtered"
    assert custom._checkpoint_text_policy is None
