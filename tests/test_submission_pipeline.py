"""Offline package -> receiver -> private object archive -> public numeric feed tests."""
import asyncio
import copy
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from aiohttp.test_utils import TestClient, TestServer

from agentopt import SharingOptions
from agentopt.submission_api import _initialize, _receive, create_app
from agentopt.submission_bucket import SubmissionBucket
from agentopt.submission_client import PUBLIC_NOTICE
from agentopt import submission_outbox
from agentopt.submission_explorer import read_explorer_runs
from agentopt.submission_format import build_replay
from tests.test_submission_sharing import local_selector


class MemoryHub:
    def __init__(self):
        self.objects = {}

    def bucket_info(self, bucket):
        return SimpleNamespace(private=True)

    def list_bucket_tree(self, bucket, recursive):
        return [SimpleNamespace(path=k) for k in self.objects]

    def get_bucket_paths_info(self, bucket, paths):
        return [SimpleNamespace(path=p) for p in paths if p in self.objects]

    def batch_bucket_files(self, bucket, *, add):
        for body, key in add:
            self.objects[key] = body

    def download_bucket_files(self, bucket, files, *, raise_on_missing_files):
        for key, dest in files:
            dest.write_bytes(self.objects[key])


@pytest.mark.parametrize("stage,share_text,parallel", [
    ("agent", True, False), ("scoring", True, True), ("agent", False, False),
])
def test_aborted_sdk_run_shares_failures_only_in_private_archive(tmp_path, monkeypatch, stage, share_text, parallel):
    database = tmp_path / "receiver.db"
    _initialize(database)
    hub = MemoryHub()
    bucket = SubmissionBucket("team/test", api=hub)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(submission_outbox, "_launch", lambda path: None)
    url = "https://team.example/v1/submissions"

    def receive(endpoint, *, content, **kwargs):
        assert endpoint == url
        status, receipt = _receive(database, content, bucket)
        return httpx.Response(status, json=receipt)

    monkeypatch.setattr(httpx, "post", receive)
    selector, _ = local_selector(SharingOptions(True, share_text), submission_url=url)
    run = selector.agent.run

    def fail_agent(self, item):
        run(self, item)
        raise TimeoutError("SQL execution timed out")

    def fail_scorer(expected, actual):
        raise ValueError("Authorization: Bearer test-private-value")

    if stage == "agent":
        monkeypatch.setattr(selector.agent, "run", fail_agent)
    else:
        selector.eval_fn = fail_scorer
    with pytest.raises(RuntimeError, match="Evaluation failed"):
        selector.select_best(parallel=parallel, show_ui=False)
    logs = list((tmp_path / ".agentopt/runs").rglob("*.jsonl"))
    assert logs and all("evaluation_failed" in log.read_text(encoding="utf8") for log in logs)
    if not share_text:
        assert not (tmp_path / ".agentopt/submissions").exists()
        assert selector.failed_attempt_results() is None
        return
    submission_outbox.drain(submission_outbox._database())
    assert len(hub.objects) == 1
    body, = hub.objects.values()
    assert b"test-private-value" not in body
    doc = json.loads(body)
    assert doc["run"]["evaluated_cells"] == 0 and "numerical_results" not in doc
    entries = [(q, a) for q in doc["questions_and_responses"] for a in q["responses"]]
    assert len(entries) == len(logs)
    for q, answer in entries:
        assert q["question"] == selector.dataset[q["datapoint_index"]][0]
        assert answer["config"]["solver"] in ("cheap", "strong")
        assert [step["role"] for step in answer["transcript"]] == ["selector", "decomposer", "refiner"]
        workflow, failure = answer["workflow_trace"]
        assert workflow["event"] == "fallback"
        assert failure["event"] == "evaluation_failed" and failure["stage"] == stage
        if stage == "agent":
            assert answer["response"] is None and failure["message"] == "SQL execution timed out"
        else:
            assert answer["response"].endswith(q["question"]) and failure["message"] == "[message withheld]"
    assert read_explorer_runs(database, public=True) == []


def test_sdk_sends_once_per_export_and_reuses_checkpoint_lineage(tmp_path, monkeypatch):
    database = tmp_path / "receiver.db"
    _initialize(database)
    url = "https://team.example/v1/submissions"
    monkeypatch.setenv("AGENTOPT_SUBMISSION_URL", url)
    packets = []

    def receive(endpoint, *, content, **kwargs):
        assert endpoint == url
        packets.append(json.loads(content))
        code, receipt = _receive(database, content)
        return httpx.Response(code, json=receipt)

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(submission_outbox, "_launch", lambda path: None)
    monkeypatch.setattr(httpx, "post", receive)
    checkpoint = tmp_path / "resume.db"
    for path, partial in [(checkpoint, True), (checkpoint, False), (None, False)]:
        selector, _ = local_selector(SharingOptions(numerical_results=True), checkpoint=path,
                                     benchmark_name="Local QA")
        # A later environment change must not redirect this explicit grant.
        with monkeypatch.context() as changed:
            changed.setenv("AGENTOPT_SUBMISSION_URL", "https://other.invalid/submissions")
            selector.select_best(show_ui=False, parallel=False,
                                 on_update=lambda s: not partial or s.total_evaluations < 2)
        submission_outbox.drain(submission_outbox._database())
    assert len(packets) == len(list((tmp_path / ".agentopt/submissions").glob("*.json"))) == 3
    old, resumed, independent = packets
    assert old["run"]["evaluated_cells"] < resumed["run"]["evaluated_cells"]
    assert old["run_id"] == resumed["run_id"] != independent["run_id"]
    assert len({p["submission_id"] for p in packets}) == 3
    for packet in packets:
        assert "questions_and_responses" not in packet
        payload = json.dumps(packet)
        assert all(key not in payload for key in ("workflow_trace", "Question ", " answered ", "transcript", "fallback"))
    assert {r["submission_id"] for r in read_explorer_runs(database, public=True)} == {
        resumed["submission_id"], independent["submission_id"]}
    selector, _ = local_selector(SharingOptions(False, False), submission_url=url)
    selector.select_best(show_ui=False)
    assert len(packets) == 3


def test_hotpot_archive_rebuild_and_late_snapshot(tmp_path):
    directory = Path(__file__).resolve().parents[1] / "examples/selection"
    replay = json.loads((directory / "hotpotqa-upload-adaptive.json").read_bytes())

    def snapshot(points):
        part = dict(replay, observations=points)
        result = build_replay(part)
        result["submission_id"] = str(uuid4())
        result["run_id"] = replay["run_id"]
        result["consent"]["notice_version"] = PUBLIC_NOTICE
        return result

    # Keep the frozen axes and real observations, exercise overlapping and disjoint subsets.
    recent = snapshot(replay["observations"][:300])
    late = snapshot(replay["observations"][:100])
    fork = snapshot(replay["observations"][300:400])
    legacy = snapshot(replay["observations"][:20])
    del legacy["consent"]["notice_version"]
    hub = MemoryHub()
    bucket = SubmissionBucket("team/test", api=hub)

    async def check():
        async with TestClient(TestServer(create_app(tmp_path / "first.db", bucket=bucket))) as client:
            for doc, status in [(recent, 201), (late, 201), (late, 200), (fork, 201), (legacy, 201)]:
                reply = await client.post("/v1/submissions", json=doc)
                assert reply.status == status, await reply.text()
            collision = copy.deepcopy(late)
            collision["benchmark"]["name"] = "changed"
            assert (await client.post("/v1/submissions", json=collision)).status == 409
        assert len(hub.objects) == 4
        async with TestClient(TestServer(create_app(tmp_path / "fresh.db", bucket=bucket))) as client:
            response = await client.get("/v1/explorer/runs")
            assert response.headers["Access-Control-Allow-Origin"] == "*"
            data = (await response.json())["benchmarks"]
            assert {r["evaluated_cells"] for r in data} == {100, 300}
            assert {r["submission_id"] for r in data} == {fork["submission_id"], recent["submission_id"]}
            assert all(r["results_kind"] == "estimate" and r["frontier"] for r in data)
    asyncio.run(check())


def test_refuses_public_bucket():
    api = SimpleNamespace(bucket_info=lambda _: SimpleNamespace(private=False))
    with pytest.raises(ValueError, match="private"):
        SubmissionBucket("team/public", api=api)


def test_private_index_rejects_missing_bucket_or_missing_objects_without_erasing_data(tmp_path):
    database = tmp_path / "receiver.db"
    hub = MemoryHub()
    bucket = SubmissionBucket("team/original", api=hub)
    create_app(database, bucket=bucket)
    payload = (Path(__file__).resolve().parents[1] / "examples/submission/submission.example.json").read_bytes()
    assert _receive(database, payload, bucket)[0] == 201
    with pytest.raises(ValueError, match="original private bucket"):
        create_app(database)
    with pytest.raises(ValueError, match="different bucket"):
        create_app(database, bucket=SubmissionBucket("team/other", api=hub))
    archive, hub.objects = hub.objects, {}
    with pytest.raises(ValueError, match="missing indexed submissions"):
        create_app(database, bucket=bucket)
    hub.objects = archive
    create_app(database, bucket=bucket)
    assert _receive(database, payload, bucket)[0] == 200
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM submission_text").fetchone() == (1,)


@pytest.mark.parametrize("private", [False, "false", None])
def test_receiver_fails_closed_when_bucket_visibility_changes(tmp_path, monkeypatch, private):
    hub = MemoryHub()
    bucket = SubmissionBucket("team/test", api=hub)
    database = tmp_path / "receiver.db"
    _initialize(database)
    payload = (Path(__file__).resolve().parents[1] / "examples/submission/submission.example.json").read_bytes()
    with monkeypatch.context() as changed:
        changed.setattr(hub, "bucket_info", lambda _: SimpleNamespace(private=private))
        assert _receive(database, payload, bucket)[0] == 503
    assert not hub.objects
    with sqlite3.connect(database) as db:
        assert not db.execute("SELECT * FROM submissions").fetchall()
        assert not db.execute("SELECT * FROM submission_text").fetchall()

    def lost_acknowledgement(bucket, *, add):
        MemoryHub.batch_bucket_files(hub, bucket, add=add)
        raise TimeoutError("private vendor details")

    with monkeypatch.context() as changed:
        changed.setattr(hub, "batch_bucket_files", lost_acknowledgement)
        status, reply = _receive(database, payload, bucket)
        assert status == 503 and "vendor details" not in str(reply)
    assert _receive(database, payload, bucket)[0] == 201
    assert _receive(database, payload, bucket)[0] == 200
    assert len(hub.objects) == 1


def test_workflow_trace_reaches_private_bucket_only(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    hub = MemoryHub()
    bucket = SubmissionBucket("team/test", api=hub)
    database = tmp_path / "receiver.db"
    _initialize(database)
    selector, _ = local_selector(SharingOptions(True, True), upload=False)
    doc = selector.select_best(show_ui=False).build_submission(name="Trace archive test")
    doc["consent"]["notice_version"] = PUBLIC_NOTICE
    status, _ = _receive(database, json.dumps(doc).encode(), bucket=bucket)
    assert status == 201
    archived = json.loads(next(iter(hub.objects.values())))
    assert archived == doc
    assert archived["questions_and_responses"][0]["responses"][0]["workflow_trace"][0]["event"] == "fallback"
    public = read_explorer_runs(database, public=True)
    assert public and "fallback" not in json.dumps(public) and "workflow_trace" not in json.dumps(public)

def test_large_trace_is_archived_in_order_and_retries_without_duplicate_files(tmp_path, monkeypatch):
    from agentopt.submission_client import upload_submission
    from agentopt.trace_archive import archive_documents, encode_document

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("agentopt.trace_archive.MAX_UPLOAD_BYTES", 12000)
    hub = MemoryHub()
    bucket = SubmissionBucket("team/test", api=hub)
    database = tmp_path / "receiver.db"
    _initialize(database)
    selector, _ = local_selector(SharingOptions(True, True), upload=False)
    document = selector.select_best(show_ui=False).build_submission(name="Partition test")
    document["consent"]["notice_version"] = PUBLIC_NOTICE
    events = [{"event": "execution", "feedback": ("row" * 1000) + str(i)} for i in range(12)]
    document["questions_and_responses"][0]["responses"][0]["workflow_trace"] = events
    *parts, manifest = archive_documents(document)
    assert len(parts) > 1
    assert _receive(database, encode_document(manifest), bucket)[0] == 422
    assert not hub.objects
    for part in reversed(parts):
        assert _receive(database, encode_document(part), bucket)[0] == 201
    for broken in (dict(manifest, trace_parts=manifest["trace_parts"][::-1]),
                   dict(manifest, submission_id=str(uuid4()))):
        assert _receive(database, encode_document(broken), bucket)[0] == 422
    assert len(hub.objects) == len(parts)
    assert not read_explorer_runs(database, public=True)

    def receive(url, *, content, **kwargs):
        assert len(content) <= 12000
        code, receipt = _receive(database, content, bucket=bucket)
        return httpx.Response(code, json=receipt)

    monkeypatch.setattr(httpx, "post", receive)
    assert upload_submission(document, port=8765)["status"] == "stored"
    assert upload_submission(document, port=8765)["status"] == "already_stored"
    archived = {d["submission_id"]: d for d in map(json.loads, hub.objects.values())}
    manifest = archived[document["submission_id"]]
    assert len(archived) == 1 + len(manifest["trace_parts"])
    recovered = []
    config = document["questions_and_responses"][0]["responses"][0]["config"]
    for sid in manifest["trace_parts"]:
        for item in archived[sid]["questions_and_responses"]:
            if item["datapoint_index"] == 0:
                for response in item["responses"]:
                    if response["config"] == config:
                        recovered.extend(response.get("workflow_trace", []))
    assert recovered == events
    assert len(read_explorer_runs(database, public=True)) == 1
    # Rebuild from a listing where the manifest arrives before all its parts.
    hub.objects = dict(reversed(hub.objects.items()))
    rebuilt = tmp_path / "rebuilt.db"
    create_app(rebuilt, bucket=bucket)
    assert read_explorer_runs(rebuilt, public=True) == read_explorer_runs(database, public=True)


def test_missing_consent_and_local_runs_leave_existing_outbox_intact(tmp_path, monkeypatch):
    import sqlite3
    import sys
    from contextlib import closing
    from agentopt import SharingChoiceRequired

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(submission_outbox, "_launch", lambda _: None)
    replay = Path(__file__).resolve().parents[1] / "examples/selection/hotpotqa-upload-example.json"
    historical = build_replay(json.loads(replay.read_bytes()))
    submission_outbox.enqueue_submission(historical, port=8765)
    database = submission_outbox._database()

    def entries():
        with closing(sqlite3.connect(database)) as db:
            return db.execute("SELECT * FROM pending").fetchall()

    before = entries()
    assert len(before) == 1
    monkeypatch.setenv("AGENTOPT_SUBMISSION_URL", "https://receiver.invalid/v1/submissions")
    monkeypatch.setattr(submission_outbox, "_launch", lambda _: pytest.fail("woke historical delivery"))
    with pytest.raises(SharingChoiceRequired):
        local_selector(None)[0].select_best(show_ui=False)
    for selector in (local_selector(SharingOptions())[0], local_selector(None, upload=False)[0]):
        assert selector.select_best(show_ui=False).is_final
    assert entries() == before
