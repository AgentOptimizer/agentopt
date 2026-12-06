"""Offline package -> receiver -> private object archive -> public numeric feed tests."""
import asyncio
import copy
import json
import json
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


def test_sdk_sends_once_per_export_and_reuses_checkpoint_lineage(tmp_path, monkeypatch):
    database = tmp_path / "receiver.db"
    _initialize(database)
    url = "https://team.example/v1/submissions"
    packets = []

    def receive(endpoint, *, json, **kwargs):
        assert endpoint == url
        packets.append(json)
        from json import dumps
        code, receipt = _receive(database, dumps(json).encode())
        return httpx.Response(code, json=receipt)

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(submission_outbox, "_launch", lambda path: None)
    monkeypatch.setattr(httpx, "post", receive)
    checkpoint = tmp_path / "resume.db"
    for path, partial in [(checkpoint, True), (checkpoint, False), (None, False)]:
        selector, _ = local_selector(SharingOptions(True, False), checkpoint=path,
                                     submission_url=url, benchmark_name="Local QA")
        selector.select_best(show_ui=False, parallel=False,
                             on_update=lambda s: not partial or s.total_evaluations < 2)
        submission_outbox.drain(submission_outbox._database())
    assert len(packets) == len(list((tmp_path / ".agentopt/submissions").glob("*.json"))) == 3
    old, resumed, independent = packets
    assert old["run"]["evaluated_cells"] < resumed["run"]["evaluated_cells"]
    assert old["run_id"] == resumed["run_id"] != independent["run_id"]
    assert len({p["submission_id"] for p in packets}) == 3
    assert all("questions_and_responses" not in p for p in packets)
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

    def receive(url, *, json, **kwargs):
        from json import dumps
        payload = dumps(json, ensure_ascii=False, separators=(",", ":")).encode()
        assert len(payload) <= 12000
        code, receipt = _receive(database, payload, bucket=bucket)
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
