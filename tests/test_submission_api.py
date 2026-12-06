"""Exercise the local receiver over HTTP and inspect what survives in SQLite."""
import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from agentopt.submission_api import create_app
from agentopt.submission_format import build

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "submission"
ENDPOINT = "/v1/submissions"


def example(name):
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def stored(database):
    with closing(sqlite3.connect(database)) as db:
        rows = {sid: json.loads(data) for sid, data in db.execute("SELECT submission_id, result_json FROM submissions")}
        texts = {sid: json.loads(data) for sid, data in db.execute("SELECT submission_id, records_json FROM submission_text")}
    return rows, texts


@pytest.mark.parametrize("numbers,text", [(True, True), (True, False), (False, True), (False, False)])
def test_consent_and_persistence(tmp_path, numbers, text):
    database = tmp_path / "storage" / "submissions.db"
    doc = build(example("results.example.json"), name="QA", num_questions=3, share_numbers=numbers,
                text_records=example("submission.example.json")["questions_and_responses"] if text else None)
    if doc is None:
        doc = example("submission.numbers-only.example.json")
        del doc["numerical_results"]
        doc["consent"]["numerical_results"] = False
        doc["run"].pop("selection_cost_usd", None)
        doc["run"].pop("selection_wall_time_seconds", None)

    async def post():
        async with TestClient(TestServer(create_app(database))) as client:
            response = await client.post(ENDPOINT, json=doc)
            assert response.status == (201 if numbers or text else 422)

    asyncio.run(post())
    rows, texts = stored(database)
    if not (numbers or text):
        assert not rows and not texts
        return
    sid = doc["submission_id"]
    assert rows == {sid: {k: v for k, v in doc.items() if k != "questions_and_responses"}}
    assert texts == ({sid: doc["questions_and_responses"]} if text else {})


def test_retry_and_conflict_after_restart(tmp_path):
    database = tmp_path / "submissions.db"
    doc = example("submission.example.json")

    async def requests():
        async with TestClient(TestServer(create_app(database))) as client:
            posts = await asyncio.gather(*(client.post(ENDPOINT, json=doc) for _ in range(3)))
            assert sorted(p.status for p in posts) == [200, 200, 201]
        async with TestClient(TestServer(create_app(database))) as client:
            response = await client.post(ENDPOINT, json=dict(reversed(doc.items())))
            assert await response.json() == {"submission_id": doc["submission_id"], "status": "already_stored"}
            changed = dict(doc, questions_and_responses=[])
            assert (await client.post(ENDPOINT, json=changed)).status == 409

    asyncio.run(requests())
    rows, texts = stored(database)
    assert list(rows) == [doc["submission_id"]]
    assert texts[doc["submission_id"]] == doc["questions_and_responses"]


def test_rejected_uploads_leave_database_empty(tmp_path):
    database = tmp_path / "submissions.db"

    async def requests():
        async with TestClient(TestServer(create_app(database))) as client:
            for raw in ('{', '{"id":5,"id":7}', '{"score":NaN}'):
                assert (await client.post(ENDPOINT, data=raw, headers={"Content-Type": "application/json"})).status == 400
            assert (await client.post(ENDPOINT, data="plain text")).status == 415
            doc = example("submission.example.json")
            doc["consent"]["questions_and_responses"] = False
            assert (await client.post(ENDPOINT, json=doc)).status == 422
            doc = example("submission.numbers-only.example.json")
            doc["numerical_results"][0]["label"] = "sk-" + "a" * 30
            assert (await client.post(ENDPOINT, json=doc)).status == 422

    asyncio.run(requests())
    assert stored(database) == ({}, {})
