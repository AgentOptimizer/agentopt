"""End-to-end checks for the optional, loopback-only Explorer preview."""
import asyncio
import copy
import json
import statistics
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from agentopt.submission_api import create_app
from agentopt.submission_format import build_replay

ROOT = Path(__file__).resolve().parents[1]
DATA = "/assets/frontiers/data.json"


def test_paper_and_submitted_runs_on_refresh(tmp_path, monkeypatch):
    site = tmp_path / "site"
    data = site / DATA.lstrip("/")
    data.parent.mkdir(parents=True)
    data.write_bytes((ROOT / "docs" / DATA.lstrip("/")).read_bytes())
    paper = json.loads(data.read_bytes())["benchmarks"]
    page = site / "benchmark-results/frontiers/index.html"
    page.parent.mkdir(parents=True)
    page.write_text("Explorer", encoding="utf-8")
    examples = ROOT / "examples/selection"
    full = build_replay(json.loads((examples / "hotpotqa-upload-full.json").read_bytes()))
    partial = build_replay(json.loads((examples / "hotpotqa-upload-adaptive.json").read_bytes()))
    private = "private final answer fixture"
    text = {"datapoint_index": 0, "question": "private question fixture", "responses": [
        {"config": full["numerical_results"][0]["config"], "response": private}]}
    full["consent"]["questions_and_responses"] = True
    full["questions_and_responses"] = [text]

    async def check():
        async with TestClient(TestServer(create_app(tmp_path / "runs.db", explorer_site=site))) as client:
            async def benchmarks():
                response = await client.get(DATA)
                assert response.status == 200 and response.headers["Cache-Control"] == "no-store"
                payload = await response.json()
                assert private not in json.dumps(payload) and "private question fixture" not in json.dumps(payload)
                return payload["benchmarks"]

            assert await benchmarks() == paper
            text_only = json.loads((ROOT / "examples/submission/submission.example.json").read_bytes())
            text_only.pop("numerical_results")
            text_only["consent"]["numerical_results"] = False
            for key in ("selection_cost_usd", "selection_wall_time_seconds"):
                text_only["run"].pop(key, None)
            for item in text_only["questions_and_responses"]:
                for response in item["responses"]:
                    response.pop("score", None)
            for doc, status in [(partial, 201), (text_only, 201), (full, 201), (full, 200)]:
                response = await client.post("/v1/submissions", json=doc)
                assert response.status == status, await response.text()
            entries = await benchmarks()
            assert entries[:len(paper)] == paper
            submitted = {r["submission_id"]: r for r in entries[len(paper):]}
            assert set(submitted) == {full["submission_id"], partial["submission_id"]}
            run = submitted[full["submission_id"]]
            observed = submitted[partial["submission_id"]]
            assert observed["results_kind"] == "estimate"
            assert (observed["evaluated_cells"], observed["total_cells"]) == (5488, 20000)
            configs = {c[0]: c for c in observed["configs"]}
            for entry, row in zip(partial["matrix"]["configurations"], partial["numerical_results"], strict=True):
                cfg = configs[entry["id"]]
                points = row["datapoints"]
                assert cfg[5] == len(points)
                assert cfg[2:5] == [statistics.fmean(p["score"] for p in points),
                                    statistics.fmean(p["deployment_cost_usd"] for p in points) * 1000,
                                    statistics.fmean(p["latency_seconds"] for p in points)]
            def dominated(c):
                return any(d[2] >= c[2] and d[3] <= c[3] and (d[2] > c[2] or d[3] < c[3])
                           for d in configs.values())
            assert {observed["configs"][i][0] for i in observed["frontier"]} == {
                c[0] for c in configs.values() if not dominated(c)}
            truth = next(b for b in paper if b["id"] == "hotpotqa")
            assert run["submission_id"] == full["submission_id"]
            assert run["name"] == full["benchmark"]["name"]
            assert run["evaluated_cells"] == run["total_cells"] == 20_000
            assert len(run["configs"]) == 100
            def roles_on_frontier(b):
                return {tuple(b["models"][idx] for idx in b["configs"][i][1]) for i in b["frontier"]}
            assert roles_on_frontier(run) == roles_on_frontier(truth)
            assert len(run["frontier"]) == 15
            second = copy.deepcopy(full)
            second["submission_id"] = "67b1a114-ac63-4054-b261-f55ead83663c"
            assert (await client.post("/v1/submissions", json=second)).status == 201
            runs = (await benchmarks())[len(paper):]
            assert {r["submission_id"] for r in runs} == set(submitted) | {second["submission_id"]}

            import sqlite3
            def unavailable(database, *, public=False):
                raise sqlite3.OperationalError("database unavailable")
            monkeypatch.setattr("agentopt.submission_explorer.read_explorer_runs", unavailable)
            response = await client.get(DATA)
            assert await response.json() == {"benchmarks": paper, "submitted_runs_unavailable": True}

    asyncio.run(check())


def test_consent_and_unknown_cost_excluded_but_zero_is_valid():
    from agentopt.submission_explorer import explorer_run
    original = json.loads((ROOT / "examples/selection/hotpotqa-upload-full.json").read_bytes())
    doc = build_replay(original)
    assert explorer_run({"consent": {"numerical_results": False}}) is None
    point = doc["numerical_results"][0]["datapoints"][0]
    point["deployment_cost_usd"] = None
    assert explorer_run(doc) is None
    for p in doc["numerical_results"][0]["datapoints"]:
        p["deployment_cost_usd"] = 0
    assert explorer_run(doc)["configs"][0][3] == 0


def test_unmeasured_assignment_only_counts_toward_possible_cells():
    from agentopt.submission_explorer import explorer_run
    archive = json.loads((ROOT / "examples/selection/hotpotqa-upload-example.json").read_bytes())
    first = archive["benchmark"]["configuration_axis"][0]["id"]
    archive["observations"] = [p for p in archive["observations"] if p["configuration_id"] == first]
    run = explorer_run(build_replay(archive))
    assert run["total_cells"] == 6
    assert [c[0] for c in run["configs"]] == [first]
    assert run["configs"][0][5] == run["evaluated_cells"] == len(archive["observations"])


def test_equal_snapshots_match_hosted_tie_break_regardless_of_restore_order(tmp_path):
    from agentopt.submission_api import _initialize, _receive
    from agentopt.submission_explorer import read_explorer_runs

    archive = json.loads((ROOT / "examples/selection/hotpotqa-upload-example.json").read_bytes())
    doc = build_replay(archive)
    doc["run_id"] = archive["run_id"]
    doc["consent"]["notice_version"] = "team-explorer-v1"
    low = "00000000-0000-0000-0000-000000000001"
    high = "00000000-0000-0000-0000-000000000002"
    for i, order in enumerate([(high, low), (low, high)]):
        database = tmp_path / f"order-{i}.db"
        _initialize(database)
        for sid in order:
            assert _receive(database, json.dumps(dict(doc, submission_id=sid)).encode())[0] == 201
        run, = read_explorer_runs(database, public=True)
        assert run["submission_id"] == high
