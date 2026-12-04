"""Local, same-origin Explorer preview over validated SQLite submissions."""
import asyncio
import json
import logging
import math
import sqlite3
from contextlib import closing
from pathlib import Path

from aiohttp import web

from .submission_format import MATRIX_VERSION


def explorer_run(doc):
    """Calculate assignment means over their observed questions in a validated matrix."""
    if not doc["consent"]["numerical_results"] or doc["schema_version"] != MATRIX_VERSION:
        return None
    sparse = doc["run"]["results_kind"] == "estimate"
    bench = doc["benchmark"]
    roles = bench["roles"]
    matrix = doc["matrix"]
    questions = bench["num_questions"]
    ids = {tuple(item["roles"].get(r) for r in roles): item["id"] for item in matrix["configurations"]}
    model_indices = {}
    configurations = []
    seen = set()
    for row in doc["numerical_results"]:
        assignment = tuple(row["config"].get(r) for r in roles)
        points = row.get("datapoints", [])
        samples = len(points)
        if assignment in seen or assignment not in ids or (not sparse and samples != questions):
            return None
        seen.add(assignment)
        if not samples:
            continue
        if any(point["deployment_cost_usd"] is None for point in points):
            return None
        models = [-1 if model is None else model_indices.setdefault(model, len(model_indices)) for model in assignment]
        configurations.append([
            ids[assignment], models,
            math.fsum(point["score"] for point in points) / samples,
            math.fsum(point["deployment_cost_usd"] for point in points) / samples * 1000,
            math.fsum(point["latency_seconds"] for point in points) / samples,
            samples,
        ])
    if not configurations or (not sparse and seen != ids.keys()):
        return None
    configurations.sort(key=lambda c: (c[3], -c[2], c[0]))
    frontier = []
    for i, config in enumerate(configurations):
        if (not frontier or config[2] > configurations[frontier[-1]][2]
                or config[2:4] == configurations[frontier[-1]][2:4]):
            frontier.append(i)
    sid = doc["submission_id"]
    return {"id": "run-" + sid, "name": f"{bench['name']} · {sid[:8]}", "group": "Submitted runs",
            "metric": bench.get("metric") or "Mean score", "roles": roles, "models": list(model_indices),
            "configs": configurations, "questions": questions, "frontier": frontier, "latency": True,
            "submission_id": sid, "evaluated_cells": doc["run"]["evaluated_cells"],
            "results_kind": doc["run"]["results_kind"], "total_cells": questions * len(ids),
            "latency_metric": matrix["latency_metric"]}


def read_explorer_runs(database):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        records = db.execute("""
            SELECT result_json FROM submissions
            WHERE json_extract(result_json, '$.consent.numerical_results') = 1
              AND json_extract(result_json, '$.schema_version') = ?
            ORDER BY received_at DESC, submission_id
        """, (MATRIX_VERSION,))
        runs = []
        for (raw,) in records:
            run = explorer_run(json.loads(raw))
            if run is not None:
                runs.append(run)
        return runs


def mount_explorer(app, site_dir, database):
    """Serve a dedicated MkDocs build and overlay its frontier data on refresh."""
    site = Path(site_dir).resolve()
    data_file = site / "assets/frontiers/data.json"
    if database.resolve().is_relative_to(site):
        raise ValueError("Keep the submissions database outside the built site directory")
    if not (site / "benchmark-results/frontiers/index.html").is_file() or not data_file.is_file():
        raise ValueError("--explorer-site requires a built AgentOpt MkDocs site")
    paper = json.loads(data_file.read_text(encoding="utf-8"))["benchmarks"]

    async def data(request):
        try:
            runs = await asyncio.to_thread(read_explorer_runs, database)
        except sqlite3.OperationalError:
            logging.getLogger(__name__).exception("Could not load submitted runs for the local preview")
            payload = {"benchmarks": paper, "submitted_runs_unavailable": True}
        else:
            payload = {"benchmarks": paper + runs}
        return web.json_response(payload, headers={"Cache-Control": "no-store"})

    async def page(request):
        raise web.HTTPFound(location=request.path + "index.html")

    app.router.add_get("/assets/frontiers/data.json", data)
    for index in site.rglob("index.html"):
        route = "/" + index.relative_to(site).as_posix()[:-len("index.html")]
        app.router.add_get(route, page)
    app.router.add_static("/", site)
