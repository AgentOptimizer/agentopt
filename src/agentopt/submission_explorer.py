"""Numeric Explorer feed and local site preview over validated submissions."""
import asyncio
import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

from aiohttp import web

from .submission_format import MATRIX_VERSION, HARNESS_VERSION, TOKEN_VERSION, configuration_identity
from .submission_projection import explorer_run


def read_explorer_runs(database, *, public=False):
    from .submission_client import PUBLIC_NOTICE
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        records = db.execute("""
            SELECT result_json FROM submissions
            WHERE json_extract(result_json, '$.consent.numerical_results') = 1
              AND json_extract(result_json, '$.schema_version') IN (?, ?, ?)
            ORDER BY received_at DESC, submission_id
        """, (MATRIX_VERSION, HARNESS_VERSION, TOKEN_VERSION))
        groups = {}
        hidden = set()
        runs = []
        for (raw,) in records:
            doc = json.loads(raw)
            if public and doc["consent"].get("notice_version") != PUBLIC_NOTICE:
                continue
            run = explorer_run(doc)
            if run is None:
                continue
            lineage = doc.get("run_id")
            if lineage is None:
                runs.append(run)
                continue
            # Keep incomparable snapshots. Counts alone cannot tell whether two
            # runs measured the same cells, or whether a shared cell changed.
            axes = json.dumps([doc["benchmark"], doc["matrix"]], sort_keys=True)
            key = (lineage, axes)
            cells = frozenset((configuration_identity(row),
                               json.dumps(point, sort_keys=True))
                              for row in doc["numerical_results"] for point in row.get("datapoints", []))
            previous = groups.setdefault(key, [])
            # Match the hosted receiver's deterministic UUID tie-break even if
            # a bucket rebuild visits identical snapshots in a different order.
            if any(cells < other or (cells == other and run["id"] < prior["id"]) for other, prior in previous):
                continue
            hidden.update(prior["id"] for other, prior in previous if other <= cells)
            previous[:] = [(other, prior) for other, prior in previous if not other <= cells]
            previous.append((cells, run))
            runs.append(run)
        return [r for r in runs if r["id"] not in hidden]


def mount_explorer(app, site_dir, database, *, public_only=False):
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
            runs = await asyncio.to_thread(read_explorer_runs, database, public=public_only)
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
