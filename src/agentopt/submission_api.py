"""Local HTTP receiver for AgentOpt benchmark submissions."""
import asyncio
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from aiohttp import web

from .submission_client import DEFAULT_PORT
from .submission_format import TraceManifest, trace_parts_match, unique_fields, validate


DEFAULT_DATABASE = Path("instance/submissions.sqlite3")
MAX_BODY_BYTES = 32 * 1024 * 1024


def _canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _initialize(database):
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS submissions (
                submission_id TEXT PRIMARY KEY NOT NULL,
                received_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                content_hash TEXT NOT NULL,
                result_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS submission_text (
                submission_id TEXT PRIMARY KEY NOT NULL REFERENCES submissions ON DELETE CASCADE,
                records_json TEXT NOT NULL
            );
        """)


def _parts_match(db, doc, text):
    if not trace_parts_match(doc):
        return False
    manifest = TraceManifest(doc, text)
    rows = db.execute("""
        SELECT s.result_json, t.records_json FROM json_each(?) AS p
        JOIN submissions AS s ON s.submission_id=p.value
        JOIN submission_text AS t ON t.submission_id=p.value
    """, (json.dumps(doc["trace_parts"]),))
    for header, records in rows:
        if not manifest.accept({**json.loads(header), "questions_and_responses": json.loads(records)}):
            return False
    return manifest.complete()


def _receive(database, body, bucket=None):
    try:
        doc = json.loads(body.decode("utf-8-sig"), object_pairs_hook=unique_fields)
        canonical = _canonical_json(doc)
    except (ValueError, RecursionError):
        return 400, {"error": "Expected a UTF-8 JSON document with unique fields and finite numbers."}

    try:
        problems = validate(doc)
    except (RecursionError, OverflowError):
        return 422, {"error": "Submission exceeds representable field limits."}
    if problems:
        return 422, {"error": "Invalid submission", "problems": problems[:10]}
    consent = doc["consent"]
    if not (consent["numerical_results"] or consent["questions_and_responses"]):
        return 422, {"error": "Both sharing options are disabled."}

    submission_id = doc["submission_id"]
    receipt = {"schema_version": doc["schema_version"]} if doc["schema_version"] in ("1.2", "1.3") else {}
    digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()
    text = doc.pop("questions_and_responses", None)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        inserted = db.execute("""
            INSERT INTO submissions(submission_id, content_hash, result_json) VALUES (?, ?, ?)
            ON CONFLICT(submission_id) DO NOTHING
        """, (submission_id, digest, _canonical_json(doc)))
        if not inserted.rowcount:
            previous, = db.execute("SELECT content_hash FROM submissions WHERE submission_id = ?",
                                   (submission_id,)).fetchone()
            if previous != digest:
                return 409, {"error": "This submission ID already exists with different content."}
            return 200, {**receipt, "status": "already_stored", "submission_id": submission_id}
        if "trace_parts" in doc and not _parts_match(db, doc, text):
            db.rollback()
            return 422, {"error": "Expected matching private trace parts in submission order."}
        if bucket is not None:
            from .submission_bucket import BucketConflict
            try:
                bucket.put(submission_id, canonical)
            except BucketConflict as exc:
                db.rollback()
                return 409, {"error": str(exc)}
            except Exception:
                # A bucket error may contain credentials or private content.
                # A retry will reconcile an object whose acknowledgement was lost.
                db.rollback()
                return 503, {"error": "Private submission storage unavailable."}
        if text is not None:
            db.execute("INSERT INTO submission_text(submission_id, records_json) VALUES (?, ?)",
                       (submission_id, _canonical_json(text)))
    return 201, {**receipt, "status": "stored", "submission_id": submission_id}


def create_app(database, *, explorer_site=None, bucket=None, public_preview=False):
    database = Path(database).resolve()
    _initialize(database)
    if bucket is not None:
        bucket.restore(database)
    else:
        with closing(sqlite3.connect(database)) as db:
            if (db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='archive_source'").fetchone()
                    and db.execute("SELECT 1 FROM archive_source").fetchone()):
                raise ValueError("This index requires its original private bucket. Use a separate database for local submissions.")
    # aiohttp releases differ on whether the configured limit is inclusive.
    # Apply the exact (inclusive) wire limit after its bounded read.
    app = web.Application(client_max_size=MAX_BODY_BYTES + 1)

    async def submit(request):
        if request.content_type != "application/json":
            return web.json_response({"error": "Use Content-Type: application/json."}, status=415)
        body = await request.read()
        if len(body) > MAX_BODY_BYTES:
            return web.json_response({"error": "Submission too large."}, status=413)
        try:
            status, reply = await asyncio.to_thread(_receive, database, body, bucket)
        except sqlite3.OperationalError:
            return web.json_response({"error": "Submission database unavailable."}, status=503)
        return web.json_response(reply, status=status)

    async def public_runs(request):
        from .submission_explorer import read_explorer_runs
        runs = await asyncio.to_thread(read_explorer_runs, database, public=True)
        return web.json_response({"benchmarks": runs}, headers={
            "Access-Control-Allow-Origin": "*", "Cache-Control": "no-store",
        })

    app.router.add_post("/v1/submissions", submit)
    app.router.add_get("/v1/explorer/runs", public_runs)
    if explorer_site is not None:
        from .submission_explorer import mount_explorer
        mount_explorer(app, explorer_site, database, public_only=public_preview or bucket is not None)
    return app


def _serve(args):
    database = args.database.resolve()
    bucket = None
    if args.hf_bucket:
        from .submission_bucket import SubmissionBucket
        bucket = SubmissionBucket(args.hf_bucket)
    app = create_app(database, explorer_site=args.explorer_site, bucket=bucket,
                     public_preview=args.host not in ("localhost", "127.0.0.1", "::1"))
    print(f"Submission database: {database}", flush=True)
    web.run_app(app, host=args.host, port=args.port)


def register_submission_subparser(subparsers):
    parser = subparsers.add_parser("serve-submissions", help="Receive benchmark submissions on localhost")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE, help=f"SQLite path (default {DEFAULT_DATABASE})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--hf-bucket", help="Existing private owner/bucket for durable single-writer storage")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address of the receiver")
    parser.add_argument("--explorer-site", type=Path, help="Serve the local Explorer from this MkDocs build directory")
    parser.set_defaults(func=_serve)
