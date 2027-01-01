"""Cloudflare receiver with a private HF archive and a SQLite-backed Durable Object."""
from hashlib import sha256
from itertools import groupby
import json
from urllib.parse import urlsplit

from workers import DurableObject, WorkerEntrypoint, Request, Response

from archive import private_bucket, read_part, reserve_filename, store
from index_schema import SCHEMA
from submission_format import TraceManifest, configuration_identity, trace_parts_match, unique_fields, validate
from submission_projection import explorer_run


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def reply(data, status=200, public=False):
    headers = {"Content-Type": "application/json", "Cache-Control": "no-store"}
    if public:
        headers["Access-Control-Allow-Origin"] = "*"
    return Response(json.dumps(data, separators=(",", ":")), status=status, headers=headers)


async def parts_match(env, sql, doc):
    if not trace_parts_match(doc):
        return False
    # The private archive is authoritative for both current and pre-upgrade
    # receipts. Keep question/answer content and its fingerprints out of SQL.
    parts = sql.exec("""
        SELECT r.digest, COALESCE(a.filename, r.id || '.json') AS filename
        FROM json_each(?) AS p JOIN runs AS r ON p.value=r.id
        LEFT JOIN archive_names AS a ON a.id=r.id
        WHERE r.ready AND NOT r.visible
    """, canonical(doc["trace_parts"])).toArray()
    if len(parts) != len(doc["trace_parts"]):
        return False
    manifest = TraceManifest(doc, doc["questions_and_responses"])
    location = await private_bucket(env)
    for part in parts:
        if not manifest.accept(await read_part(env, location, part.filename, part.digest)):
            return False
    return manifest.complete()


async def submit(request, env, storage):
    limit = 32 * 1024 * 1024
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        return reply({"error": "Expected application/json"}, 415)
    # The package sends Content-Length. Bound buffering even for other clients.
    length = request.headers.get("content-length")
    if length is None:
        return reply({"error": "Content-Length is required"}, 411)
    if not length.isdecimal() or int(length) > limit:
        return reply({"error": "Submission too large"}, 413)
    body = await request.bytes()
    if len(body) > limit:
        return reply({"error": "Submission too large"}, 413)
    try:
        doc = json.loads(body.decode("utf-8-sig"), object_pairs_hook=unique_fields)
        body = canonical(doc).encode()
        problems = validate(doc)
    except (ValueError, RecursionError, OverflowError):
        return reply({"error": "Invalid submission JSON"}, 400)
    if problems or not (doc["consent"]["numerical_results"] or doc["consent"]["questions_and_responses"]):
        return reply({"error": "Invalid submission or missing consent"}, 422)
    sid = doc["submission_id"]
    digest = sha256(body).hexdigest()
    sql = storage.sql
    # Check new manifests before reserving an ID. A late part can arrive and
    # the client can replay the same manifest. Keep old receipts idempotent.
    if "trace_parts" in doc and not sql.exec("SELECT COUNT(*) AS n FROM runs WHERE id=? AND ready", sid).one().n:
        if not await parts_match(env, sql, doc):
            return reply({"error": "Expected matching private trace parts in submission order."}, 422)
    # Reserve the ID before contacting HF. An interrupted write can be replayed
    # with identical content; different content can never race it into the bucket.
    public = explorer_run(doc) if doc["consent"].get("notice_version") == "team-explorer-v1" else None
    lineage = None
    if public and doc.get("run_id"):
        lineage = sha256(canonical([doc["run_id"], doc["benchmark"], doc["matrix"]]).encode()).hexdigest()
    new_run = sql.exec("INSERT OR IGNORE INTO runs(id,digest,lineage,cells,visible) VALUES(?,?,NULLIF(?,''),?,?)",
                       sid, digest, lineage or "", public["evaluated_cells"] if public else 0, int(public is not None)).rowsWritten
    saved = sql.exec("SELECT digest,ready FROM runs WHERE id=?", sid).one()
    if saved.digest != digest:
        return reply({"error": "Conflicting submission ID"}, 409)
    if new_run:
        archive = reserve_filename(sql, sid, doc["benchmark"]["name"])
    else:
        # Pre-upgrade submissions used the full UUID, even if their receipt was lost.
        sql.exec("INSERT OR IGNORE INTO archive_names(id,filename,stored) VALUES(?,?,?)", sid, f"{sid}.json", saved.ready)
        archive = sql.exec("SELECT filename,stored FROM archive_names WHERE id=?", sid).one()
    receipt = {"submission_id": sid, "filename": archive.filename}
    if doc["schema_version"] in ("1.2", "1.3"):
        receipt["schema_version"] = doc["schema_version"]
    if saved.ready and archive.stored:
        return reply({**receipt, "status": "already_stored"})
    if not await store(env, archive.filename, body, digest):
        return reply({"error": "Conflicting archived content"}, 409)
    def publish():
        sql.exec("UPDATE archive_names SET stored=1 WHERE id=?", sid)
        inserted = sql.exec("UPDATE runs SET ready=1 WHERE id=? AND ready=0", sid).rowsWritten
        if not inserted or not public:
            return inserted
        public["dataset_name"] = public.pop("name")
        summary = canonical(public)
        for pos in range(0, len(summary), 128000):
            sql.exec("INSERT INTO summaries VALUES(?,?,?)", sid, pos, summary[pos:pos+128000])
        if not lineage:
            return inserted
        cells = [sha256(canonical([json.loads(configuration_identity(row)), point]).encode()).hexdigest()
                 for row in doc["numerical_results"] for point in row.get("datapoints", [])]
        for pos in range(0, len(cells), 2048):
            sql.exec("INSERT INTO coverage VALUES(?,?,?)", sid, pos, canonical(cells[pos:pos+2048]))
        sql.exec("""
            INSERT OR IGNORE INTO superseded SELECT r.id FROM runs r JOIN runs s ON r.lineage=s.lineage
            WHERE r.lineage=? AND (r.id=? OR s.id=?) AND r.ready AND s.ready
            AND (s.cells>r.cells OR (s.cells=r.cells AND s.id>r.id)) AND NOT EXISTS (
                SELECT value FROM coverage c, json_each(c.fingerprints) WHERE c.id=r.id
                EXCEPT SELECT value FROM coverage c, json_each(c.fingerprints) WHERE c.id=s.id
            )
        """, lineage, sid, sid)
        return inserted

    inserted = storage.transactionSync(publish)
    return reply({**receipt, "status": "stored" if inserted else "already_stored"}, 201 if inserted else 200)


class SubmissionReceiver(DurableObject):
    async def dispatch(self, incoming):
        request = incoming if isinstance(incoming, Request) else Request(incoming)
        path = urlsplit(request.url).path
        try:
            if not getattr(self, "_initialized", False):
                self.ctx.storage.sql.exec(SCHEMA)
                self._initialized = True
            if path == "/v1/submissions" and request.method == "POST":
                return await submit(request, self.env, self.ctx.storage)
            if path == "/v1/explorer/runs" and request.method == "GET":
                rows = self.ctx.storage.sql.exec(
                    "SELECT s.id,s.data FROM public_runs r JOIN summaries s ON r.id=s.id ORDER BY s.id,s.part")
                runs = []
                for sid, group in groupby(rows.toArray(), key=lambda row: row.id):
                    run = json.loads("".join(row.data for row in group))
                    if "dataset_name" in run:
                        run["name"] = run.pop("dataset_name")
                    else:
                        # Older stored projections appended the submission ID to the dataset label.
                        run["name"] = run["name"].removesuffix(f" \u8def {sid[:8]}").removesuffix(f" \u00b7 {sid[:8]}")
                    runs.append(run)
                return reply({"benchmarks": runs}, public=True)
            return reply({"error": "Unknown endpoint"}, 404)
        except Exception as exc:
            print("Submission service failure:", type(exc).__name__)
            return reply({"error": "Storage temporarily unavailable"}, 503)


class Default(WorkerEntrypoint):
    async def fetch(self, request):
        # Forward the body as a stream. JSON parsing and hashing run inside the DO.
        return await self.env.RECEIVER.getByName("submission-index").dispatch(request.js_object)
