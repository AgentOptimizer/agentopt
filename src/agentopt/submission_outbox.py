"""Durable, per-user delivery of explicitly shared benchmark snapshots."""
from contextlib import closing
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from .submission_client import SubmissionUploadError, https_endpoint, upload_submission
from .submission_format import unique_fields, validate


def _database():
    return Path.home() / ".agentopt" / "outbox" / "pending.sqlite3"


def _snapshot_digest(doc):
    # An export gets a fresh envelope and elapsed time, even for a read-only resume.
    stable = {k: v for k, v in doc.items() if k not in ("submission_id", "created_at")}
    stable["run"] = {k: v for k, v in doc["run"].items() if k not in ("selection_wall_time_seconds", "stop_reason")}
    encoded = json.dumps(stable, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _previous_export(doc, digest, paths):
    # Before snapshot tracking, the saved JSON was the only durable copy of the ID.
    # Replaying that same envelope lets even an older receiver acknowledge it idempotently.
    for path in paths:
        try:
            old = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
            if (old["run_id"] == doc["run_id"] and old["run"]["evaluated_cells"] == doc["run"]["evaluated_cells"]
                    and _snapshot_digest(old) == digest and not validate(old)):
                return old
        except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
            continue
    return doc


def _checkpoint_envelope(db, destination, doc, digest, previous_files):
    db.execute("""CREATE TABLE IF NOT EXISTS checkpoint_exports (
        destination TEXT NOT NULL, digest TEXT NOT NULL, header TEXT NOT NULL,
        PRIMARY KEY (destination, digest))""")
    lookup = "SELECT header FROM checkpoint_exports WHERE destination=? AND digest=?"
    key = (destination, digest)
    row = db.execute(lookup, key).fetchone()
    if row is None:
        # Search older local archives without holding SQLite's write lock.
        doc = _previous_export(doc, digest, previous_files)
        header = {k: doc[k] for k in ("submission_id", "created_at", "run")}
        inserted = db.execute("INSERT INTO checkpoint_exports(destination,digest,header) VALUES(?,?,?) "
                              "ON CONFLICT(destination,digest) DO NOTHING", (*key, json.dumps(header)))
        if inserted.rowcount:
            return doc, True  # The caller inserts the pending delivery in this transaction.
        row = db.execute(lookup, key).fetchone()
    header = json.loads(row[0], object_pairs_hook=unique_fields)
    if not isinstance(header, dict) or header.keys() != {"submission_id", "created_at", "run"}:
        raise ValueError("Invalid checkpoint export header")
    restored = {**doc, **header}
    if validate(restored) or _snapshot_digest(restored) != digest:
        raise ValueError("Invalid checkpoint export header")
    return restored, False


def enqueue_submission(doc, *, endpoint=None, port=None, checkpoint=False, save_local=None, previous_files=()):
    """Queue a delivery. Unchanged checkpoint exports reuse the original envelope and return False."""
    if endpoint is not None:
        destination = https_endpoint(endpoint)
    elif type(port) is int and 1 <= port <= 65535:
        destination = str(port)  # Explicit loopback test receiver.
    else:
        raise ValueError("An upload destination is required")
    database = _database()
    digest = None
    if checkpoint and doc.get("run_id") and doc["run"]["evaluated_cells"] > 0:
        digest = _snapshot_digest(doc)
    queued = True
    save_attempted = False
    try:
        database.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS pending (
                destination TEXT NOT NULL, id TEXT NOT NULL, payload TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0, due REAL NOT NULL DEFAULT 0,
                rejection TEXT, PRIMARY KEY (destination, id))""")
            if digest is not None:
                doc, queued = _checkpoint_envelope(db, destination, doc, digest, previous_files)
            if queued:
                key = (destination, doc["submission_id"])
                payload = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
                db.execute("INSERT INTO pending(destination,id,payload) VALUES(?,?,?) "
                           "ON CONFLICT(destination,id) DO NOTHING", (*key, payload))
                if db.execute("SELECT payload FROM pending WHERE destination=? AND id=?", key).fetchone()[0] != payload:
                    raise ValueError("Conflicting queued content for this submission ID")
            # Never overwrite a recoverable local export with conflicting data.
            # A failed local save rolls back the outbox and checkpoint entry.
            if save_local is not None:
                save_attempted = True
                save_local(doc)
    except (OSError, sqlite3.Error):
        if save_local is not None and not save_attempted:
            save_local(doc)  # Keep the recoverable local export even if the outbox is unavailable.
        raise
    resume_pending()
    return queued


def _launch(database):
    options = ({"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
               if os.name == "nt" else {"start_new_session": True})
    return subprocess.Popen(
        [sys.executable, "-m", "agentopt.submission_outbox", str(database)],
        cwd=Path(__file__).resolve().parents[1], stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True, **options,
    )


def resume_pending():
    """Wake delivery on an upload-enabled launch, even if this run adds nothing."""
    database = _database()
    try:
        if database.is_file():
            with closing(sqlite3.connect(database)) as db:
                if db.execute("SELECT 1 FROM pending WHERE rejection IS NULL LIMIT 1").fetchone():
                    _launch(database)
    except (OSError, sqlite3.Error) as exc:
        logging.getLogger(__name__).warning("Could not start background upload; will retry on next launch: %s", exc)


def _deliver(db, row):
    destination, sid, payload, attempts = row
    key = (destination, sid)
    try:
        document = json.loads(payload, object_pairs_hook=unique_fields)
        if not isinstance(document, dict) or document.get("submission_id") != sid:
            raise ValueError("Queued submission ID differs from its payload")
        target = {"port": int(destination)} if destination.isdecimal() else {"endpoint": destination}
        upload_submission(document, **target)
    except SubmissionUploadError as exc:
        if exc.retryable:
            delay = min(300, 2 ** min(attempts + 1, 9))
            db.execute("UPDATE pending SET attempts=attempts+1, due=? WHERE destination=? AND id=?",
                       (time.time() + delay, *key))
            return
        rejection = str(exc)
    except ValueError as exc:
        rejection = str(exc)
    except (OverflowError, RecursionError):
        rejection = "Queued submission exceeds representable field limits"
    else:
        # Both a fresh receipt and an already-stored receipt confirm this exact ID.
        db.execute("DELETE FROM pending WHERE destination=? AND id=?", key)
        return
    db.execute("UPDATE pending SET rejection=? WHERE destination=? AND id=?", (rejection, *key))


def drain(database):
    # This separate SQLite lock is released by the OS on exit, including crashes.
    # The foreground can always enqueue while a worker is waiting on the network.
    with closing(sqlite3.connect(database.with_suffix(".lock"), timeout=0)) as lock, \
            closing(sqlite3.connect(database, isolation_level=None)) as db:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                return
            raise
        while True:
            next_job = db.execute("SELECT rowid,due FROM pending WHERE rejection IS NULL "
                                  "ORDER BY due,rowid LIMIT 1").fetchone()
            if next_job is None:
                # Serialize worker exit with enqueue: either we see the new row,
                # or its producer starts a successor after we release the lock.
                db.execute("BEGIN IMMEDIATE")
                if not db.execute("SELECT 1 FROM pending WHERE rejection IS NULL LIMIT 1").fetchone():
                    lock.rollback()
                    db.commit()
                    return
                db.commit()
                continue
            rowid, due = next_job
            wait = due - time.time()
            if wait > 0:
                time.sleep(min(wait, 5))
                continue
            row = db.execute("SELECT destination,id,payload,attempts FROM pending WHERE rowid=?", (rowid,)).fetchone()
            _deliver(db, row)


if __name__ == "__main__":
    drain(Path(sys.argv[1]))
