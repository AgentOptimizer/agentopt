"""Durable submission objects for a single receiver writing to a private HF bucket."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID


class BucketConflict(ValueError):
    """The durable archive already has different content for this ID."""


class SubmissionBucket:
    def __init__(self, bucket_id, api=None):
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi()
        self.api = api
        self.bucket_id = bucket_id
        if not api.bucket_info(bucket_id).private:
            raise ValueError("Submission storage requires a private Hugging Face bucket")

    def put(self, submission_id, canonical):
        path = f"submissions/{UUID(submission_id)}.json"
        body = canonical.encode("utf-8")
        if any(self.api.get_bucket_paths_info(self.bucket_id, [path])):
            with TemporaryDirectory() as directory:
                target = Path(directory) / "existing.json"
                self.api.download_bucket_files(self.bucket_id, [(path, target)], raise_on_missing_files=True)
                if target.read_bytes() != body:
                    raise BucketConflict("Submission ID already has different archived content")
            return
        self.api.batch_bucket_files(self.bucket_id, add=[(body, path)])

    def restore(self, database):
        from .submission_api import _receive
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS archive_source (id INTEGER PRIMARY KEY, bucket TEXT NOT NULL)")
            row = db.execute("SELECT bucket FROM archive_source WHERE id=1").fetchone()
            if row is None:
                if db.execute("SELECT 1 FROM submissions LIMIT 1").fetchone():
                    raise ValueError("Use a fresh index database for a new submission bucket")
                db.execute("INSERT INTO archive_source VALUES (1, ?)", (self.bucket_id,))
            elif row[0] != self.bucket_id:
                raise ValueError("This index database belongs to a different bucket")

        # One writer owns the bucket. Rebuild the local index before accepting
        # traffic, including writes whose receipt was lost during a restart.
        with TemporaryDirectory() as directory:
            target = Path(directory) / "submission.json"
            for entry in self.api.list_bucket_tree(self.bucket_id, recursive=True):
                if not entry.path.startswith("submissions/") or not entry.path.endswith(".json"):
                    continue
                self.api.download_bucket_files(self.bucket_id, [(entry.path, target)], raise_on_missing_files=True)
                body = target.read_bytes()
                sid = json.loads(body)["submission_id"]
                if entry.path != f"submissions/{UUID(sid)}.json":
                    raise ValueError("Submission ID does not match the stored object name")
                status, _ = _receive(database, body)
                if status not in (200, 201):
                    raise ValueError(f"Cannot restore {entry.path}: HTTP {status}")
