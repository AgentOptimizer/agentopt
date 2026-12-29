"""Persist synthetic connectivity charges before a named search has a filtered space."""
from contextlib import closing, contextmanager
import json
import sqlite3

from ..harness import stable_candidate_label
from ..preflight import Check, CheckState
from ..submission_format import unique_fields
from .base import save_json
from .checkpoint import CheckpointError, acquire_checkpoint_lock, checkpoint_paths, fingerprint


class ProbeJournal:
    """Only an input digest, states and charges go on disk. Never store probe text."""

    def __init__(self, path, workflow, policy):
        self.paths = checkpoint_paths(path)
        self.path = self.paths["checkpoint probes"]
        self.workflow = workflow
        self.policy = policy

    @contextmanager
    def open(self, models):
        if any(stable_candidate_label(c) is None for values in models.values() for c in values):
            raise CheckpointError("Checkpointing needs a stable candidate name before a live probe")
        self.identity = fingerprint(["probe-v1", self.workflow, self.policy, list(models.items())])
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock = acquire_checkpoint_lock(self.paths["checkpoint lock"])
        except (OSError, sqlite3.Error) as exc:
            raise CheckpointError("Cannot acquire the checkpoint lock before live probes") from exc
        with closing(lock):
            self.records = self._load(sum(map(len, models.values())))
            yield self

    def _load(self, count):
        started = self.paths["checkpoint"].exists()
        if not self.path.exists():
            if started:
                raise CheckpointError("No probe history for this checkpoint. Use local preflight with "
                                      "the original filtered models or a new path for live checks.")
            return []
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
            records = doc["checks"]
            if (not isinstance(records, list) or not 0 < len(records) <= count
                    or (started and len(records) != count)
                    or doc["digest"] != fingerprint([self.identity, records])):
                raise ValueError
            for index, record in enumerate(records):
                if record is None and index == len(records) - 1:
                    continue
                if record == [CheckState.FAILED.value, None]:
                    continue  # another probe invalidated this adapter before dispatch
                if not isinstance(record, list) or len(record) != 2 or record[1] is None:
                    raise ValueError
                Check(CheckState(record[0]), "Saved probe", record[1])
            return records
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
            raise CheckpointError("Probe history is damaged or the workflow or candidates changed. "
                                  "Check the original settings before resuming.") from exc

    def reserve(self):
        # A process exit after dispatch must leave a durable unknown charge.
        self.records.append(None)
        self._save()

    def skip(self):
        self.records.append([CheckState.FAILED.value, None])
        self._save()

    def settle(self, check, invalidated):
        self.records[-1] = [check.state.value, check.cost_usd]
        for index in invalidated:
            # A rejected adapter may already have incurred a charge.
            self.records[index][0] = CheckState.FAILED.value
        self._save()

    def _save(self):
        save_json(self.path, {"checks": self.records, "digest": fingerprint([self.identity, self.records])})
