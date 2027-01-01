"""Durable observation journal for deterministic Gittins continuation.

Only JSON is read from disk (never pickle). The separate SQLite lock is held
for the entire run; the journal itself commits each successful cell separately.
"""

from functools import partial
from fractions import Fraction
import dis
import hashlib
import inspect
import marshal
import os
import json
import math
import re
from contextlib import contextmanager
import sqlite3
from pathlib import Path
from threading import RLock
from types import CodeType, ModuleType
from uuid import UUID, uuid4

from ..harness import ModelHarnessPair
from ..submission_format import unique_fields
from .base import DatapointResult


class CheckpointError(ValueError):
    """A checkpoint problem that can be displayed without provider details."""


class CheckpointInUseError(RuntimeError):
    """Another process currently owns the checkpoint."""


def _finite_number(encoded):
    number = float(encoded)
    if not math.isfinite(number):
        raise ValueError("non-finite checkpoint value")
    return number


def checkpoint_paths(path):
    database = Path(path).resolve()
    lock = Path(str(database) + ".lock")
    paths = {"checkpoint": database, "checkpoint lock": lock}
    for role, base in list(paths.items()):
        for suffix in ("-journal", "-wal", "-shm"):
            paths[role + suffix] = Path(str(base) + suffix)
    paths["checkpoint probes"] = Path(str(database) + ".probes.json")
    return paths


def acquire_checkpoint_lock(path):
    lock = sqlite3.connect(path, timeout=0, isolation_level=None)
    try:
        lock.execute("BEGIN EXCLUSIVE")
    except sqlite3.OperationalError as error:
        lock.close()
        raise CheckpointInUseError("This checkpoint is already in use by another run") from error
    return lock


def validate_checkpoint_path(path):
    """Reject impossible destinations before a live probe without creating any files."""
    try:
        paths = checkpoint_paths(path)
    except TypeError as exc:
        raise TypeError("checkpoint_path must be a file path") from exc
    for parent in paths["checkpoint"].parents:
        if parent.exists():
            if not parent.is_dir():
                raise CheckpointError("The checkpoint path must be under a directory")
            break
    for role, target in paths.items():
        if target.is_symlink() or (target.exists() and (not target.is_file() or target.stat().st_nlink > 1)):
            raise CheckpointError(f"The {role} path must be a regular file without hard links")


def require_distinct_paths(paths):
    seen = []
    for role, path in paths.items():
        for other_role, other in seen:
            if path.resolve() == other.resolve() or (path.exists() and other.exists() and path.samefile(other)):
                raise ValueError(f"Path conflict: {role} and {other_role} must refer to different files")
        seen.append((role, path))


def fingerprint(payload):
    try:
        def typed(value):
            if type(value) is ModelHarnessPair:
                # A plain string with the same label can run different agent code.
                return ["ModelHarnessPair", str(value)]
            if type(value) is tuple:
                return ["tuple", [typed(x) for x in value]]
            if type(value) is list:
                return ["list", [typed(x) for x in value]]
            if type(value) is dict:
                return ["dict", [[typed(k), typed(v)] for k, v in value.items()]]
            if type(value) not in (str, int, float, bool, type(None)):
                raise TypeError("unsupported checkpoint value")
            return [type(value).__name__, value]
        encoded = json.dumps(typed(payload), sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("Checkpoint inputs must be JSON-serializable; use plain dataset and model specifications") from error
    return hashlib.sha256(encoded).hexdigest()


AUTO_CHECKPOINT = object()


def workflow_identity(agent, evaluator):
    """Version the visible Python workflow; external dependencies may be versioned explicitly."""
    def bytecode(code):
        # Exclude source locations so equivalent notebook cells and relocated scripts can resume.
        constants = tuple(bytecode(c) if isinstance(c, CodeType) else c for c in code.co_consts)
        return code.replace(co_consts=constants, co_filename="", co_firstlineno=1, co_linetable=b"")

    # Store each referenced scoring function once. Reserving its slot before
    # descent also gives recursive and mutually recursive helpers stable IDs.
    helpers = []
    helper_ids = {}
    def score_helper(fn):
        if fn not in helper_ids:
            index = helper_ids[fn] = len(helpers)
            helpers.append(None)
            helpers[index] = describe(fn, scoring=True)
        return helper_ids[fn]

    def scoring_bindings(code, namespace):
        """Resolve globals and module attributes without invoking descriptors."""
        module = None
        for op in dis.get_instructions(code):
            if op.opname in ("LOAD_GLOBAL", "LOAD_DEREF") and op.argval in namespace:
                name = op.argval
                value = namespace[name]
            elif module is not None and op.opname in ("LOAD_ATTR", "LOAD_METHOD"):
                name += "." + op.argval
                if op.argval not in vars(module):
                    raise ValueError("supply checkpoint_id for a dynamically resolved scoring dependency")
                value = vars(module)[op.argval]
            else:
                module = None
                continue
            module = value if isinstance(value, ModuleType) else None
            yield name, value
        for nested in code.co_consts:
            if isinstance(nested, CodeType):
                yield from scoring_bindings(nested, namespace)

    def append_only_global(code, name):
        # A plain list used solely as a log does not supply input to the workflow.
        # If the same name is ever read in another way, include its contents.
        instructions = list(dis.get_instructions(code))
        for index, op in enumerate(instructions):
            if op.argval == name and op.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
                following = instructions[index + 1]
                if following.opname not in ("LOAD_ATTR", "LOAD_METHOD") or following.argval != "append":
                    return False
        return all(append_only_global(child, name) for child in code.co_consts if isinstance(child, CodeType))

    def describe(target, scoring=False):
        if isinstance(target, partial):
            return ["partial", describe(target.func, scoring), target.args, target.keywords]
        if inspect.isclass(target):
            classes = []
            for cls in target.__mro__:
                if cls.__module__ == "builtins":
                    classes.append([cls.__module__, cls.__qualname__])
                    continue
                try:
                    source = inspect.getsource(cls)
                except (TypeError, OSError):
                    source = None
                methods = []
                attributes = {}
                for key, member in vars(cls).items():
                    if isinstance(member, (staticmethod, classmethod)):
                        member = member.__func__
                    if inspect.isfunction(member):
                        methods.append([key, describe(member)])
                    elif type(member) is property:
                        accessors = (member.fget, member.fset, member.fdel)
                        methods.append([key, "property", [describe(fn) if fn is not None else None
                                                         for fn in accessors]])
                    elif key not in {"__dict__", "__weakref__", "__module__", "__doc__", "__qualname__",
                                     "__firstlineno__", "__static_attributes__"}:
                        attributes[key] = member
                definition = [cls.__module__, cls.__qualname__, source, methods]
                if attributes:
                    # fingerprint accepts plain data; opaque descriptors or state
                    # take the existing fresh-checkpoint path unless explicitly versioned.
                    definition.append(attributes)
                classes.append(definition)
            return classes
        if inspect.isbuiltin(target):
            return [target.__module__, target.__qualname__]
        if not inspect.isfunction(target):
            raise ValueError("supply checkpoint_id for a callable with runtime state")
        definition = hashlib.sha256(marshal.dumps(bytecode(target.__code__))).hexdigest()
        bindings = inspect.getclosurevars(target)
        captures = {k: v for k, v in bindings.nonlocals.items() if k != "__class__"}
        log_names = {name for name, value in bindings.globals.items()
                     if type(value) is list and append_only_global(target.__code__, name)}
        constants = {k: v for k, v in bindings.globals.items()
                     if k not in log_names and type(v) in (str, bool, int, float, list, tuple, dict, type(None))}
        description = [target.__module__, target.__qualname__, definition, target.__defaults__,
                       target.__kwdefaults__, captures, constants]
        if scoring:
            namespace = {**target.__globals__, **captures}
            dependencies = {}
            for name, value in scoring_bindings(target.__code__, namespace):
                if inspect.isfunction(value):
                    dependencies[name] = score_helper(value)
                    captures.pop(name, None)
                elif isinstance(value, ModuleType) or inspect.isbuiltin(value):
                    constants[name] = (value.__name__ if isinstance(value, ModuleType)
                                       else [value.__module__, value.__qualname__])
                    captures.pop(name, None)
                elif name not in captures and name not in log_names:
                    # Plain values are fingerprinted; opaque runtime state falls back
                    # to the documented explicit-ID/fresh-checkpoint behavior.
                    constants[name] = value
            if dependencies:
                description.append(dependencies)
        return description

    identity = [describe(agent), describe(evaluator, scoring=True), os.environ.get("OPENAI_BASE_URL")]
    if helpers:
        identity.append(helpers)
    return fingerprint(identity)


def default_checkpoint_path(identity):
    return Path.cwd() / ".agentopt_cache" / "checkpoints" / (identity + ".sqlite3")


class EvaluationCheckpoint:
    def __init__(self, path, identity_for_limits, *, limits):
        self.paths = checkpoint_paths(path)
        self.path = self.paths["checkpoint"]
        self.identity = identity_for_limits(*limits)
        self.limits = self.saved_limits = limits
        self.identity_for_limits = identity_for_limits
        self.db = self.lock = None
        self._writes = RLock()
        self._scheduled = {}
        self._dispatched = {}
        self._unknown_on_commit = set()

    def __enter__(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_nlink > 1:
                raise CheckpointError("Checkpoint hard links are not supported; use a single-link file")
            self.lock = acquire_checkpoint_lock(self.paths["checkpoint lock"])
            existed = self.path.exists()
            # Manual receipts can arrive from harness workers. Serialize complete
            # transactions, including callback updates, on this one connection.
            self.db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
            if self.path.stat().st_nlink > 1:
                raise CheckpointError("Checkpoint hard links are not supported")
            if not existed:
                self.db.execute("BEGIN IMMEDIATE")
                try:
                    self.db.execute("CREATE TABLE metadata (id INTEGER PRIMARY KEY, identity TEXT NOT NULL, "
                                    "cell_cap INTEGER NOT NULL, max_spend REAL)")
                    self.db.execute("INSERT INTO metadata VALUES (1, ?, ?, ?)", (self.identity, *self.limits))
                    self.db.execute("CREATE TABLE batches (id INTEGER PRIMARY KEY, arm TEXT NOT NULL, questions TEXT NOT NULL)")
                    self.db.execute("CREATE TABLE cells (batch INTEGER NOT NULL, question INTEGER NOT NULL, data TEXT NOT NULL, PRIMARY KEY (batch, question))")
                    self.db.execute("PRAGMA user_version = 4")
                    self.db.execute("COMMIT")
                except BaseException:
                    self.db.execute("ROLLBACK")
                    raise
            tables = {row[0] for row in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            version = self.db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (4, 5) or not {"metadata", "batches", "cells"} <= tables:
                raise CheckpointError(f"Invalid or legacy checkpoint schema in '{self.path}'; original retained. Use a new path.")
            if (version == 5) != ("failed_attempts" in tables):
                raise CheckpointError("Checkpoint version disagrees with failed-attempt history")
            metadata = self.db.execute("SELECT id, identity, cell_cap, max_spend FROM metadata").fetchmany(2)
            if len(metadata) != 1 or metadata[0][0] != 1:
                raise CheckpointError(f"Missing or ambiguous checkpoint identity in '{self.path}'; original retained")
            self._check_identity(*metadata[0][1:])
            self._lineage = None
            if "submission_lineage" in tables:
                rows = self.db.execute("SELECT id, uuid FROM submission_lineage").fetchmany(2)
                try:
                    if len(rows) != 1 or rows[0][0] != 1 or str(UUID(rows[0][1])) != rows[0][1]:
                        raise ValueError
                except (TypeError, ValueError, AttributeError):
                    raise CheckpointError("Invalid checkpoint submission lineage") from None
                self._lineage = rows[0][1]
            self.db.execute("PRAGMA synchronous = FULL")
            self.failed_spend = Fraction(0)
            self.unmeasured_attempts = 0
            if version == 5:
                if not self.db.execute("SELECT 1 FROM failed_attempts LIMIT 1").fetchone():
                    raise CheckpointError("Missing checkpoint failed-attempt history")
                for attempt, amount, unknown in self.db.execute("SELECT id, charge, unmeasured FROM failed_attempts"):
                    try:
                        # Accept the writer's rational and older decimal forms.
                        # Bound exponents before Fraction allocates powers of ten.
                        if (not isinstance(attempt, str) or not attempt
                                or not re.fullmatch(r"[0-9]+(?:/[0-9]+|(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,3})?)", amount)):
                            raise ValueError
                        charge = Fraction(amount)
                        self.failed_spend += charge
                        if not math.isfinite(self.failed_spend) or unknown not in (0, 1):
                            raise ValueError
                    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                        raise CheckpointError("Invalid failed-attempt charge") from None
                    self.unmeasured_attempts += unknown
            self.saved_cells = self.db.execute("SELECT COUNT(*) FROM cells").fetchone()[0]
            self.saved_batches = self.db.execute("SELECT COUNT(*) FROM batches").fetchone()[0]
            self.batch_index = 0
            return self
        except BaseException as error:
            self.__exit__(None, None, None)
            if isinstance(error, (sqlite3.Error, OSError)):
                raise CheckpointError(f"Cannot open/read checkpoint '{self.path}'. Check the file and permissions; the checkpoint has not been replaced.") from error
            raise

    def submission_run_id(self):
        # A crash during migration must leave either the old journal or a
        # complete lineage. Never silently replace an existing, damaged ID.
        if self._lineage is None:
            run_id = str(uuid4())
            with self._operation("write submission lineage"), self.db:
                self.db.execute("BEGIN IMMEDIATE")
                self.db.execute("CREATE TABLE submission_lineage (id INTEGER PRIMARY KEY, uuid TEXT NOT NULL)")
                self.db.execute("INSERT INTO submission_lineage VALUES (1, ?)", (run_id,))
            self._lineage = run_id
        return self._lineage

    def _check_identity(self, stored_identity, old_cells, old_spend):
        if type(old_cells) is not int or old_cells < 1 or (
            old_spend is not None and (type(old_spend) is not float or not math.isfinite(old_spend) or old_spend <= 0)
        ):
            raise CheckpointError("Invalid checkpoint budget metadata")
        self.saved_limits = (old_cells, old_spend)
        expected = self.identity if self.saved_limits == self.limits else self.identity_for_limits(*self.saved_limits)
        if stored_identity != expected:
            raise CheckpointError("Checkpoint setup differs: check dataset, models, seed, workflow and algorithm settings.")
        cells, spend = self.limits
        if cells < old_cells or (spend is not None and (old_spend is None or spend < old_spend)):
            raise CheckpointError("Checkpoint budget limits may only increase; keep or raise both total limits")

    def _save_extended_limits(self):
        # Called after static validation and deterministic replay of all saved manifests.
        with self._operation("update"):
            self.db.execute("UPDATE metadata SET identity=?, cell_cap=?, max_spend=? WHERE id=1",
                            (self.identity, *self.limits))
        self.saved_limits = self.limits

    def __exit__(self, *_):
        with self._writes:
            if self.db is not None:
                self.db.close()
        if self.lock is not None:
            self.lock.close()

    @contextmanager
    def _operation(self, action):
        try:
            with self._writes:
                yield
        except (sqlite3.Error, OSError) as error:
            raise CheckpointError(
                f"Cannot {action} checkpoint '{self.path}'. Existing saved cells are retained; "
                "in-flight work not committed to disk may need to run again."
            ) from error

    def validate(self, *, names, questions, score_bounds, prices, warm_cells=0):
        """Check the entire journal before any new evaluation is dispatched."""
        from ..evaluation import call_totals
        from ..model_price import compute_price
        with self._operation("read"):
            batches = self.db.execute("SELECT id, arm, questions FROM batches ORDER BY id").fetchall()
            rows = self.db.execute("SELECT batch, question, data FROM cells").fetchall()
            has_reservations = self.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='warm_inflight'"
            ).fetchone()
            self.parallel_warm_history = bool(has_reservations)
            reserved = {row[0] for row in self.db.execute("SELECT batch FROM warm_inflight")} if has_reservations else set()
        try:
            manifests = {}
            for expected, (batch, arm, encoded) in enumerate(batches, 1):
                ids = json.loads(encoded)
                if batch != expected or arm not in names or not isinstance(ids, list) or not ids:
                    raise ValueError("invalid batch identity")
                if any(type(q) is not int or not 0 <= q < questions for q in ids) or len(set(ids)) != len(ids):
                    raise ValueError("invalid batch question indices")
                manifests[batch] = (arm, ids)
            seen, counts = set(), {}
            for batch, question, encoded in rows:
                arm, ids = manifests[batch]
                if type(question) is not int or question not in ids or (arm, question) in seen:
                    raise ValueError("invalid or duplicate cell identity")
                seen.add((arm, question))
                counts[batch] = counts.get(batch, 0) + 1
                item = json.loads(encoded, object_pairs_hook=unique_fields,
                                  parse_float=_finite_number, parse_constant=_finite_number)
                if "transcript" in item or "workflow_trace" in item:
                    events, steps = item.get("workflow_trace", []), item.get("transcript", [])
                    if ("shared_text" not in item or not isinstance(events, list) or not isinstance(steps, list)
                            or any(not isinstance(e, dict) or not isinstance(e.get("event"), str) or not e["event"]
                                   for e in events)
                            or any(not isinstance(step, dict) or not {"role", "model", "output"} <= step.keys()
                                   for step in steps)):
                        raise ValueError("invalid shared trace")
                if "shared_text" in item:
                    pair = item["shared_text"]
                    trace = item.get("workflow_trace") or item.get("transcript")
                    if not (isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                            and (isinstance(pair[1], str) or (pair[1] is None and trace))):
                        raise ValueError("invalid checkpoint question and response")
                raw = item["datapoint"]
                dp = DatapointResult.model_validate(raw)
                if type(raw["datapoint_index"]) is not int or dp.datapoint_index != question:
                    raise ValueError("cell index does not match batch")
                for value in (item["cost"], item["charge"], raw["score"], raw["latency_seconds"]):
                    if type(value) not in (int, float) or not math.isfinite(value):
                        raise ValueError("non-finite observation")
                if item["cost"] < 0 or item["charge"] < 0 or dp.latency_seconds < 0 or not score_bounds[0] <= dp.score <= score_bounds[1]:
                    raise ValueError("observation outside valid bounds")
                if not dp.input_tokens and not dp.output_tokens and not dp.calls:
                    raise ValueError("missing token usage")
                for field in ("input_tokens", "output_tokens"):
                    if any(not isinstance(k, str) or type(v) is not int or v < 0 for k, v in raw[field].items()):
                        raise ValueError("invalid token usage")
                cost = compute_price(dp.input_tokens, dp.output_tokens, custom_prices=prices)
                if dp.calls:
                    inputs, outputs, measured, charge = call_totals(dp.calls, prices)
                    if any(c.source == "proxy" for c in dp.calls) and any(
                        c.source == "manual" and not c.unproxied for c in dp.calls
                    ):
                        raise ValueError("conflicting measurement sources")
                    # A failed proxy retry may leave an extra zero-only model in get_usage().
                    def matches(total, reported):
                        return total == reported or (
                            dp.calls[0].source == "proxy" and
                            all(reported.get(k) == v for k, v in total.items()) and
                            not any(v for k, v in reported.items() if k not in total)
                        )
                    if not matches(inputs, dp.input_tokens) or not matches(outputs, dp.output_tokens):
                        raise ValueError("reported tokens do not match totals")
                    if charge is None or not math.isclose(charge, item["charge"], abs_tol=1e-12):
                        raise ValueError("charge does not match reported calls")
                    cost = measured
                if dp.deployment_cost_usd is not None and not math.isclose(dp.deployment_cost_usd, item["cost"], abs_tol=1e-12):
                    raise ValueError("inconsistent deployment cost")
                if cost is None or not math.isclose(item["cost"], cost, rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError("cost does not match token usage")
                if item["charge"] > item["cost"] + 1e-12:
                    raise ValueError("charge exceeds recorded token cost")
            # Parallel warm-up reserves deterministic singleton manifests before
            # dispatch. Only an interrupted warm prefix can have holes.
            if reserved and (len(batches) > warm_cells
                             or any(k not in manifests or len(manifests[k][1]) != 1 or k in counts for k in reserved)):
                raise ValueError("invalid parallel warm-up reservation")
            if any(counts.get(batch, 0) != len(ids) for batch, (_, ids) in manifests.items()
                   if batch < len(batches) and batch not in reserved):
                raise ValueError("incomplete non-terminal batch")
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            # Validation exceptions can include private text from a malformed cell.
            raise CheckpointError(f"Invalid checkpoint contents in '{self.path}'. The original file is retained; use a valid checkpoint or a new path.") from None

        if self.saved_limits != self.limits and not batches:
            self._save_extended_limits()

    def begin_batch(self, arm, questions):
        with self._operation("read/write"):
            self.batch_index += 1
            encoded = json.dumps(questions)
            row = self.db.execute("SELECT arm, questions FROM batches WHERE id=?", (self.batch_index,)).fetchone()
            if row is not None and row != (arm, encoded):
                raise CheckpointError(f"Checkpoint evaluation order differs in '{self.path}'; use a new checkpoint path")
            if self.saved_limits != self.limits and self.batch_index == self.saved_batches:
                self._save_extended_limits()
            if row is None:
                self.db.execute("INSERT INTO batches VALUES (?, ?, ?)", (self.batch_index, arm, encoded))
            saved = {question: json.loads(data) for question, data in self.db.execute(
                "SELECT question, data FROM cells WHERE batch=?", (self.batch_index,))}
            # Parallel warm-up can plan several batches before the first worker
            # starts. Keep unstarted slots in memory, without a charge marker.
            for question in questions:
                if question not in saved:
                    self._scheduled[arm, question] = self.batch_index
            return saved

    def reserve_warm_cell(self, batch):
        # Old journals need no migration. Create the extension only for a
        # parallel run. Inserting a cell retires its reservation atomically.
        with self._operation("reserve warm cell"):
            if not getattr(self, "_warm_table_ready", False):
                self.db.execute("CREATE TABLE IF NOT EXISTS warm_inflight (batch INTEGER PRIMARY KEY)")
                self.db.execute("CREATE TRIGGER IF NOT EXISTS warm_cell_saved AFTER INSERT ON cells "
                                "BEGIN DELETE FROM warm_inflight WHERE batch=NEW.batch; END")
                self._warm_table_ready = True
            self.db.execute("INSERT OR IGNORE INTO warm_inflight VALUES (?)", (batch,))

    def start_attempt(self, attempt_id, arm, question):
        """Only mark dispatched work. A reservation alone has not spent anything."""
        batch = self._scheduled.pop((arm, question), None)
        if batch is None:
            raise CheckpointError("Checkpoint cell was not scheduled")
        key = batch, question
        with self._writes:
            if key in self._dispatched or attempt_id in self._dispatched.values():
                raise CheckpointError("Checkpoint cell already dispatched")
            # Use the existing v5 ledger so earlier readers also stop at an
            # unresolved charge after a hard exit. Each run has unique attempt IDs.
            self.save_failed_attempt(attempt_id, 0, True)
            self._dispatched[key] = attempt_id

    def note_receipt(self, attempt_id, charge):
        """Record a lower bound until the cell or its failure commits."""
        with self._operation("record receipt"):
            if attempt_id not in self._dispatched.values():
                return  # A post-commit interruption must not bill a cell twice.
            updated = self.db.execute(
                "UPDATE failed_attempts SET charge=? WHERE id=? AND unmeasured=1",
                (str(charge), attempt_id),
            )
            if not updated.rowcount:
                raise CheckpointError("Missing pending checkpoint charge")

    def keep_unknown_on_commit(self, attempt_id):
        # A completed cell can include an unpriced retry. The known charge
        # moves to cells while this separate unknown flag survives.
        self._unknown_on_commit.add(attempt_id)

    def _settle_attempt(self, attempt_id, charge, unmeasured):
        if charge or unmeasured:
            changed = self.db.execute("UPDATE failed_attempts SET charge=?,unmeasured=? WHERE id=?",
                                      (str(charge), int(unmeasured), attempt_id))
        else:
            changed = self.db.execute("DELETE FROM failed_attempts WHERE id=?", (attempt_id,))
            # An empty v5 table means damaged history to older readers.
            if not self.db.execute("SELECT 1 FROM failed_attempts LIMIT 1").fetchone():
                self.db.execute("DROP TABLE failed_attempts")
                self.db.execute("PRAGMA user_version = 4")
        if not changed.rowcount:
            raise CheckpointError("Missing pending checkpoint charge")

    def save_failed_attempt(self, attempt_id, charge, unmeasured):
        """Commit a billed attempt without marking its question complete."""
        with self._operation("write failed-attempt charge"):
            key = next((key for key, value in self._dispatched.items() if value == attempt_id), None)
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                if key is not None:
                    self._settle_attempt(attempt_id, charge, unmeasured)
                else:
                    self.db.execute("CREATE TABLE IF NOT EXISTS failed_attempts "
                                    "(id TEXT PRIMARY KEY, charge TEXT NOT NULL, unmeasured INTEGER NOT NULL)")
                    self.db.execute("INSERT INTO failed_attempts VALUES (?, ?, ?)",
                                    (attempt_id, str(charge), int(unmeasured)))
                    # Older readers cannot enforce budgets against this additional spend.
                    self.db.execute("PRAGMA user_version = 5")
            if key is not None:
                del self._dispatched[key]

    def save_cell(self, question, data):
        self.save_cell_at(self.batch_index, question, data)

    def save_cell_at(self, batch, question, data):
        key = batch, question
        with self._operation("write"):
            attempt_id = self._dispatched.get(key)
            encoded = json.dumps(data, allow_nan=False)
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                self.db.execute("INSERT INTO cells VALUES (?, ?, ?)", (batch, question, encoded))
                if attempt_id is not None:
                    self._settle_attempt(attempt_id, 0, attempt_id in self._unknown_on_commit)
            if attempt_id is not None:
                del self._dispatched[key]
                self._unknown_on_commit.discard(attempt_id)
