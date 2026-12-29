"""Run the six-question BIRD MAC-SQL pilot against the AgentOpt test receiver."""
import argparse
import asyncio
from collections import defaultdict
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import replace
from decimal import Decimal
import hashlib
from itertools import count, islice
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from time import monotonic
from uuid import uuid4

from agentopt import ModelSelector, SharingOptions, record_trace_event
from agentopt.model_selection.base import save_json
from agentopt.model_selection.gittins import DEFAULT_GITTINS_BATCH_SIZE
from agentopt.proxy.models import CallRecord
from agentopt.sharing_preferences import add_sharing_arguments, cli_sharing
from agentopt.submission_client import PILOT_SUBMISSION_URL, PUBLIC_NOTICE
from agentopt.submission_outbox import enqueue_submission, resume_pending
from agentopt.workflow_trace import existing_output_directory

QUESTION_IDS = ("4", "40", "126", "219", "297", "388")
HAIKU, LUNA, QWEN, OSS = "Claude Haiku 5.5", "GPT-5.6 Luna", "Qwen3 Next 80B A3B", "gpt-oss-20b"
MODELS = {"selector": [QWEN, LUNA], "decomposer": [HAIKU, OSS], "refiner": [HAIKU]}
IDS = {HAIKU: "us.anthropic.claude-haiku-5-5", LUNA: "us.openai.gpt-5.6-luna",
       QWEN: "qwen.qwen3-next-80b-a3b", OSS: "openai.gpt-oss-20b-1:0"}
# Standard US, short context, on-demand USD per million tokens.
PRICES = {m: {"input_price": i, "output_price": o} for m, i, o in
          [(HAIKU, .11, .55), (LUNA, .22, 1.32), (QWEN, .15, 1.20), (OSS, .07, .30)]}
NAME = "BIRD Mini-Dev - MAC-SQL - four-model Bedrock pilot"
FIRST100_BUDGET_USD = 10
# Preserve the original cell identity across changes to scheduling and CLI prompts.
# Bump this when the pilot changes how it evaluates or scores a cell.
CELL_REVISION = "8bb8a8fde59d7a963b5eeb940c0dd94ca17aabd5e7b02dfcca59a59ad6382a90"


class CallBudget:
    """Reserve a single Bedrock request before dispatch, including across restarts."""
    def __init__(self, path, dollars):
        self.path = path
        self.limit = int(Decimal(str(dollars)) * 1_000_000_000)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS charges (id INTEGER PRIMARY KEY, nanodollars INTEGER NOT NULL)")

    @staticmethod
    def cost(model, inputs, outputs):
        prices = PRICES[model]
        return int(1000 * (Decimal(str(prices["input_price"])) * inputs
                           + Decimal(str(prices["output_price"])) * outputs))

    def reserve(self, model, messages, max_output_tokens):
        # Text only. Reserve at least the workflow's entire input window and allow
        # for message framing, even when the actual prompt is substantially shorter.
        size = sum(32 + len(m["content"].encode("utf8")) for m in messages)
        upper = self.cost(model, max(16384, size + 1024), max_output_tokens)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            used, = db.execute("SELECT COALESCE(SUM(nanodollars), 0) FROM charges").fetchone()
            if used + upper > self.limit:
                raise RuntimeError("Bedrock budget cannot cover the next request. Completed cells are checkpointed.")
            return db.execute("INSERT INTO charges(nanodollars) VALUES (?)", (upper,)).lastrowid

    def settle(self, reservation, model, inputs, outputs):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE charges SET nanodollars=? WHERE id=?",
                       (self.cost(model, inputs, outputs), reservation))

    def can_fund_batch(self, pools, batch_size):
        # One selector, one decomposer and up to two refiner calls per question.
        # Reserve at the largest supported short prompt and generation budget in this workflow.
        per_role = {role: max(self.cost(m, 16384, 2400) for m in candidates)
                    for role, candidates in pools.items()}
        worst_cell = per_role["selector"] + per_role["decomposer"] + 2 * per_role["refiner"]
        with closing(sqlite3.connect(self.path)) as db:
            used, = db.execute("SELECT COALESCE(SUM(nanodollars), 0) FROM charges").fetchone()
        return self.limit - used >= worst_cell * batch_size


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class BedrockUsage:
    """Attribute boto3 usage to AgentOpt tracking sessions across worker threads."""
    def __init__(self):
        self.scope = ContextVar("bedrock_cell")
        self.records = []
        self.saved_latency = {}

    def start(self):
        pass

    def stop(self):
        pass

    @contextmanager
    def track(self, *, data_id, combo_id):
        token = self.scope.set((data_id, combo_id))
        try:
            yield
        finally:
            self.scope.reset(token)

    def record(self, call, cached=False):
        data, combo = self.scope.get()
        self.records.append(CallRecord(data, combo, call["role"], call["model"], call["input_tokens"],
                                       call["output_tokens"], call["seconds"], "bedrock:Converse", cached=cached,
                                       response_body={"content": call.get("output")}))

    def get_records(self):
        return list(self.records)

    def get_usage(self, *, data_id=None, combo_id=None):
        totals = defaultdict(lambda: [0, 0])
        for r in self.records:
            if (data_id is None or data_id == r.data_id) and (combo_id is None or combo_id == r.combo_id):
                totals[r.model][0] += r.prompt_tokens
                totals[r.model][1] += r.completion_tokens
        return totals

    def get_cached_latency(self, *, data_id):
        return self.saved_latency.get(data_id, 0)


class Observations:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS cells
                       (workflow TEXT, question_id TEXT, configuration TEXT, record TEXT NOT NULL,
                        PRIMARY KEY (workflow, question_id, configuration))""")
            db.execute("""CREATE TABLE IF NOT EXISTS bedrock_calls
                       (workflow TEXT NOT NULL, question_id TEXT NOT NULL, configuration TEXT NOT NULL,
                        attempt_id TEXT NOT NULL, call_index INTEGER NOT NULL, role TEXT NOT NULL,
                        model TEXT NOT NULL, request_id TEXT, server_latency_ms INTEGER,
                        PRIMARY KEY (attempt_id, call_index))""")

    def record_call(self, key, attempt_id, index, role, model, response):
        """Save the provider metric immediately, even if a later role or scoring fails."""
        latency_ms = (response.get("metrics") or {}).get("latencyMs")
        if type(latency_ms) is not int or latency_ms < 0:
            latency_ms = None
        request_id = response.get("ResponseMetadata", {}).get("RequestId")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""INSERT INTO bedrock_calls
                       (workflow, question_id, configuration, attempt_id, call_index, role,
                        model, request_id, server_latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                       (*key, attempt_id, index, role, model, request_id, latency_ms))
        return latency_ms

    def read(self, key):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT record FROM cells WHERE workflow=? AND question_id=? AND configuration=?", key).fetchone()
        return json.loads(row[0]) if row else None

    def write(self, key, record):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO cells VALUES (?,?,?,?)", (*key, json.dumps(record, ensure_ascii=False)))

    @contextmanager
    def exclusive_run(self):
        # If another process is using this ledger, fail before either pays twice for a cell.
        with closing(sqlite3.connect(str(self.path) + ".lock", timeout=0)) as lock:
            try:
                lock.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as error:
                raise RuntimeError("Another pilot is using this observation ledger.") from error
            yield


# SQLite can flatten the repeated cohort CTE into a scan of schools for
# every qualifying row. Pin the plan hint to the verified BIRD reference
# text, never to a question number or to SQL generated by the model.
_COHORT_SQL_SHA256 = "48813dfdf8a092df3980e80d04009e8bc6c3b00879867ed938dc1433afd02bac"


def _scoring_reference(reference):
    if (reference.db_id != "california_schools" or sqlite3.sqlite_version_info < (3, 35, 0)
            or hashlib.sha256(reference.sql.encode("utf8")).hexdigest() != _COHORT_SQL_SHA256):
        return reference
    # The cohort is a deterministic projection and filter. Computing it once
    # leaves every selected column, join, comparison and set operation intact.
    return replace(reference, sql=reference.sql.replace("WITH cohort AS (", "WITH cohort AS MATERIALIZED (", 1))


def make_agent(rows, sql_tools, client, model_ids, usage, archive, version, budget):
    from examples.selection.macsql.agentopt_benchmark import bind_benchmark
    from examples.selection.macsql.reference_core import ModelReply, WorkflowConfig
    from examples.selection.macsql.context import ContextPolicy

    class MacSQL:
        def __init__(self, models):
            self.models = models

        def run(self, qid):
            key = (version, qid, json.dumps(self.models, sort_keys=True))
            observation = archive.read(key)
            if observation is not None:
                for event in observation.get("workflow_trace", []):
                    record_trace_event(event)
                for call in observation["calls"]:
                    usage.record(call, cached=True)
                data_id, _ = usage.scope.get()
                usage.saved_latency[data_id] = observation["workflow_seconds"]
                return observation

            events = []

            def trace(event):
                record_trace_event(event)
                events.append(json.loads(json.dumps(event, ensure_ascii=False, allow_nan=False)))

            calls = []
            attempt_id = str(uuid4())
            call_numbers = count(1)

            def converse(*, role, model, messages, max_output_tokens):
                request = {"modelId": model_ids[model], "inferenceConfig": {"maxTokens": max_output_tokens},
                           "messages": [{"role": m["role"], "content": [{"text": m["content"]}]}
                                        for m in messages if m["role"] != "system"]}
                system = [{"text": m["content"]} for m in messages if m["role"] == "system"]
                if system:
                    request["system"] = system
                reservation = budget.reserve(model, messages, max_output_tokens) if budget else None
                start = monotonic()
                response = client.converse(**request)
                seconds = monotonic() - start
                server_ms = archive.record_call(key, attempt_id, next(call_numbers), role, model, response)
                tokens = response["usage"]
                inputs, outputs = tokens["inputTokens"], tokens["outputTokens"]
                if any(type(n) is not int or n < 0 for n in (inputs, outputs)):
                    raise ValueError("Invalid Bedrock token usage")
                if budget:
                    budget.settle(reservation, model, inputs, outputs)
                call = dict(role=role, model=model, input_tokens=inputs, output_tokens=outputs,
                            seconds=seconds, server_latency_ms=server_ms, stop_reason=response["stopReason"],
                            request_id=response.get("ResponseMetadata", {}).get("RequestId", ""))
                text = "".join(b["text"] for b in response["output"]["message"]["content"] if "text" in b)
                call["output"] = text
                calls.append(call)
                usage.record(call)
                if response["stopReason"] != "end_turn":
                    from examples.selection.macsql.reference_core import RoleOutputError
                    raise RoleOutputError("Incomplete Bedrock response: " + response["stopReason"])
                return ModelReply(text, inputs, outputs, response_id=call["request_id"])

            config = WorkflowConfig(sql_tools, converse, context=ContextPolicy(input_budget=14000, context_window=16384),
                                    schema_retrieval=True, value_lookup=True, trace=trace)
            agent, score = bind_benchmark(lambda models, q: config, sql_tools, trace)
            question, reference = rows[qid]
            start = monotonic()
            # The SDK executes synchronous agents in worker threads. Each cell's
            # MAC-SQL coroutine calls the blocking boto3 Converse API internally.
            answer = asyncio.run(agent(self.models).run(question))
            elapsed = monotonic()-start
            if not calls:
                raise RuntimeError(f"Question {qid} ended without a measured Bedrock request")
            value = score(_scoring_reference(reference), answer)
            server_times = [c["server_latency_ms"] for c in calls]
            server_seconds = None if None in server_times else sum(server_times) / 1000
            cost = sum((PRICES[c["model"]]["input_price"]*c["input_tokens"] +
                        PRICES[c["model"]]["output_price"]*c["output_tokens"])/1_000_000 for c in calls)
            observation = dict(question_id=qid, db_id=question.db_id, question=question.question,
                               configuration=self.models, status=answer.status, sql=answer.sql,
                               score=value, calls=calls, workflow_seconds=elapsed, cost_usd=cost,
                               attempt_id=attempt_id, cumulative_llm_server_seconds=server_seconds)
            observation["workflow_trace"] = events
            archive.write(key, observation)
            return observation

    return MacSQL


def prepare(workflow_root, data_dir, metadata, question_ids, model_ids, mode):
    sys.path.insert(0, str(workflow_root.resolve()))
    from examples.selection.macsql.dataset import load_bird_jsonl
    from examples.selection.macsql.fetch_bird import sha256
    from examples.selection.macsql.metadata import load_metadata
    from examples.selection.macsql.tools import SQLiteTools, ToolLimits
    from examples.selection.macsql import agentopt_benchmark
    src = Path(agentopt_benchmark.__file__).parent
    lock = json.loads((data_dir / "source-lock.json").read_text(encoding="utf8"))
    annotations = data_dir / "mini_dev_sqlite.jsonl"
    if sha256(annotations) != lock["annotations_sha256"]:
        raise ValueError("BIRD annotations do not match source-lock.json")
    paths = {db: data_dir / spec["path"] for db, spec in lock["databases"].items()}
    rows = {q.question_id: (q, ref) for q, ref in load_bird_jsonl(annotations, paths, question_ids=question_ids)}
    for db in {q.db_id for q, _ in rows.values()}:
        if sha256(paths[db]) != lock["databases"][db]["sha256"]:
            raise ValueError(f"BIRD database checksum mismatch: {db}")
    version = digest([mode, lock, sha256(metadata), CELL_REVISION, model_ids, PRICES,
                      {p.name: sha256(p) for p in sorted(src.glob("*.py"))}])
    return rows, SQLiteTools(paths, ToolLimits(timeout_seconds=30), metadata=load_metadata(metadata)), version


def _pilot_sharing(choice, rows):
    def question(qid):
        return rows[qid][0].question

    def sql(record):
        return record["sql"]

    class PilotSharing(SharingOptions):
        @property
        def _checkpoint_text_policy(self):
            # prepare() binds the exact annotation snapshot to the workflow
            # version. Only this fixed pair of extractors can reuse its text.
            if self.questions_and_responses and self.question_text is question and self.response_text is sql:
                return "bird-question-sql-v1"
            return None

    return PilotSharing(choice.numerical_results, choice.questions_and_responses,
                        question if choice.question_text is None else choice.question_text,
                        sql if choice.response_text is None else choice.response_text)


def select(rows, tools, version, client, model_ids, archive, output, choice, *, cap=12, batch_size=2, budget_usd=None,
           models=None, show_ui=True, on_update=None, send=enqueue_submission, max_concurrent=None):
    output.mkdir(parents=True, exist_ok=True)
    usage = BedrockUsage()
    qids = list(rows)
    models = MODELS if models is None else models
    budget = CallBudget(output / "bedrock-budget.sqlite3", budget_usd) if budget_usd is not None else None
    agent = make_agent(rows, tools, client, model_ids, usage, archive, version, budget)
    sharing = _pilot_sharing(choice, rows)
    selector = ModelSelector(agent=agent, models=models, eval_fn=lambda expected, r: r["score"],
                             dataset=[(qid, qid) for qid in qids], method="gittins", objective_mode="multi",
                             model_prices=PRICES, seed=123, batch_size=batch_size, max_total_question_evaluations=cap,
                             max_search_cost_usd=budget_usd,
                             checkpoint_path=output / f"checkpoint-{version}.sqlite3", checkpoint_id=version,
                             tracker=usage, sharing=sharing, upload=False, benchmark_name=NAME)
    budget_stop = False
    final_snapshot_seen = False
    def updated(snapshot):
        nonlocal budget_stop, final_snapshot_seen
        if not snapshot.is_final:
            if budget and snapshot.total_evaluations < cap and not budget.can_fund_batch(models, batch_size):
                budget_stop = True
                return False
            return on_update(snapshot) if on_update else None
        final_snapshot_seen = True
        if budget_stop:
            snapshot.stop_reason = "search_cost_budget"
            print("Remaining budget cannot cover another batch. Saving completed evaluations.", flush=True)
        snapshot.matrix.question_ids = qids
        save_json(output / "results.json", snapshot.model_dump(mode="json"))
        if snapshot.total_evaluations or selector.failed_attempt_results() is not None:
            save_submission(snapshot)

    def save_submission(snapshot):
        document = snapshot.build_submission(name=NAME)
        if document is None:
            return
        # Reuse exactly the same envelope for retries of an unchanged snapshot.
        stamp = digest([version, qids, [[r.combo, [dp.datapoint_index for dp in r.datapoint_results]]
                                       for r in snapshot.results], choice.numerical_results,
                        choice.questions_and_responses, digest(document.get("questions_and_responses"))])
        prefix = "submission-local-" if send is None else "submission-"
        path = output / (prefix + stamp + ".json")
        if path.exists():
            document = json.loads(path.read_text(encoding="utf8"))
        else:
            lineage = output / "run-id.json"
            if not lineage.exists():
                save_json(lineage, str(uuid4()))
            document["run_id"] = json.loads(lineage.read_text(encoding="utf8"))
            if send is not None:
                document["consent"]["notice_version"] = PUBLIC_NOTICE
            save_json(path, document)
        if send is not None:
            send(document, endpoint=PILOT_SUBMISSION_URL)
            print("Queued pilot submission:", document["submission_id"], flush=True)

    from agentopt.visualization.live_pareto import LiveParetoPlot
    with archive.exclusive_run():
        warm = batch_size * math.prod(len(pool) for pool in models.values())
        view = LiveParetoPlot(total_questions=len(rows), objective_mode="multi", warm_total=warm,
                              output=output / "frontier.png") if show_ui is True else show_ui
        try:
            with existing_output_directory(output):
                result = selector.select_best(show_ui=view, on_update=updated, max_concurrent=max_concurrent)
        except Exception as error:
            if not final_snapshot_seen:
                failed = selector.failed_attempt_results()
                if failed is not None:
                    try:
                        save_submission(failed)
                    except Exception as archive_error:
                        error.add_note(f"Could not save the private failure submission: {archive_error}")
            raise
        else:
            if budget_stop:
                result.stop_reason = "search_cost_budget"
            result.matrix.question_ids = qids
            if show_ui is True:
                view.show_saved_results(output / "results.json")
                view.wait_for_close()
            return result
        finally:
            if show_ui is True:
                view.plt.close(view.figure)


def main():
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("workflow-root", "data-dir", "metadata", "output", "profile-map"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Shared local SQLite ledger for compatible question lists")
    parser.add_argument("--questions", choices=("pilot", "first100", "all"), default="pilot",
                        help="Use a separate output directory and the same archive for a new question list")
    parser.add_argument("--full-grid", action="store_true", help="Allow all four models in each of the three roles")
    parser.add_argument("--cell-limit", type=int, help="Maximum measured cells, including warm-up")
    parser.add_argument("--live", action="store_true", help="Start the Bedrock evaluation")
    add_sharing_arguments(parser)
    args = parser.parse_args()
    mapped = json.loads(args.profile_map.read_text(encoding="utf-8-sig"))
    model_ids = {m: mapped.get(m, IDS[m]) for m in IDS}
    ids = QUESTION_IDS if args.questions == "pilot" else None
    if args.questions == "first100":
        with (args.data_dir / "mini_dev_sqlite.jsonl").open(encoding="utf8") as source:
            records = (json.loads(line) for line in source if line.strip())
            ids = [str(record["question_id"]) for record in islice(records, 100)]
        if len(set(ids)) != 100:
            parser.error("Expected 100 distinct questions in the first 100 BIRD records")
    rows, tools, version = prepare(args.workflow_root, args.data_dir, args.metadata, ids, model_ids, "bedrock")
    first100 = args.questions == "first100"
    models = {role: list(IDS) for role in MODELS} if args.full_grid or first100 else MODELS
    count = math.prod(len(pool) for pool in models.values())
    batch_size = DEFAULT_GITTINS_BATCH_SIZE if first100 else 2
    budget_usd = FIRST100_BUDGET_USD if first100 else None
    warm = batch_size * count
    if args.cell_limit is None:
        args.cell_limit = count * len(rows) if first100 else 12
    if not warm <= args.cell_limit <= count * len(rows):
        parser.error(f"--cell-limit must be between {warm} and {count * len(rows)}")
    question_label = ", ".join(rows) if ids else f"all {len(rows)} questions"
    if args.questions == "first100":
        question_label = f"first 100 questions (first ID {ids[0]}, last ID {ids[-1]})"
    print(f"BIRD {question_label} | {count} configurations | {warm} warm-up + up to {args.cell_limit-warm} adaptive cells")
    print(f"Gittins: SQL execution accuracy and cost | {args.cell_limit} of {count * len(rows)} cells")
    if budget_usd is not None:
        print(f"Bedrock model budget: USD {budget_usd:.2f} total, including resumed calls")
    print("Upload destination:", "local only" if args.no_upload else PILOT_SUBMISSION_URL)
    if not args.live:
        return
    # Keep the pilot outbox and choices isolated from any production uploads.
    home = args.output.resolve() / "pilot-user"
    choice = cli_sharing(args, parser, endpoint=PILOT_SUBMISSION_URL, benchmark_name=NAME, home=home)
    import boto3
    from botocore.config import Config
    from agentopt.visualization.live_pareto import local_desktop_available
    session = boto3.Session(region_name="us-east-1")
    client = session.client("bedrock-runtime", config=Config(retries={"total_max_attempts": 1}))
    home.mkdir(parents=True, exist_ok=True)
    os.environ.update(HOME=str(home), USERPROFILE=str(home))
    if not args.no_upload and (choice.numerical_results or choice.questions_and_responses):
        resume_pending()
    archive = Observations(args.archive or args.output / "observations.sqlite3")
    select(rows, tools, version, client, model_ids, archive, args.output, choice, cap=args.cell_limit,
           batch_size=batch_size, budget_usd=budget_usd, models=models, show_ui=local_desktop_available(cli=True),
           send=None if args.no_upload else enqueue_submission)


if __name__ == "__main__":
    main()
