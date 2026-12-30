# Choose a model and harness together

You supply the harness, the allowed models, a dataset and a scoring function.
AgentOpt runs the selected combinations and records quality, spending and
latency. A harness name identifies the configuration. Your Python code
provides the implementation and installs any third-party tools it needs.

For this development build, use Python 3.12 or later and run
`python -m pip install .` at the root of this checkout. The first example
uses only the base package. Leave `AGENTOPT_GATEWAY_URL` unset to track
locally. The `agentopt-benchmark` command runs a
single-role OpenAI workflow. To compare your own Python or CLI harnesses,
use the Python interface below.

## Run your own harness

Start with a single role. Give your Python object a public `harness` name
and a `run(model, question, context)` method. Bind each permitted model
with `adapter_pair`. The selector passes the real model ID and an evaluation
context to the method, then sends the returned answer to your scoring function.

This example runs entirely on your machine. It uses string operations and
reports a known cost of zero. No API key or network request is needed.

```python
from agentopt import ModelSelector, adapter_pair

class Rewrite:
    harness = "rewrite"

    def __init__(self, style):
        self.harness_config_id = style

    def run(self, model, question, context):
        answer = question.upper() if self.harness_config_id == "upper" else question.lower()
        context.report_usage("rewrite", model=model, cost_usd=0)
        return answer

selector = ModelSelector(
    models={"solver": [adapter_pair("local", Rewrite("upper")),
                       adapter_pair("local", Rewrite("lower"))]},
    dataset=[("yes", "YES"), ("no", "NO")],
    eval_fn=lambda expected, actual: expected == actual,
    checkpoint_path=None, upload=False,
)
result = selector.select_best(show_ui=False)
winner = result.get_best()
if winner is not None:
    print(winner.combo, winner.harnesses, winner.harness_config_ids)
```

The winner is `local` with `rewrite` in the `upper` configuration.
Replace the string operation with your own call and remove the simulated
usage report. Pass `model` to the provider and return the answer that your
scorer expects. AgentOpt reads usage from supported requests, including
calls to helper models and retries. See [measurement rules](#attribute-calls-and-measure-costs).

An existing `run(model, question)` method works unchanged with proxy tracking.
AgentOpt checks the signature before execution and supplies the context
when the method requires a third argument or declares a named `context`
parameter, including `*, context` and `context=None`. It never retries a
call to guess the signature. Both synchronous and asynchronous methods work. The same harness
instance can serve multiple questions concurrently. Keep per-question
state in local variables. If a client only supports one request at a time,
use `select_best(parallel=False, show_ui=False)` with the default Gittins
search. Each invocation already has the role assigned by `models`.

## Keep an existing Agent or coordinate multiple roles

Pass your existing `agent=MyAgent` unchanged. Its constructor receives the
selected candidates and its `run(question)` method controls execution. This
is where you define how roles exchange information, the order of calls and
how to combine their outputs. AgentOpt never guesses that workflow.

```python
from agentopt import ModelHarnessPair, model_harness_pairs

models = {
    "planner": ["small", ModelHarnessPair("large", "rewrite")],
    "solver": [
        ModelHarnessPair("large", "runner", harness_version="2.2.7",
                         harness_config_id="default"),
        ModelHarnessPair("large", "runner", harness_version="1.19.4"),
    ],
}
# A convenience form for a larger list of allowed pairs
solvers = model_harness_pairs({"runner": ["small", "large"], "direct": "large"})
```

You define compatibility. The map restricts the search space. It makes no
guarantee about installed dependencies, provider access or runtime success.
The helper keeps the first occurrence of a repeated model under a harness.
A single model name also works in the compatibility map. Direct candidate
lists must have distinct display labels. Give non-string objects a stable
public `model`, `model_name`, `id` or `name` when you need reproducible labels.
AgentOpt reads scalar identifiers and ignores nested objects. Without a
stable name, automatic checkpointing warns and turns off. An explicit checkpoint path requires
a stable name. Each Agent receives its own role dictionary. For plain
dictionary configurations with a public model identifier, constructors
can pop top-level options without changing the recorded model name. In a
run without checkpointing, opaque clients and bound harnesses keep their
object identity. Treat nested values and opaque objects as read-only.

Use `pair.model` for the provider and `pair.harness` for dispatch. A pair is a
string for display and JSON. Versions and configuration IDs extend that string
so they also distinguish dictionary keys, arms and checkpoints. Use
`ModelHarnessPair.from_label` for a known saved pair string. `split_pair` returns
only the two primary fields. `pair_fields` also accepts legacy display strings.
For a plain model, `pair_fields` returns `harness=None`. Local results may
contain `null` for unused harness fields. Submission files omit those fields.
For new integrations, read structured fields directly.

Keep a bound harness's public identity stable for the whole run. If a
version or configuration changes, rebuild the pair and selector. AgentOpt
checks the binding before checkpoint reuse and before scoring a returned
answer. A changed binding invalidates the answer but retains incurred charges.

Use public identifiers only. Each field (model, harness, version or configuration ID)
can contain up to 200 characters. Choose short stable version and configuration IDs
using letters, digits, dots, underscores, plus signs, hyphens or colons. Change
the ID whenever behavior changes. Keep secrets, environment variables, prompts
and file contents outside the identifiers. Keep credentials out of exceptions,
user-supplied trace events and shared answers as well.

## Try the four offline examples

From a checkout with AgentOpt installed, run any of these commands. Each script
uses local models or a loopback mock, disables uploads and prints a recommendation.
Leave `AGENTOPT_GATEWAY_URL` unset.

```sh
python examples/selection/local/harness_python.py
python examples/selection/local/harness_basic.py
python examples/selection/local/harness_mixed.py
python examples/selection/local/harness_subprocess.py
```

The first script compares two user harness configurations with a primary
model and a reviewer. Four evaluations cost a simulated USD 0.008056 in
total. The second uses the existing Agent interface. The third runs two
roles concurrently, including cases where they call the same model.
The fourth runs an external process against a local HTTP server.

Use `method="gittins"` for adaptive selection or `method="random_configurations"`
for random configuration search. The shorter `method="random"` alias works
only in single-objective mode. For a frontier set `objective_mode="multi"`.
Use `report_latency=True` for three-objective Gittins. In multi mode
`result.get_best()` returns `None`. Inspect `result.recommendations` or choose a
feasible point with `result.choose(max_cost_usd=...)`.

## Check candidates before selection

Single-role dispatch automatically calls your harness's `validate_local(model)`
when present. Return a `Check` from that method. A missing check is recorded as
`UNCHECKED`. Inspect `selector.preflight_report` to see which checks ran.
Your existing Agent keeps its original structural checks unless you pass a
`Preflight` policy. For example, an Agent that wraps a CLI can check its
executable before selection with `preflight=options` in `ModelSelector`.

```python
from shutil import which
from agentopt import Check, CheckState, Preflight, check_candidates

def installed(role, candidate):
    if getattr(candidate, "harness", None) == "runner" and which("runner") is None:
        return Check(CheckState.FAILED, "Install runner on PATH")
    return Check(CheckState.UNCHECKED, "No dependency test for this candidate")

options = Preflight("local", validate_local=installed)
```

- **none** checks structure only. Execution readiness is `UNCHECKED`.
- **local** invokes the supplied offline callback or a matching adapter's
  optional `validate_local(model)`. Check executable paths, local manifests
  and model support. These are trusted Python hooks. Keep them offline.
  AgentOpt makes no provider request in this mode.
- **live** checks all roles locally before the first probe. If any role has
  no viable candidates, no probe runs. Supply a trusted synchronous
  `live_probe(role, candidate, probe)`, `max_requests`, `max_cost_usd` and
  `per_request_usd`. Set a positive request count and a positive per-request
  limit that fits the total budget. Each invocation reserves that limit. The hook
  must send at most one synthetic `probe.prompt` with retries disabled, enforce
  `probe.max_output_tokens`, `probe.timeout_seconds` and `probe.max_cost_usd`
  before dispatch, and return a `Check` with the actual `cost_usd`. Use an
  explicit zero only for known free checks. AgentOpt limits invocations and
  stops on missing or excessive charges. Python callbacks control their own
  traffic and cannot be sandboxed by the selector. No benchmark item is supplied.

Results use `PASS`, `WARNING`, `UNCHECKED` or `FAILED`. The default
`on_failure="raise"` raises `PreflightError` with a report.
`on_failure="skip"` removes failed candidates before computing budgets,
warm-up size, matrix axes and checkpoint identity. Empty roles are errors.
Warnings and unchecked candidates remain eligible. Inspect
`selector.preflight_report` for checks, request count and spend. Probe costs
are independent of selection spend and require a separate budget.
If selector initialization fails after a probe, `PreflightError.report`
retains the probe ledger and `__cause__` holds the initialization error.

For a resumable Gittins run, set both `checkpoint_path` and `checkpoint_id`.
With live preflight, keep the adjacent `.probes.json` file with that checkpoint.
AgentOpt reserves each probe on disk before dispatch and saves only a digest,
statuses and charges. Reopening runs the offline checks again and reuses the
saved probe outcomes for the same workflow, candidate order and failure policy.
This includes known failures, so a skipped candidate stays out of the search.
Keep each adapter's name, version and configuration stable during preflight.
If a probe changes its own adapter or one checked earlier, the journal saves
the rejection alongside the charge. Rebuilding the adapter on restart keeps
the same filtered search space.
The request and dollar limits cover the original probes and the continuation.
`requests` and `cost_usd` describe this invocation. `restored_requests` and
`restored_cost_usd` describe the prior probes. Search charges stay separate.

If a process exits before recording a receipt, reconcile that probe with the
provider before starting a fresh search. Use a fresh path to test changed
credentials or to repeat a connectivity check. To resume an older checkpoint
without probe history, supply its original filtered candidates and use local
preflight. Standalone checks and selectors without an explicit checkpoint
path perform live probes afresh on each construction.

## Attribute calls and measure costs

`current_evaluation()` is scoped to an Agent invocation. Each role scope
uses a separate proxy session on the built-in tracker. Async tasks inherit
the context. Use `asyncio.to_thread` or propagate a fresh
`contextvars.copy_context()` when starting workers manually. Join them
before returning. Explicit roles win, followed by the current role and a
unique match against the actual model ID. Ambiguous calls have a null role.

### Automatic tracking

Call your client inside the active role. The built-in tracker instruments
supported HTTP clients and gives each Python subprocess its session's HTTP
and HTTPS proxy settings and certificate bundle. This also works for
grandchildren that inherit that environment. No usage callback is needed.

```python
import subprocess

class MyCLI:
    harness = "my-cli"

    def run(self, model, question):
        # Adapt the argument list and answer parsing to your own executable.
        result = subprocess.run(
            ["my-cli", "--model", model, "--prompt", question],
            capture_output=True, text=True, check=True, timeout=120,
        )
        return result.stdout.strip()
```

For a local model server, keep the URL you already use. When Python starts
a subprocess inside the session, AgentOpt recognizes `OPENAI_BASE_URL`,
`OPENAI_API_BASE`, `ANTHROPIC_BASE_URL`, and the OpenCode JSON setting
`provider.<id>.options.baseURL` in `OPENCODE_CONFIG_CONTENT`. For example,
`http://127.0.0.1:8000/v1` works even when the CLI ignores proxy variables.
No DNS alias, change to `NO_PROXY`, or manual token reporting is needed.

For these HTTP(S) URLs on `127.0.0.1`, `localhost`, or `[::1]`, AgentOpt
points the child's copy at a temporary local port. The port forwards
to the original endpoint and shares the session's metering and cache.
HTTPS still requires the child to trust the session CA and the proxy to
trust the provider certificate. Use the local tracker or a matching daemon
on the same machine. An explicit different HTTP or HTTPS proxy in the
child environment takes precedence and disables this forwarding.

Finish all workers before returning. A CLI that reads its address only
from a file or command line, overwrites the environment, or calls a
remote agent may still bypass tracking. AgentOpt does not rewrite files,
arguments or system settings. Containers need a reachable proxy and CA
bundle. For a custom launcher, use `current_evaluation().session_env()`.
Never persist temporary settings in a checkpoint or log. Compare a small
run against provider receipts before relying on a cap. One visible call
cannot prove that all other calls were visible.

For a custom HTTPS provider, register the endpoint and pass the same tracker
as `tracker=tracker` to `ModelSelector`. Built-in hosts such as
`api.anthropic.com` need no extra setup.
A CLI connecting to an IP literal may omit TLS Server Name Indication (SNI).
For those connections, AgentOpt checks the exact registered HTTPS IP and
port from CONNECT. Other destinations without SNI pass through encrypted.

```python
from agentopt import LLMTracker

tracker = LLMTracker()
tracker.register_provider(
    name="my-provider",
    base_url="https://127.0.0.1:9443",
    path_patterns=("/v1/messages", "/v1/chat/completions"),
)
```

To reproduce the loopback check, set `AGENTOPT_TEST_CLAUDE` and
`AGENTOPT_TEST_OPENCODE` to the CLI executable paths, then run
`python -m pytest -vs tests/test_cli_receipts.py`. This test uses Claude Code
2.1.358 and OpenCode 1.19.6 with isolated homes, fake keys and local HTTP
and HTTPS services. It compares each provider request with the tracked calls, including
a follow-up after reading a test file, then checks the numerical submission.
The proxy trusts the temporary server certificate only during the test.
The check does not exercise remote subagents or production accounts.

### Inspect costs and token counts

```python
winner = result.get_best()
if winner is not None:
    for point in winner.datapoint_results:
        for call in point.calls:
            print(call.role, call.model, call.prompt_tokens, call.completion_tokens,
                  call.token_details, call.status_code)
```

Input and output totals already include their reported subsets. Never add
the details to these totals. An absent key means the provider did not give
that breakdown. The run and checkpoint retain per-call details. With numerical
sharing enabled, AgentOpt sums reported counters by question and actual model
in the [1.3 matrix](../submission-format.md#token-breakdowns-13). Calls with
missing totals make the question's token counts unavailable. The public
Explorer feed omits these breakdowns.

| Field in `token_details` | Meaning |
| --- | --- |
| `cache_read`, `cache_write` | Provider prompt-cache input tokens read or written |
| `cache_write_5m`, `cache_write_1h` | Parts of `cache_write` by retention period |
| `reasoning` | Reasoning tokens within the output total |
| `input_audio`, `output_audio` | Reported audio subsets, which may overlap cached tokens |

Use the existing `model_prices` argument to specify contract rates in USD per
million tokens. Supply finite, nonnegative numbers for both base rates
and any configured cache or reasoning rates. AgentOpt checks them before
running preflight probes. These illustrative rates are for a fictional model.

```python
model_prices = {"example-model": {
    "input_price": 2, "output_price": 5,
    "cache_read_price": 0.5, "cache_write_price": 3,
    "cache_write_1h_price": 4, "reasoning_price": 7,
}}
```

Cache reads and writes default to the input rate. The 5-minute and 1-hour
rates (`cache_write_5m_price`, `cache_write_1h_price`) default to the write
rate. Reasoning defaults to the output rate. Audio counts are diagnostic.
Check per-model rates against the contract when discounts, tiers or other
charges apply. An AgentOpt local cache hit incurs no new search charge.
Provider prompt caching can still incur charges.

### Missing receipts and timeouts

Inspect the local `usage_ledger` event in the harness trace. It lists
attempts, known charges and whether any amount is unconfirmed. A timeout
with a measured receipt contributes its cost, including when a later retry
succeeds. Failed attempts still count toward search spend. The token totals
for a configuration cover only the questions with scores. A connection
failure known to precede dispatch adds no cost.
If a request may have reached the provider but its receipt was lost, treat
the recorded search spend as a lower bound. An Anthropic `message_start`
alone cannot establish the final output count. AgentOpt requires the final
usage from the stream. Raise on an unusable response.

Only a call outside proxy coverage needs an external receipt. Report it
inside the role with a stable ID unique to the actual attempt. In a mixed
workflow, mark just that separate call with `unproxied=True`.
If this separate receipt includes token counts, pass its totals and breakdown
in the same call. The following example includes the known USD 0.002 charge,
100 input tokens (including 80 cache hits) and 20 output tokens (including
5 reasoning tokens).

```python
context.report_usage(
    "review/1", model="reviewer", unproxied=True, cost_usd=0.002,
    prompt_tokens=100, completion_tokens=20,
    token_details={"cache_read": 80, "reasoning": 5},
)
```

If you omit `cost_usd`, AgentOpt needs prices for the actual model. Supply
`model_prices["reviewer"]` for this fictional helper. The detail counts are
already included in the totals. Use one report per
attempt. A repeated identical ID counts once. Conflicting reports raise an error.
For compatibility, a manual report without this flag is ignored with a
warning if the proxy saw calls in the same evaluation. Never report the
same proxied call as an extra expense. For a missing external receipt,
supply the ID and model without a cost or token counts and raise.

If every tracked request fails and there is no separate manual receipt,
AgentOpt excludes the pair's attempt from scoring. This includes explicit
provider errors inside HTTP 200 responses. Any reported charges still count.
A successful retry can supply the answer without erasing earlier charges.

With a search spending limit, a pair with no receipts, including one that
timed out, stops further scheduling with `search_cost_unknown`. Gittins
also remembers the unknown charge on resume. Check the provider ledger
before starting a fresh run. Report `cost_usd=0` only for an operation you
know was free. A batch already in flight may finish after a limit is reached.

`dp.calls` holds per-call measurements. `dp.cumulative_model_latency_seconds`
sums available call times only when every call has a latency. Calls may
overlap. `dp.latency_seconds` times the Agent invocation with the original
latency added back for cache hits. Report the original latency with
`cached=True`. Cached calls retain deployment cost and contribute no new
search charge. Selection wall time measures the search itself.

Give synchronous clients and subprocesses their own timeouts. Cancelling
an asynchronous wait cannot terminate an already running thread. AgentOpt
briefly waits for its receipts. If the thread is still running, the recorded
amount is a lower bound. Check the provider ledger before restarting.

## Save and resume

Local results keep `combo` as the role-to-model map and carry optional
`harnesses`, `harness_versions` and `harness_config_ids`. The same fields
accompany recommendations and matrix `roles`. Use `result.get_best()` for
the full single-objective winner. `get_best_combo()` and LiteLLM YAML export
provide the model mapping. YAML comments retain harness labels for reference.
Deploy the named harness separately.

For Gittins use a stable `checkpoint_id` identifying external code, prompts,
prices and evaluator behavior. For example, replace `checkpoint_path=None`
in the first example with `checkpoint_path="rewrite.sqlite3", checkpoint_id="rewrite-v1"`.
Reuse the path, ID and filtered candidates when resuming. Bound harness
instances stay in memory. Recreate them with `adapter_pair` on restart.
The selector cannot infer the behavior of a live client. Without an explicit
ID, automatic journaling for a bound harness uses a fresh ID and warns. A changed version or configuration needs a new path. A custom
runtime object may require `checkpoint_path=None`. Gittins journals completed
cells and failed charges. With journaling disabled, an interrupted random or
Gittins run writes completed cells to a local `partial-*.json` if available.
These snapshots are for inspection. Automatic resume requires a journal.

If a process exits after dispatch but before the cell commits, the checkpoint
marks the charge as unknown and keeps any recorded manual costs as a lower
bound. With a dollar cap, resuming stops at `search_cost_unknown`. Without a
cap, AgentOpt may retry an unfinished cell and incur another charge. Check the
provider ledger before resuming. Cells reserved but never dispatched can run
normally.

For a fully local run use `upload=False`. A local JSON file alone does not
confirm that an upload was queued. If the process stops between saving the
file and committing the queue entry, reopen the same checkpoint with the
original sharing choices. An unchanged snapshot can reuse its submission ID.
Declining sharing on a later run leaves previously authorized queue entries
in place. See the [submission format](../submission-format.md) for consent,
private text and receiver requirements.

## Plan a small AWS Bedrock validation

This is a proposed follow-up experiment. It requires separate authorization
for the account, Region, eligible model IDs, request limits and USD ceiling.

1. Start with two enabled models and two pinned harness configurations.
   Declare only combinations the adapters support. Use public IDs in logs,
   keep credentials in the runtime credential provider and disable uploads.
   Confirm the provider price units and the observable usage fields with
   saved synthetic responses first.
2. For each allowed pair reserve one synthetic request in a separate probe
   budget. Disable retries and tools. Bound both input and output tokens.
   Refuse dispatch when the worst-case charge cannot fit the remaining
   authorization. Reconcile usage, model ID and billing rate before continuing.
3. Use a fixed eight-question, non-sensitive dataset. Limit each trial to
   one request initially and set concurrency to one. Include a two-role case
   with the same primary model in both roles. For a second pass, allow one
   bounded auxiliary call and verify its role and price independently.
   Compare one fully metered provider path with a separate manual-report run.
4. Compare random and Gittins recommendations with an exhaustive baseline
   on the same small grid. Use a fresh checkpoint per method and price table.
   Record score, USD per evaluation, end-to-end seconds, actual search spend
   and wall time separately. Simulate a local interruption and verify that
   completed cells resume without new requests.
5. Require a request-level guard across probes, baseline, retries and search.
   The selector's batch budget is soft. Stop on unknown charges, inconsistent
   role attribution, unexpected provider IDs or ledger discrepancies. Compare
   the recorded spend with the provider's usage report before increasing scale.

## Replay historical attempts offline

From the repository root with the SDK installed, run the included
[FrontierHarness Eval](https://frontierharness.org/) v1.1 sample for two
OpenCode versions.

```bash
python examples/selection/local/replay_harness_sdk.py tests/fixtures/frontier_opencode.json
```

The script uses local adapters, disables uploads and makes no model calls.
By default Gittins can observe half of the configuration × attempt grid.
The JSON output compares its estimates against the exhaustive means on that
same grid. `historical_usd` sums published model charges for observed cells.
UCB and Bayesian search break score ties by latency, then cost. The script
uses archived seconds for that comparison when available. If the archive
lacks latency, all candidates tie on time. Local replay speed has no effect.
`hv_ratio` measures the fraction of exhaustive accuracy–cost hypervolume
covered by the recommendations, using 1.05 times the largest mean cost as the
reference. This small sample checks the workflow, without measuring generalization.

For larger FrontierHarness or [HarnessTax](https://huggingface.co/datasets/melissapan/harnesstax)
experiments, pass a local NPZ containing equally shaped `score` and `cost`
matrices (rows are candidates, columns are individual attempts, costs in USD),
string `labels` rows of `[model_id, harness, version, config_id]` with empty
strings for absent fields, and unique `questions` attempt IDs. A `latency`
matrix in seconds uses the same row and column order. Keep failed
attempts and use the same complete set of columns for every candidate. The
script rejects unknown costs. Report which tasks were excluded with the results.

Use `--fraction 0.2 --seed 0` for a 20% evaluation limit. Whole batches may
leave part of the budget unused. Compare with `--method random_questions` or
`--method random_configurations`. Single-score searches (`--mode single`)
also support `ucb` and `bayesian`. Both select single mode automatically.
Only `bayesian` needs the Bayesian dependencies. If
`configurations_after_initialization` is zero, the entire budget went to
random initialization.

When comparing methods at low budgets, keep the same candidate order within
each comparison. Repeat the comparison with several recorded permutations.
Move each label with its score, cost and latency rows. Plain UCB visits unseen
candidates in input order. Bayesian search can assign equal acquisition values
to unseen candidates. Changing only the question seed can leave the same
candidates untested in every run.
