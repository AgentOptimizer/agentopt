# Results Submission Format

For local runs, sharing choices and visibility, start with [Data sharing](data-sharing.md).

This page defines the submission shared by the package, backend and website. Version **1.3** adds reported token breakdowns to matrices. Without breakdowns, runs with harness metadata use **1.2** and model-only runs use **1.1** for matrices or **1.0** for summaries.

```
Runner or Python SDK --> submission JSON --> receiver --> SQLite index / optional private HF bucket
```

A submission is built from the `results.json` that AgentOpt already writes (a dumped [`SelectionResults`](api/results.md)), plus a few facts the package cannot know on its own, such as the benchmark's name and the user's consent choices.

## Identify a harness configuration (1.2)

A numerical row or a private response may identify the harness for any
subset of configured roles. The corresponding matrix entry uses `roles` in
place of `config` and includes the same optional maps.

```json
{
  "config": {"planner": "model-a", "solver": "glm-5.3"},
  "harnesses": {"solver": "opencode"},
  "harness_versions": {"solver": "2.2.7"},
  "harness_config_ids": {"solver": "default"}
}
```

Match the model mapping **and all three optional maps** when joining rows,
checking duplicates or aggregating observations. Compare maps independently
of key order. A version or configuration ID must refer to a role in
`harnesses`. Use public, stable version and configuration IDs of up to 200
characters with letters, digits and `._+-:`. Omit raw options and credentials.
Display labels are optional. AgentOpt omits labels over 500 characters
and preserves the structured maps. When any attempt has an unknown
charge, `run.selection_cost_usd` is null. Aggregate token counts are
omitted when measurements are incomplete.
Numerical consent controls matrix inclusion. Private text-only submissions
and split trace parts retain the identities of the responses they contain.

A 1.2 receiver confirms `"schema_version": "1.2"` in its storage receipt.
If the receiver rejects the format or omits this acknowledgment, keep the
local file and retry with the same ID after upgrading the receiver. The
client never strips identity fields for an older endpoint.

## Token breakdowns (1.3)

When sharing numerical results, the SDK sums reported token counters by
actual model within each evaluated question and configuration. This works
for model-only and harness runs. A datapoint can contain these fields.

```json
{
  "index": 0,
  "score": 1,
  "latency_seconds": 0.8,
  "deployment_cost_usd": 0.00019,
  "input_tokens": {"solver-model": 166},
  "output_tokens": {"solver-model": 12},
  "token_details": {
    "solver-model": {
      "cache_read": 50, "cache_write": 15,
      "cache_write_5m": 10, "cache_write_1h": 5,
      "reasoning": 3
    }
  }
}
```

Each counter is a nonnegative integer. Cache reads and writes are included
in input tokens. Both retention periods count toward `cache_write`.
Reasoning counts toward output tokens. `input_audio` and `output_audio`
are subsets of the corresponding totals. Subsets can overlap. Never add
them to the totals.

The SQLite and Cloudflare receivers check that each supplied 1.3 row
total equals the sum of its per-model counts across scored questions.
They also check the mean latency and any supplied mean deployment cost.
A mismatch receives HTTP 422 before storage. Failed attempts can increase
search spend without adding scored questions to a row.

An explicit zero is preserved. A missing field means no call reported it.
When only some calls report a field, its sum covers those calls alone.
If a call lacks token totals, the SDK omits that point's token maps.
The numerical payload contains no raw calls. Private trace parts carry
no numerical breakdown. The matrix manifest retains it, and the public
Explorer feed omits it.

Upgrade the receiver before enabling 1.3 uploads. The client checks for
`"schema_version": "1.3"` in both new and duplicate storage receipts.
If a receiver rejects the version, retry the original local file after
the upgrade. The client keeps the details intact.

## Reconstruct a matrix (1.1 through 1.3)

The final selector result records the complete candidate and question axes. The builder includes them when numerical sharing and per-question records are enabled. Older results without axes use the 1.0 summary format; their observed rows alone cannot identify an entirely untested configuration.

- Each entry in `matrix.configurations` has a distinct ID and a role-to-model mapping. Match that mapping to `numerical_results[].config`. The axis includes configurations with no observations.
- The ordered `matrix.question_ids` includes every question. A datapoint's zero-based `index` selects its question ID. Native runs use dataset positions as IDs; replays retain the archived IDs and order.
- Initialize the grid as missing. For each datapoint, fill its cell with `score`, `latency_seconds` and `deployment_cost_usd`. A zero score or zero cost is observed. A null cost means the cell was observed but its price is unknown. A missing pair means the run did not evaluate it.
- `matrix.latency_metric` is `agent_runtime_with_cache_adjustment_seconds` for the package timer around the agent invocation, including cached-call latency adjustments and excluding scoring. For the archived QA replay it is `cumulative_llm_server_seconds`, the sum of successful model calls' server latencies. That measure excludes tool and network time.
- Native token counts can be keyed by model. Replays that only have workflow-wide counts can supply `total_input_tokens` and `total_output_tokens` per cell.

Convert and check the archived example locally:

```shell
python scripts/validate_submission.py build-replay examples/selection/hotpotqa-upload-adaptive.json --out submission.json
python scripts/validate_submission.py validate submission.json
```

Use the ID in the local sharing file to [find your run](data-sharing.md#check-delivery). A matching receipt removes the pending item. Local exports and traces remain on disk.

## Two consent options

The runner and SDK resolve two independent choices before starting evaluation for a receiver.

| Option | Section it controls | What it contains |
|:---|:---|:---|
| Share numerical results | `numerical_results` | Model assignments, mean score, mean latency, token counts, cost and available per-question scores and token breakdowns. No question or response text. |
| Share questions and responses | `questions_and_responses` | The text of the benchmark questions, optional reference answers, and each assignment's responses. This is the sensitive one: questions can contain private or proprietary content. |

Rules that follow from this:

- `consent` always records the effective sharing settings, and the matching section must be present when it is `true` and **absent** when it is `false`. The validator rejects both mismatches.
- The two options are independent. A user can share only numbers, only text, both, or neither (in which case nothing is uploaded).

On first use in a terminal, answer each question with `y` or `n`. Enter and invalid input repeat the current question. The two answers are saved together for that receiver. EOF ends the run before evaluation. Use `--review-sharing` in a terminal to change saved choices.

Without terminal input, a run needs valid saved choices for this receiver or explicit options. A new address or an unreadable preference file requires a fresh choice. The CLI exits with status 2 and the SDK raises `agentopt.SharingChoiceRequired` before starting evaluation. Explicit category flags and Python options apply only to the current run. On first use, omitted categories stay off. With saved choices, category flags override their respective settings; `--confirm-sharing` with category flags uses only the listed categories.

| For this run | Append to the command |
| --- | --- |
| Show the frontier in the Explorer using metrics only | `--confirm-sharing --share-numerical-results --no-share-text` |
| Also share questions, model inputs and outputs, workflow records and final answers privately | `--confirm-sharing --share-numerical-results --share-text` |
| Evaluate and save results locally | `--no-upload` |

For private text alone, use `--confirm-sharing --no-share-numerical-results --share-text`. Answering no to both questions or selecting local evaluation preserves local results, traces and enabled checkpoints.

`consent.notice_version` is optional and records which wording the user saw.

### Submit from a runner or Python

The installed `agentopt-benchmark` command and Python selectors use the team's
production HTTPS receiver by default. Choose which data to share at the prompt.
To use another receiver, set `AGENTOPT_SUBMISSION_URL` to its full HTTPS submission URL,
pass `--submission-url` to the command, or pass `submission_url` to `ModelSelector`.
An explicitly empty environment setting disables the default address.

The runner saves the export beside the results. The Python selector also queues a submission on
completion, including a cooperative stop. It saves each remote export under
`~/.agentopt/submissions/<submission_id>.json` before transmission.
The usual Python entry point handles sharing and upload:

```python
from agentopt import ModelSelector, SharingOptions

selector = ModelSelector(agent=Agent, models=models, dataset=dataset, eval_fn=score,
                         benchmark_name="My benchmark",
                         sharing=SharingOptions(numerical_results=True, questions_and_responses=False))
result = selector.select_best()
```

This shares metrics sufficient for the Explorer. Set both fields to `True` to include private text. For local evaluation, pass `upload=False`. Each boolean field on `SharingOptions` defaults to `False`.
The runner and selector commit a copy of the selected JSON and its original destination
to `~/.agentopt/outbox/pending.sqlite3` before returning. A detached process sends
it and retries transient failures with a delay starting at two seconds and capped at
five minutes. Closing the terminal after the local result returns leaves delivery running.
After a shutdown, the next run with remote sharing enabled resumes pending
deliveries, including ones queued for a previous destination. Explicit `--no-upload`
and `upload=False` skip starting delivery. Sharing choices apply to the current run.
Only a matching stored or already-stored receipt removes a pending item. Permanent
rejections, including conflicting content (HTTP 409), remain in the queue with a
`rejection` message. The saved JSON can also be replayed with the synchronous
`upload_submission(doc, endpoint=url)` helper.

### Private storage and the public Explorer

The Cloudflare Workers receiver and offline integration instructions are in
`deploy/cloudflare/README.md` in the source checkout.

Run a single receiver with `agentopt serve-submissions --hf-bucket OWNER/BUCKET --database /path/to/index.sqlite3`.
Install the `submission-hub`
extra and provision a private bucket and a scoped write credential on the receiver.
Each accepted JSON is archived at `submissions/<submission_id>.json`. On startup
the receiver rebuilds or verifies its SQLite index from the bucket. Use one writer
per bucket. The default bind address is loopback; configure HTTPS on your host.

The numeric-only endpoint is `GET /v1/explorer/runs`. Public entries require the
public Explorer sharing notice, numerical consent and plottable observations.
Earlier local-only consents stay private. The Pages workflow sets
`AGENTOPT_EXPLORER_FEED_URL` to the production feed when it builds the site.
Subsequent refreshes load new runs without a docs deployment. Dataset text, cache
records and storage credentials stay on the receiver.

Each independent selection gets a random `run_id`. Resuming an existing checkpoint
reuses that ID. The default view keeps a snapshot when no other snapshot of the
same run has all its measured cells with matching values plus additional coverage.
Incomparable snapshots and independent repetitions remain visible. Older submissions
without lineage keep their own entry.
Use `--submission-output PATH` to choose a different filename. Use `--no-share-text`
or `--no-share-numerical-results` to disable either category. Disabling both skips the
sharing file and the request. Use `--no-upload` with explicit category flags to export those sections to a local sharing file.
If the receiver is offline, the run keeps both files and reports that delivery is unconfirmed.
Retry the saved file before another run writes to the same path.

Each response can include a private `transcript` array, one entry per tracked model call in recorded completion order, including repeated roles. Each entry has `role`, `model` and visible assistant `output`. An unknown role or unavailable output is null. Calls from an uninstrumented tool are not observed. Custom trackers can supply `CallRecord.agent_id` and `output_text`. Model-facing requests, when available, are included under `input`. Older exports may omit the array.

Pass `agentopt.record_trace_event` as the workflow's event callback, or call it with
a JSON object such as `{"event": "sql_executed", "sql": sql, "rows": rows}` inside
`agent.run`. AgentOpt writes one local JSONL file per evaluation attempt in the run folder’s
`traces/` directory, including when both uploads are off. It contains
the question and configuration, emitted workflow events in order, the final answer
and score when available, and a summary of tracked model calls. Application log
files and logging handlers remain under the application's control. With question
and answer sharing enabled, a completed cell with captured text includes its workflow events under
`responses[].workflow_trace` in its private submission. SQL drivers and arbitrary
Python branches require instrumentation. Forward only data intended for the private
archive. For snapshots over 32 MiB the uploader sends private text-only parts before sending the
main snapshot. Its `trace_parts` IDs are in order. To reconstruct the trace, read
the parts in that order and concatenate the trace arrays for each question index
and model configuration. Retrying uses the same IDs. A single event and the main
snapshot without traces must each fit the receiver limit.

When an agent or its scoring function raises during a question, the local JSONL records the
error. With question and answer sharing enabled, the private response includes the selected
question (or its dataset index when no question text is available), configuration, captured
model calls, and any workflow events followed by an `evaluation_failed` event. That event carries
the stage, exception type, and a short diagnostic. The response is null if the agent never
returned a text answer. A scoring failure can retain the answer that was already returned.
Failed attempts contribute no score to the matrix. If the evaluation aborts before its final
snapshot, the uploader can queue a private failure-only submission for the run.

Text capture pairs the input question with the final return value of `agent.run` for each successfully
evaluated cell. The standard results JSON contains metrics only. For structured inputs or outputs,
pass field selectors such as `SharingOptions(numerical_results=False, questions_and_responses=True, question_text=lambda x: x["question"], response_text=lambda x: x["answer"])`.
Only string selections are eligible. The exporter reports incomplete text coverage when text is unavailable.
Text-only submissions retain benchmark identifiers and coverage counts but omit scores, costs and timing.

With text sharing enabled, a Gittins checkpoint also saves the selected question and answer for each new cell.
Resuming with text disabled excludes saved text from the submission. Earlier checkpoints and cells
recorded with text sharing disabled have no shareable answers in the checkpoint. Resume does not import older local trace files for upload. Changing settings affects future exports;
previously saved files keep their original contents. The tracker’s local API response cache has its own setting,
`LLMTracker(cache=False)`.

## Structure

```json
{
  "schema_version": "1.0",
  "submission_id": "3f2b6c1e-8d4a-4a57-9f0e-5c2d7b9a1e40",
  "created_at": "2026-11-29T22:00:00Z",
  "agentopt_version": "0.1.1",
  "consent": {"numerical_results": true, "questions_and_responses": true, "notice_version": "2026-11"},
  "benchmark": {"name": "...", "roles": ["planner", "solver"], "num_questions": 3},
  "run": {"results_kind": "full", "total_configurations": 4, "evaluated_cells": 12},
  "numerical_results": [ ... ],
  "questions_and_responses": [ ... ]
}
```

Full examples are in [`examples/submission/`](https://github.com/AgentOptimizer/agentopt/tree/main/examples/submission): `results.example.json` (input), `submission.example.json` (both options on), and `submission.numbers-only.example.json` (text option off). The machine-readable schema is `schemas/submission.schema.json`.

### Top level

| Field | Required | Meaning |
|:---|:---|:---|
| `schema_version` | yes | `"1.0"` for summary submissions, `"1.1"` for matrices, `"1.2"` for harness metadata or `"1.3"` for matrices with token breakdowns. |
| `submission_id` | yes | Random lowercase UUID made by the client. The backend can use it to ignore a retried upload. It identifies the file, not the person. |
| `created_at` | yes | UTC time, like `2026-11-29T22:00:00Z`. |
| `agentopt_version` | no | Package version that produced the file. |
| `consent` | yes | The two choices above, plus optional `notice_version`. |
| `benchmark` | yes | What was evaluated. |
| `run` | yes | How complete the results are. |
| `numerical_results`, `questions_and_responses` | by consent | See above. |

### `benchmark`

| Field | Required | Meaning |
|:---|:---|:---|
| `name` | yes | Short name chosen by the user (1 to 200 characters). |
| `description` | no | Up to 2,000 characters. |
| `metric` | no | What `accuracy` measures, for example `exact match`. |
| `roles` | yes | The workflow roles being assigned models, for example `["planner", "solver"]`. |
| `num_questions` | yes | Number of questions in the benchmark. |

### `run`: full results or estimates

AgentOpt can stop a search early, so a file may hold partial evaluations. `results_kind` makes that explicit:

| Field | Meaning |
|:---|:---|
| `results_kind` | `"full"` when every configuration was evaluated on every question; otherwise `"estimate"`. |
| `total_configurations` | Size of the search space. |
| `evaluated_cells` | Number of successful configuration and question evaluations (`total_evaluations` in `results.json`). |
| `method`, `objective_mode`, `stop_reason`, `selection_cost_usd`, `selection_wall_time_seconds` | Optional context copied from `results.json`. |

`results_kind` must agree with the counts: `full` exactly when `evaluated_cells = total_configurations x num_questions`. Websites should label estimates as such and should not mix them into full-result frontiers without saying so.

### `numerical_results`

One entry per evaluated configuration.

| Field | Required | Source in `results.json` |
|:---|:---|:---|
| `config` | yes | `combo`, for example `{"planner": "gpt-4o-mini", "solver": "gpt-4o"}`. Older files without `combo` are parsed from `model_name`. |
| `label` | no | `model_name`. |
| `accuracy` | yes | `accuracy`: mean score over the evaluated questions. |
| `latency_seconds` | yes | `latency_seconds`: mean per question, as measured by the package. |
| `cost_usd_per_sample` | no | Matrices use the mean deployment cost of observed datapoints, including applicable rates for token subsets. Summaries use the aggregate price calculation. Unknown cost is `null`. |
| `input_tokens`, `output_tokens` | no | Token counts by model. |
| `num_samples` | yes | Questions evaluated for this configuration. |
| `is_best` | no | Whether the run marked it best. At most one. |
| `datapoints` | no | Per-question `index`, `score`, `latency_seconds`, token totals when available and per-model `token_details` in 1.3. When present, `num_samples` must equal its length and `accuracy` must equal the mean score. |

### `questions_and_responses`

| Field | Required | Meaning |
|:---|:---|:---|
| `datapoint_index` | yes | Question index, matching `datapoints[].index` when both sections are shared. |
| `question` | yes | Question text (up to 20,000 characters). |
| `reference_answer` | no | Expected answer, or `null`. |
| `responses` | yes | List of `{config, response, score?}`, one per configuration whose answer is shared. |

This section does not depend on `numerical_results`, so it stays valid when the numbers are turned off.

## Validation

The validator uses only the Python standard library:

```bash
python scripts/validate_submission.py validate submission.json
python scripts/validate_submission.py build results.json --name "My benchmark" --num-questions 200 \
    --text-records records.json --out submission.json     # leave out --text-records if the user declined
```

It checks types and size limits, rejects unknown fields, enforces the consent rules, checks that counts, means and `results_kind` agree, rejects duplicate configurations and question indexes, and rejects strings that look like credentials (API keys, private keys) anywhere free text is allowed. `build` runs the same checks before writing the file.

Size limits in 1.0: up to 10,000 configurations, 100,000 questions, 20 roles, 20,000 characters per question and 50,000 per response. The backend may set lower request limits.

## Send a saved submission to the local API

From a checkout with AgentOpt installed, start the receiver in one terminal.

```shell
agentopt serve-submissions
```

The receiver listens on `127.0.0.1:8765` and prints the path of its SQLite database
(default `instance/submissions.sqlite3` in the working directory). Use `--database PATH` and
`--port PORT` to change these settings. Run the benchmark in a second terminal;
pass `--submission-port 8765` to target that local receiver, or supply its configured port.
To retry a saved file manually, use the following command (`curl.exe` on Windows PowerShell).

```shell
curl -i -H "Content-Type: application/json" --data-binary "@submission.json" http://127.0.0.1:8765/v1/submissions
```

For a team upload, use the same HTTPS URL you passed to `--submission-url` in place
of the localhost URL above. Send the saved file as-is to reuse its submission ID.

The API validates each file (up to 32 MiB) and checks both sharing choices before opening a write
transaction. A new submission returns HTTP 201 and its ID. Reposting the same JSON with the same ID
returns 200. Reusing that ID for different content returns 409 and preserves the original.
Malformed JSON returns 400. A format or consent mismatch, including both options disabled, returns 422.

Each accepted ID has one row in `submissions`. Its `result_json` contains the envelope, matrix
and numerical results as supplied. For text sharing, a separate row in `submission_text`
holds `records_json` under the same ID. The receiver commits both together.
To inspect stored runs without reading any questions or answers, query the database:

```sql
SELECT submission_id, json_extract(result_json, '$.benchmark.name') AS benchmark,
       json_extract(result_json, '$.run.evaluated_cells') AS evaluated_cells
FROM submissions;
```

## Notes for the backend

- Treat every upload as untrusted. Re-run these checks on the server and apply your own sanitizing; client-side validation is a courtesy only.
- Store `questions_and_responses` separately from `numerical_results`, with its own access and retention rules, because of the privacy difference.
- The file has no user identifier or API key by design. Authentication, rate limiting, and deleting a user's data on request are backend decisions that this format does not cover.
- Display only `numerical_results` by default. Showing question or response text publicly should be a separate decision.
- Interpret matrix latencies according to `matrix.latency_metric`. For older summaries, consult the benchmark description before comparing latency across runs.


## Preview stored runs in the local Pareto Explorer

From the repository root, build a dedicated site directory and start the receiver
with the local Explorer enabled. Keep the database outside the built site directory.

```sh
python -m pip install -e ".[docs]"
python -m mkdocs build -d site
agentopt serve-submissions --database instance/submissions.sqlite3 --explorer-site site
```

Open http://127.0.0.1:8765/benchmark-results/frontiers/ . In another terminal
build and submit the recorded, numbers-only HotpotQA run:

```sh
python scripts/validate_submission.py build-replay examples/selection/hotpotqa-upload-full.json --out hotpotqa-full.json
curl -H "Content-Type: application/json" --data-binary @hotpotqa-full.json http://127.0.0.1:8765/v1/submissions
```

Refresh the page and select HotpotQA under **Submitted runs**. The numerical
view appends eligible runs to the built paper benchmarks on each request.
It includes version 1.1 through 1.3 full and sparse matrices with numerical sharing enabled and a
known cost for every observed cell. Distinct assignments include the model mapping and any harness identity fields. Quality and latency are per-question averages, and deployment cost
is USD per 1,000 queries. The chart identifies the latency definition and
evaluated-cell coverage. Text records remain in the receiver's separate table.
For sparse runs, each point averages only the questions measured for that assignment.
Untested assignments contribute to the coverage denominator and have no point on the plot.
The observed frontier can change as new questions are evaluated. Runs with unknown deployment
cost remain in storage. The normal GitHub Pages build uses its static data.
