# Run your own benchmark

Bring a workflow, candidate models, labeled examples and a scorer. Use the terminal for a single short answer or [connect a multi-role agent in Python](#connect-your-agent-and-display-live-results).

Before a paid run, check that AgentOpt can [track token usage](../api/tracker.md) and [price each model](../api/selectors.md#custom-model-pricing). Gittins needs both. Examples here keep uploads off. The $1 search budget is a soft limit and scheduled calls can exceed it.

For an online chart, [enable numerical sharing](../data-sharing.md#get-a-public-result-link) before running. Private traces are optional.

## Prepare examples and a scorer

The Python API accepts a nonempty sequence of `(input_data, expected_answer)`
pairs. For a text task, a JSONL file is a convenient way to store them:

```json
{"input": "What is 2 + 2? Reply with only the answer.", "expected": "4"}
{"input": "What is the capital of France? Reply with only the answer.", "expected": "Paris"}
```

The terminal runner requires nonempty strings for both `input` and `expected`.
Each line is one JSON object. Load the records and convert them to pairs before
passing them to the selector; `dataset` does not accept a filename or a generator.
The example runner supplies a validated loader and an exact-match scorer for short answers.

```python
from agentopt.benchmark_runner import load_dataset, eval_fn

dataset = load_dataset("my_benchmark.jsonl")
```

<details markdown>
<summary>Custom loaders, scorers and score ranges</summary>

For custom records, you can also load and score them in your application:

```python
import json
from pathlib import Path

records = [json.loads(line) for line in Path("my_benchmark.jsonl").read_text(
    encoding="utf-8"
).splitlines() if line.strip()]
dataset = [(record["input"], record["expected"]) for record in records]
if not dataset:
    raise ValueError("Provide at least one benchmark example")

def eval_fn(expected, actual):
    return float(str(expected).strip().casefold() == str(actual).strip().casefold())
```

`eval_fn(expected, actual)` is synchronous and returns a boolean or a finite
numeric score; higher is better. This scorer uses exact matching after trimming
whitespace and ignoring case. Replace it with a task-appropriate metric, such as
answer extraction followed by numerical comparison. Gittins and random methods
expect scores in `[0, 1]` by default; set `score_bounds=(low, high)` for a different
range. The result field named `accuracy` contains your metric's mean, even if
that metric is not classification accuracy.

Inputs and reference answers can also be dictionaries or other Python objects.
Your agent's `run(input_data)` must accept the input, and your scorer must handle
the expected answer and agent output. Convert CSV, Hugging Face, or other data
sources into the same sequence of pairs. Use representative examples for model
selection and a separate held-out set when reporting generalization performance.

</details>

## Try a complete terminal run

Follow the [CLI setup](index.md#cli) to install the checkout and configure model access. From the repository root, replace the sample data with your own JSONL file. This calls the selected model providers.

```bash
agentopt-benchmark --dataset my_benchmark.jsonl --models gpt-4o-mini gpt-4.1-nano --max-search-cost-usd 1 --output results.json --no-upload --no-live-plot
```

The runner uses one model role and case-insensitive exact match after trimming whitespace. It reports progress and a single recommendation by default. Add `--objective-mode multi` for quality–cost alternatives. For a different scorer or a multi-step workflow, use Python below.

Press **Ctrl+C** once to request a stop. Let scheduled work finish so the runner can write `results.json`. It saves traces beside the result under `traces/<run-id>/`. [Review sharing options](../data-sharing.md).

<details markdown>
<summary>If a run fails</summary>

If authentication, rate limits, model calls, or scoring fail, the runner prints
an English error and exits with a nonzero status. Correct the credentials,
quota/concurrency, agent, or scorer before retrying. It does not print raw
provider response bodies or reference answers in its error messages.

When a result snapshot is available, it is saved separately as
`results.partial.json` (or `<output-stem>.partial.json` for your output path),
leaving the complete output file untouched. The file includes `is_partial`,
`failure_message`, and `snapshot_scope`. It contains the last available snapshot;
failed or unfinished work and its charges may be missing. If no snapshot is
available, or saving fails, the terminal explicitly says no results were saved.
Partial results are for inspection, not a resumable checkpoint.

</details>

## Watch the estimated Pareto frontier

For a desktop quality–cost chart, replace `--no-live-plot` in the terminal command with `--objective-mode multi --live-plot`. The standard installation includes Matplotlib. The window needs a desktop backend.

This command calls the selected model APIs. The window shows completed
evaluations as a percentage of all model combinations × benchmark questions,
along with cumulative evaluation spend. The Pareto chart and recommendation
cards show conservative estimates for quality and deployment cost in USD per
1,000 queries. Each card includes its evaluated question count. With questions
still untested, Gittins discounts its score estimate and adds an uncertainty
allowance to its cost estimate. A positive cost estimate can therefore appear
while evaluation spend is zero. The desktop chart and cards display the score
within the scorer's configured range. The selector uses the original estimates
for ranking. Once every question for a configuration has been tested, its point
shows its measured means.

<details markdown>
<summary>See the recorded HotpotQA windows and chart controls</summary>

These two windows replay the same 100 planner–solver assignments on 200 HotpotQA questions. Each search reveals recorded token-level F1 and cost only for the assignment and question it selects. The spend shown is the historical cost of those evaluations.

![Gittins rank history with two recommendation cards and the first suggested stop](../assets/hotpotqa-single-ui.png)

In single-objective mode the two curves track ranks. At each checkpoint a different assignment can take either rank. The line estimates mean F1 over all 200 questions, and the band spans one posterior standard deviation on either side. **Suggested stop** marks the first time Gittins advised stopping. Here the first suggestion came at 8,236 evaluations. The run continued to its limit of 10,000/20,000 cells.

![CC-Gittins estimated quality versus deployment cost per 1,000 queries, with numbered recommendations](../assets/hotpotqa-multi-ui.png)

In multi-objective mode the cards run from lowest to highest estimated deployment cost. The chart discounts quality and adds a cost allowance for configurations with untested questions. The header counts evaluated cells across the entire matrix; each card counts questions for just that assignment. Here the search used 50% of the matrix, but the first card already shows 200/200 questions.

The header names the selection algorithm. Click a point or its number to
highlight the corresponding recommendation and bring its card into view.
The chart automatically fits the frontier. Short lines connect crowded labels
to their points. Click a recommendation card to highlight its point and number.
At a shared point, two to four numbers appear side by side when space permits. Each number selects its own card.
For five or more coincident combinations, click the count beside the point to see all matching cards. **Show all**
returns to the full list.
Scroll or drag the scrollbar in the recommendations panel to browse longer lists.

</details>

**Pause** holds the search after the current evaluation batch; **Continue**
resumes it; **Finish** requests a final result after scheduled work completes.
Closing the window also requests a finish. The saved JSON contains the final
selection results. These controls do not cancel calls already in flight, and
the JSON report is not a restart file. Gittins separately saves each successful
cell to a SQLite checkpoint. Re-running the same command restores saved work;
Finish and window close keep that checkpoint. The final figure is saved beside the result JSON. Use `--plot-output` to choose a different path.

In Python, pass `show_ui=True` to `select_best()` on the main thread with a desktop backend. Use `show_ui=False` for scripts and headless jobs. The desktop chart shows quality and cost even when using the [source build’s optional third objective](../api/selectors.md#latency-support).

## Connect your agent and display live results

An agent is a class with `__init__(self, models)` and `run(self, input_data)`;
`models` contains the selected candidate for each node. No AgentOpt base class is
required. The [Quick Start](quickstart.md) defines a two-step `MyAgent` using this
interface. With that class and the dataset and scorer above, the following example prints progress in the terminal. Set `show_ui=True` for the desktop view.

```python
from pathlib import Path
from threading import Event
from agentopt import ModelSelector

stop = Event()
objective_mode = "multi"  # use "single" for one recommendation

selector = ModelSelector(
    agent=MyAgent,
    models={
        "planner": ["gpt-4o-mini", "gpt-4.1-nano"],
        "solver": ["gpt-4o-mini", "gpt-4.1-nano"],
    },
    dataset=dataset,
    eval_fn=eval_fn,
    objective_mode=objective_mode, upload=False, max_search_cost_usd=1.0,
)

def show_progress(snapshot):
    spend = snapshot.selection_cost
    spend_text = "unavailable" if spend is None else f"${spend:.6f}"
    print(f"Evaluations: {snapshot.total_evaluations}; search cost: {spend_text}")
    if objective_mode == "multi":
        candidates = snapshot.get_recommendations()
        if not candidates:
            print("Collecting observations; no recommendation yet.")
        for candidate in candidates:
            print(candidate.combo, candidate.conservative_accuracy,
                  candidate.conservative_cost_usd)
    else:
        print("Current recommendation:", snapshot.get_best_combo())
    if snapshot.stop_recommended and not snapshot.is_final:
        print("Gittins recommends stopping; you may stop now or continue evaluating.")
    if snapshot.is_final:
        print("Finished:", snapshot.stop_reason)

results = selector.select_best(
    parallel=True, max_concurrent=4, show_ui=False,
    on_update=show_progress, stop_event=stop,
)
Path("results.json").write_text(results.model_dump_json(indent=2), encoding="utf-8")
```

<details markdown>
<summary>Callbacks, update timing and deployment preferences</summary>

To connect a Stop button, run selection in a worker thread and have the button
call `stop.set()` or `selector.request_stop()`. The callback executes in the
selection thread: send snapshots to your UI using that framework's thread-safe
mechanism. `selector.latest_results` provides a copy of the latest snapshot for
polling. A callback can also request a stop by returning `False`.

The package supplies progress callbacks, result objects, and the desktop
`LiveParetoPlot` view for multi-objective Gittins searches. A web dashboard or
notebook interface can connect the same callbacks to its own controls.

Updates happen after completed evaluations or batches, not while a model streams
tokens. Gittins needs its uniform warm start before it can recommend a
configuration. Random configurations require a completed configuration; random
questions require a completed sweep across every configuration. Stopping earlier
still returns observed records but can leave the recommendation empty. UCB
recommends from observed configurations; Bayesian optimization recommends only
fully evaluated configurations. See [update boundaries](../api/selectors.md#live-recommendations-and-user-stopping)
for each method.

In single mode, `get_best_combo()` returns the current winner. Gittins bases that
choice on a prediction for the complete supplied dataset; its model predictions
are available through `get_recommendations()`. The raw `results` rows hold the
observed scores. In multi mode, there is no unique best: use
`get_recommendations()` to display the alternatives, then express a preference:

```python
# For multi-objective results:
chosen = results.choose(max_cost_usd=0.01)  # deployment cost per question
if chosen is not None:
    print(chosen.combo)
```

These estimates describe the supplied benchmark. A live recommendation can
change and is not a guarantee of future performance.

</details>

## Stop and keep the result

All supported methods allow a user stop. Stopping is cooperative: the currently
scheduled batch finishes, including requests queued behind a concurrency limit;
no next batch starts. It does not cancel or refund an in-flight model call. The
final snapshot has `is_final=True`; a user stop is recorded as
`stop_reason="user_stopped"`.

Single-objective Gittins also publishes `stop_recommended`. By default,
`stop_on_recommendation=False`, so this is advice and evaluation continues. Set
`stop_on_recommendation=True` to finish automatically on that advice. The advice
may change after further observations. Use `is_final` and `stop_reason`, rather
than the advice flag, to tell whether the run has ended.

Saving `results.model_dump_json()` preserves the evaluation records and result
fields for inspection. When single mode has a winner, you can also export its
model configuration:

```python
if results.get_best_combo() is not None:
    results.export_config("selected_models.yaml")
```

### Continue after closing the window

The benchmark runner automatically enables checkpoints for `auto`/`gittins`.
Its default path is `<output>.checkpoint.sqlite3`; set `--checkpoint PATH` to
choose another location. Run the same command again to continue. Both objective
modes restore saved scores, token counts, latencies, spend and search decisions
without calling the agent or scorer for those cells. The first progress update
shows the restored state rather than replaying old progress on screen.

Python also checkpoints Gittins automatically in both objective modes, with or
without a live window. Run from the same working directory and inspect
`selector.checkpoint_path` for the database under `.agentopt_cache/checkpoints/`.
<details markdown>
<summary>Checkpoint identity, budget changes and recovery</summary>

The default key includes the Python agent and scoring definitions and serializable class settings. Give external
prompts, tool settings and custom provider endpoints a stable `checkpoint_id`
and update it when they change. When a callable captures opaque runtime state,
AgentOpt saves a fresh checkpoint and reports the ID to use on restart. For
non-serializable datasets or model specifications it warns before evaluation
and runs without persistence. For a specific location and workflow version:

```python
selector = ModelSelector(
    agent=MyAgent, models=models, dataset=dataset, eval_fn=eval_fn,
    method="gittins", objective_mode="multi", seed=42,
    upload=False, max_search_cost_usd=1.0,
    checkpoint_path="selection.sqlite3",
    checkpoint_id="my-workflow-and-evaluator-v1",
)
results = selector.select_best(show_ui=False)
```

The checkpoint checks dataset contents and order, ordered model specifications,
seed, prices and algorithm settings. `checkpoint_id` identifies your workflow:
change it when prompts, tools, evaluator code or provider settings change.
Pass `checkpoint_path=None` to disable saving and reuse in Python.
Dataset entries and model specifications must contain plain Python JSON values
or tuples. The checkpoint identity distinguishes tuples from lists, as well as
key and scalar types. With checkpoints enabled, algorithm settings (including
cost/latency weights) cannot be changed on the selector after construction.
To extend a run, create a new selector with the same checkpoint path and
raise the total spending limit (`max_search_cost_usd`), the effective cell
limit (`max_total_question_evaluations` or `observation_budget_fraction`), or
both. For example, raising the cell limit from 400 to 500 allows up to 100
additional cells after 400 have been saved. Previous charges count toward
the new spending limit. Keep the other settings and limits the same. Lowering
either limit or changing the experiment requires a new checkpoint path.
The command-line example derives its workflow ID from its agent/scorer code
and provider base URL. It will reject a changed workflow automatically.

Each successful cell is saved immediately, including cells in an unfinished
batch. An in-flight request whose result was not saved may run again after a
crash. One checkpoint can be used by only one process at a time; its `.lock`
sidecar releases automatically on exit. Symlinks resolve to the same canonical
path; hard-linked checkpoint files are rejected. Keep the SQLite file to continue later.

Format 4 records both total limits. A failed evaluation with measured charges
or missing usage adds a separate attempt ledger and promotes the file to format 5.
Retries count known non-cached charges from earlier attempts toward the cumulative
budget, while only successful cells count toward evaluation coverage. If
`unmeasured_failed_attempts` is positive, reported spend is a lower bound.
The final result and checkpoint count each evaluation attempt with unknown
charges once, even if several HTTP requests time out during that attempt or a
retry succeeds. A hard crash before the attempt is recorded can leave charges
unknown. Older binaries reject format 5; checkpoints
predating format 4 require a fresh path.

With a dollar limit, Gittins, UCB-E and Bayesian search stop scheduling new
evaluations once a dispatched request has an unknown charge. In-flight cells
can finish; the result reports `search_cost_unknown` and the known spend.
Gittins also applies this rule on resume, even after a budget increase, if its
checkpoint still contains an unknown charge.
Finish saves the report and stops this run; it does not discard the checkpoint.
Use a different output/checkpoint path for a fresh run, or `--no-checkpoint` to
disable saving and reuse. Other selection algorithms do not yet support this.

[Disk caching](../concepts/caching.md) is separate: it reuses identical LLM
responses, whereas a checkpoint restores evaluated cells and selection state.

</details>

## Choose an algorithm and change defaults

Start with `method="auto"` for Gittins. [Compare algorithms](../api/benchmark-settings.md#choose-an-algorithm-and-change-defaults) before changing the method.

<a id="set-an-evaluation-allowance-or-dollar-limit"></a>
<a id="tune-behavior-beyond-budgets"></a>

- [Set a search budget](../api/benchmark-settings.md#set-an-evaluation-allowance-or-dollar-limit)
- [Tune parallelism and other settings](../api/benchmark-settings.md#tune-behavior-beyond-budgets)

<a id="contribute-a-benchmark-example"></a>

[Contribute a benchmark example](../api/benchmark-settings.md#contribute-a-benchmark-example)
