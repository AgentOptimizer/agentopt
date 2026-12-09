# Run your own benchmark

AgentOpt evaluates your agent on examples you supply, shows the current model
recommendation as evaluation progresses, and lets you stop with the observations
collected so far. You provide an agent, candidate models, input/answer pairs, and
a scoring function. Your Python program passes the dataset directly to `ModelSelector`.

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
For this format, the example runner below supplies a validated loader:

```python
from agentopt.benchmark_runner import load_dataset

dataset = load_dataset("my_benchmark.jsonl")
```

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

## Try a complete terminal run

The repository includes
[`benchmark_runner.py`](https://github.com/AgentOptimizer/agentopt/blob/main/src/agentopt/benchmark_runner.py)
and a small illustrative dataset. From the repository root, install the checkout
and the OpenAI SDK in a Python 3.12+ environment:

```bash
python -m pip install -e . openai
```

Before the first evaluation for a receiver, the runner shows two sharing options.

1. **Numerical evaluation results** include model assignments, question IDs, scores, latency, costs and token usage.
2. **Question and answer text** includes the original question, the inputs and visible outputs of tracked model calls, any recorded workflow events (including SQL results and fallbacks), and the final answer.

The benchmark command writes traces under `traces/<run-id>/` beside the result JSON for all four sharing choices.

Answer each question with `y` or `n`. On first use, Enter repeats the question. Answering `n` twice runs the evaluation locally. After both answers the runner remembers them for that receiver. Use `--review-sharing` to change them. CI needs saved choices for this receiver or explicit options for this run.

Set `OPENAI_API_KEY` in your environment. The following command makes real API
calls; replace the model names with ones available to your account:

```bash
agentopt-benchmark \
  --dataset examples/selection/benchmark_sample.jsonl \
  --models gpt-4o-mini gpt-4.1-nano \
  --output results.json
```

From a checkout, `python examples/selection/benchmark_runner.py` accepts the same arguments.

| For this run | Append to the command |
| --- | --- |
| Show the frontier in the Explorer using metrics only | `--confirm-sharing --share-numerical-results --no-share-text` |
| Also share questions, model inputs and outputs, workflow records and final answers privately | `--confirm-sharing --share-numerical-results --share-text` |
| Evaluate and save results locally | `--no-upload` |

The runner uses one model node and the exact-match scorer above. Its sample data
illustrates the file format and controls; it is not a benchmark for comparing
model quality. Replace `--dataset` with your own JSONL file. For a multi-step
agent, use the Python integration below and provide candidates for each node.

As work finishes, the terminal displays the evaluation count, search spending,
and current recommendation. Press **Ctrl+C** to request a stop. The runner waits
for scheduled work to finish and saves the final result to `results.json`,
including when you stop before any recommendation is available. Keep the process
running while it finishes that work; force-quitting bypasses this save step.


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

Useful variations, appended to the command above:

| What you want | Arguments |
|---|---|
| Accuracy/cost alternatives | `--objective-mode multi` |
| Random shared questions, about 20% of the dataset | `--method random_questions --evaluation-fraction 0.2` |
| Random complete configurations, about half of the candidates | `--method random_configurations --evaluation-fraction 0.5` |
| UCB with an evaluation allowance | `--method ucb --evaluation-fraction 0.5` |
| Gittins with a soft search-dollar limit | `--max-search-cost-usd 1.0` |
| End automatically on single-objective Gittins advice | `--stop-on-recommendation` |

## Watch the estimated Pareto frontier

The standard installation includes Matplotlib for live plots. With
`--objective-mode multi`, a local interactive terminal opens the window
automatically when a desktop Matplotlib backend is available. Use
`--no-live-plot` for terminal output only, or request the window explicitly:

```bash
python -m pip install -e . openai
python examples/selection/benchmark_runner.py \
  --dataset my_benchmark.jsonl \
  --models gpt-4o-mini gpt-4.1-nano \
  --objective-mode multi --live-plot \
  --output results.json
```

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

These two windows replay the same 100 planner–solver assignments on 200 HotpotQA questions. Each search reveals recorded token-level F1 and cost only for the assignment and question it selects. The spend shown is the historical cost of those evaluations.

![Gittins rank history with two recommendation cards and the first suggested stop](../assets/hotpotqa-single-ui.png)

In single-objective mode the two curves track ranks. At each checkpoint a different assignment can take either rank. The line estimates mean F1 over all 200 questions, and the band spans one posterior standard deviation on either side. **Suggested stop** marks the first time Gittins advised stopping. Here the first suggestion came at 8,236 evaluations. The run continued to its limit of 10,000/20,000 cells.

![CC-Gittins estimated quality versus deployment cost per 1,000 queries, with numbered recommendations](../assets/hotpotqa-multi-ui.png)

In multi-objective mode the cards run from lowest to highest estimated deployment cost. The chart discounts quality and adds a cost allowance for configurations with untested questions. The header counts evaluated cells across the entire matrix; each card counts questions for just that assignment. Here the search used 50% of the matrix, but the first card already shows 200/200 questions.

A single cost/score location sits near the left edge at its score level. Only its actual price is labeled.
The spend card shows `$0` for zero and `<$0.0001` for positive spend below that threshold.
Reopening a single-objective Gittins checkpoint rebuilds the recommended-score history
from saved evaluations. An unchanged checkpoint reuses its previous submission for the
same receiver and sharing settings. New observations can still queue a new snapshot.

The header names the selection algorithm. Click a point or its number to
highlight the corresponding recommendation and bring its card into view.
The chart automatically fits the frontier. Short lines connect crowded labels
to their points. Click a recommendation card to highlight its point and number.
At a shared point, two to four numbers appear side by side when space permits. Each number selects its own card.
For five or more coincident combinations, click the count beside the point to see all matching cards. **Show all**
returns to the full list.
Scroll or drag the scrollbar in the recommendations panel to browse longer lists.

**Pause** holds the search after the current evaluation batch; **Continue**
resumes it; **Finish** requests a final result after scheduled work completes.
Closing the window also requests a finish. The saved JSON contains the final
selection results. These controls do not cancel calls already in flight, and
the JSON report is not a restart file. Gittins separately saves each successful
cell to a SQLite checkpoint. Re-running the same command restores saved work;
Finish and window close keep that checkpoint. The final figure is saved beside the result JSON. Use `--plot-output` to choose a different path.

For an agent with multiple model roles, use the same view with your own
`ModelSelector`. With a `MyAgent` class from the
[Quick Start](quickstart.md), and the `dataset` and `eval_fn` above:

```python
from agentopt import ModelSelector

selector = ModelSelector(
    agent=MyAgent,
    models={
        "planner": ["gpt-4o-mini", "gpt-4.1-nano"],
        "solver": ["gpt-4o-mini", "gpt-4.1-nano"],
    },
    dataset=dataset,
    eval_fn=eval_fn,
    method="gittins",
    objective_mode="multi",
    batch_size=4,                 # questions per configuration in warm-up and per search batch
)
results = selector.select_best(
    warm_start_max_concurrent=12, # optional warm-up slots across configurations (default: batch_size)
)
```

On a local desktop, the benchmark command and Python selectors open a live window.
The single-objective chart tracks the two highest-ranked assignments at each
checkpoint. The cards identify the current assignments and their question counts.
Multi-objective runs show the quality–cost frontier. Headless jobs and worker
threads run without a window. Use `selector.select_best(show_ui=False)`
to disable it, or `show_ui=True` to request it explicitly. Both UI modes honor
the same execution settings. The existing `LiveParetoPlot.run(selector, ...)`
API remains available for custom views. The automatically created window
offers **Open results** and **Open folder** for the JSON and selection plot saved
in the run folder alongside `traces/`.

Warm-up samples the same seeded questions at every concurrency level. Parallel
warm-up fills each free slot across configurations and saves completed cells
individually when checkpointing is enabled. Pause and Finish take effect at the
next safe boundary after in-flight cells finish. Adaptive search starts only after all warm-up cells finish. With a dollar limit, warm-up starts with a single probe and reserves the observed average charge for each in-flight cell (per configuration when available, otherwise pooled). Actual charges can exceed the estimates. Later, each adaptive batch can evaluate all its questions concurrently.
Set `max_concurrent` in `select_best()` to limit both phases, for example when sharing a provider quota.
The recommendations use the agent's actual calls and the supplied benchmark;
they are estimates until the benchmark is fully evaluated.

Small datasets can make a fraction too small to fund a warm start or even one
complete random sampling unit. See the allowance rules below. Run `python
examples/selection/benchmark_runner.py --help` for the runner's options; the
Python API exposes further controls.

## Connect your agent and display live results

An agent is a class with `__init__(self, models)` and `run(self, input_data)`;
`models` contains the selected candidate for each node. No AgentOpt base class is
required. The [Quick Start](quickstart.md) defines a two-step `MyAgent` using this
interface. With that class and the dataset/scorer above:

```python
from pathlib import Path
from threading import Event
from agentopt import ModelSelector

stop = Event()
objective_mode = "single"  # use "multi" for accuracy/cost alternatives

selector = ModelSelector(
    agent=MyAgent,
    models={
        "planner": ["gpt-4o-mini", "gpt-4.1-nano"],
        "solver": ["gpt-4o-mini", "gpt-4.1-nano"],
    },
    dataset=dataset,
    eval_fn=eval_fn,
    objective_mode=objective_mode,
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
    parallel=True, max_concurrent=4,
    on_update=show_progress, stop_event=stop,
)
Path("results.json").write_text(results.model_dump_json(indent=2), encoding="utf-8")
```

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
    checkpoint_path="selection.sqlite3",
    checkpoint_id="my-workflow-and-evaluator-v1",
)
results = selector.select_best()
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

## Choose an algorithm and change defaults

The default is `method="auto"`, `objective_mode="single"`: Gittins recommends
one configuration, with `cost_scaling_factor=1e-4` for search cost and no
deployment cost or latency penalty. A budget is optional. Without a user stop or
an explicit limit, single-objective Gittins and both random methods can evaluate
the full finite grid. Multi-objective Gittins also has an algorithmic termination
rule.

| `method` | Single objective | Multiple objectives |
|---|---|---|
| `auto`, `gittins` | Gittins winner | Gittins accuracy/cost recommendation set |
| `random_configurations` | Random complete configurations | Same sampling, empirical accuracy/cost alternatives |
| `random_questions` | Shared random questions across all configurations | Same sampling, empirical accuracy/cost alternatives |
| `ucb` | UCB adaptive evaluations | Unsupported |
| `bayesian` | Bayesian optimization of complete configurations | Unsupported |

`random` is a single-mode alias for `random_configurations`; `matrix_ucb` is an
alias for `ucb`. Bayesian optimization requires `python -m pip install
"agentopt-py[bayesian]"` (or `python -m pip install -e '.[bayesian]'` in a checkout).
Gittins, random, and UCB are included in the standard installation.

### Set an evaluation allowance or dollar limit

Let K be the number of model configurations and N the number of examples. One
cell is one evaluation of a configuration on a question; the full grid has K × N
cells. For two nodes with two candidates each, K is four.

| Method | Fraction parameter and default | Allowed dollar limit |
|---|---|---|
| Gittins | `observation_budget_fraction=1.0` of K × N cells | `max_search_cost_usd=None` by default |
| Random configurations | `observation_budget_fraction=1.0`, spent on whole N-question configurations | None; actual spending is reported |
| Random questions | `observation_budget_fraction=1.0`, spent on whole K-configuration question sweeps | None; actual spending is reported |
| UCB | `observation_budget_fraction=1.0` of K × N cells | `max_search_cost_usd=None` by default |
| Bayesian optimization | `sample_fraction=0.25` of K configurations, at least two when available | `max_search_cost_usd=None` by default |

A 20% cell allowance does not generally mean 20% of distinct questions. For
`random_questions`, it means approximately 20% of questions shared by every
configuration; for `random_configurations`, approximately 20% of configurations,
each evaluated on every question. Fractions round up to cells, and random methods
only start whole units that fit, so some allowance may remain unused.

Gittins and random methods also accept `max_total_question_evaluations`, combined
with the fractional cap. Gittins must have enough cells for its warm start:
K × `min(batch_size, N)`. Random methods require enough cells for at
least one whole configuration or shared-question sweep. A tiny dollar limit can
stop Gittins during warm start, before any recommendation is available.

Dollar limits apply to new non-cached search charges and are **soft**: scheduled
work can overshoot. Gittins compares recorded cell charges and its next batch
estimate in decimal USD. A batch whose estimated cost exactly matches the
remaining positive budget can start. Inspect `selection_cost` and `search_cost_overshoot_usd`.
Random methods do not accept `max_search_cost_usd`. All methods can use user
stopping with or without an evaluation allowance.

### Tune behavior beyond budgets

Pass selector parameters to `ModelSelector(...)`; pass execution controls to
`select_best(...)`.

| Control | Default and effect |
|---|---|
| `models`, `dataset`, `eval_fn` | You supply the search space, examples, and quality metric. |
| Gittins `cost_scaling_factor` | `1e-4`, single mode only. Scales raw USD search evaluation cost in its index/stopping calculation; it is not a dollar cap. |
| `lambda_cost`, `lambda_latency` | Both `0.0`, single mode only. Penalize normalized deployment cost/latency in the final scalar objective. These are separate from `cost_scaling_factor`. |
| Gittins `stop_on_recommendation` | `False`. Set `True` for automatic stopping on single-objective advice. |
| Gittins `batch_size` | Defaults to `4` for both initial questions per configuration and questions per adaptive visit. A smaller adaptive batch gives more frequent updates and stop checks. |
| `select_best(parallel=False, max_concurrent=20)` | Execution defaults. The runner uses parallel evaluation with a limit of four. UCB uses `max_concurrent` for both its batch size and concurrency and ignores `parallel`. |
| `seed` | Gittins/random default `42`; UCB defaults to `None`. Controls selection sampling, not model-provider randomness. Bayesian optimization has no selector `seed` argument. |
| `score_bounds` | Gittins/random default `(0.0, 1.0)`. Must contain every score returned by the scorer. |
| `model_prices` | Optional mapping of model name to `input_price` and `output_price`, in USD per million tokens. Supply it for unknown models or price overrides. |
| `tracker` | Optional `LLMTracker`, for example with a `cache_dir` for disk caching. |

Gittins and random selectors require tracked token usage and known nonnegative
prices for every evaluated workflow. Changing the scorer or agent must preserve
that tracking. The [selector API reference](../api/selectors.md) also documents
Gittins' prior/noise settings, recommendation conservatism, multi-objective
search parameters, UCB exploration parameter `a`, and Bayesian `batch_size`.

## Contribute a benchmark example

To share an integration with other users, open a pull request to the
[AgentOpt repository](https://github.com/AgentOptimizer/agentopt) with:

1. A runnable example under `examples/selection/`, with the agent, data loading,
   and scoring code. Use `local/` for a framework-specific local integration.
2. A small redistributable sample or instructions to obtain the dataset, its
   source and license, and the split used for selection and final evaluation.
3. A README entry giving the installation steps, credential environment-variable
   names, run command, candidate models, metric, and evaluation limits. Include
   how to see progress, stop, and inspect the saved result.
4. Reproduction details for any reported results: dataset version, model IDs,
   selector parameters and seeds where supported, pricing assumptions, and
   whether cached responses were used.

Keep credentials out of the example and distinguish illustrative output from
measured results. Test data loading and scoring on the small sample; any automated
tests should be able to run without paid model calls. You do not need to contribute
a pull request to run your own private benchmark.
