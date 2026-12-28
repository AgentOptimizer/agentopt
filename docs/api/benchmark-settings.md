# Benchmark settings

[Return to the benchmark guide](../getting-started/your-benchmark.md) for a local run. For a single role, use `agentopt-benchmark --help` to review command options.

## Choose an algorithm and change defaults

The default is `method="auto"`, `objective_mode="single"`: Gittins recommends
one configuration, with `cost_scaling_factor=1e-4` for search cost and no
deployment cost or latency penalty. A budget is optional. Without a user stop or
an explicit limit, single-objective Gittins and both random methods can evaluate
the full finite grid. Multi-objective Gittins also has an algorithmic termination
rule.

| `method` | Single objective | Multiple objectives |
|---|---|---|
| `auto`, `gittins` | Gittins winner | Quality–cost frontier by default, with [optional latency in source builds](selectors.md#latency-support) |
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
| `select_best(parallel=..., max_concurrent=...)` | Gittins uses parallel warm-up by default, with four slots at the default batch size. Pass `parallel=False` for serial Gittins evaluation. Set `max_concurrent` to cap both phases. UCB uses `max_concurrent` for both its batch size and concurrency and ignores `parallel`. |
| `seed` | Gittins/random default `42`; UCB defaults to `None`. Controls selection sampling, not model-provider randomness. Bayesian optimization has no selector `seed` argument. |
| `score_bounds` | Gittins/random default `(0.0, 1.0)`. Must contain every score returned by the scorer. |
| `model_prices` | Optional mapping of model name to `input_price` and `output_price`, in USD per million tokens. Supply it for unknown models or price overrides. |
| `tracker` | Optional `LLMTracker`, for example with a `cache_dir` for disk caching. |

Gittins and random selectors require tracked token usage and known nonnegative
prices for every evaluated workflow. Changing the scorer or agent must preserve
that tracking. The [selector API reference](selectors.md) also documents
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
