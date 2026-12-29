# Results

## SelectionResults

Returned by `selector.select_best()`. For shared runs, the [submission ID](../data-sharing.md#check-delivery) is in the separate sharing file.

The result holds every evaluated combination and the metadata needed to inspect, export, and compare them.

| Method | Returns | Description |
|:---|:---|:---|
| `print_summary()` | `None` | Print a ranked table with accuracy, latency, tokens, and price. When any result has `combined_objective` set, the table sorts by that value. |
| `get_best(attribute=None)` | `ModelResult?` | The `is_best` combination. Pass `attribute` to scope the lookup to a single metric track. |
| `get_best_combo()` | `Dict[str, str]?` | Model mapping for the single winner. Use `get_best()` to also read the harness, version and configuration ID. |
| `get_by_attribute(attribute)` | `List[ModelResult]` | All results for a given attribute. |
| `to_csv(path)` | `None` | Export every result to CSV. |
| `export_config(path, api_key_env_vars=None)` | `None` | Export the best combination as a LiteLLM-style YAML config; `api_key_env_vars` overrides per-provider env-var names. |

Iterable: `for result in results: ...` yields `ModelResult`s.

Top-level fields are available on both live snapshots and the final result:

| Field | Meaning |
|:---|:---|
| `results` | Observed configuration results, including partial evaluations where the method supports them. |
| `is_final` | `False` for progress snapshots; `True` for the final callback and returned result. |
| `stop_recommended` | Stopping advice from single-objective Gittins; `False` for other methods. It is independent of whether the run has ended. |
| `stop_reason` | Current phase or final stopping reason. A user-requested stop reports `user_stopped`; adaptive methods report `search_cost_budget` at a dollar cap; UCB reports `evaluation_failed` when an entire acquisition batch produces no observation. |
| `total_evaluations` | Successful configuration–question evaluations represented in the results. Failed evaluations may incur `selection_cost` without increasing this count. |
| `selection_wall_time_seconds` | Elapsed selection time at the snapshot. |
| `selection_cost` | Known non-cached search spending in USD, or `None` when pricing is unavailable. With unmeasured attempts this is a lower bound. |
| `unmeasured_failed_attempts` | Where supported, the number of attempts with an unknown charge, including successful retries with an earlier unmeasured request. |
| `search_cost_overshoot_usd` | Actual spending above the optional soft dollar cap for Gittins, UCB, and Bayesian optimization; zero without a cap. |

Pass `on_update` to `select_best()` to receive independent snapshots.
`selector.latest_results` returns a copy of the latest snapshot, or `None`
before the first update. Observations can appear before a recommendation is
eligible: Gittins needs a complete warm start, and random selection needs a
complete configuration or shared-question sweep. A current recommendation can
change as more data arrives. See [live selection](selectors.md#live-recommendations-and-user-stopping)
for stopping and update boundaries.

### GittinsSelectionResults

Gittins returns a `SelectionResults` subclass with these additional fields:

| Field or method | Meaning |
|:---|:---|
| `objective_mode` | `"single"` or `"multi"`. |
| `recommendations` / `get_recommendations()` | Recommended configurations at the snapshot, with predicted accuracy/cost, standard deviations, conservative coordinates, node-to-model `combo`, and observed sample count. Single mode defaults to zero uncertainty penalty; multi mode defaults to one standard deviation. |
| `stop_reason` | Final reasons include `user_stopped`, `question_budget`, `search_cost_budget`, `warm_start_budget`, `all_arms_completed`, and `gittins_stop` (single with automatic stopping enabled). Live snapshots can report `warming_up` or `running`. |
| `stop_recommended` | Single-objective Gittins' model-based advice to stop. Advice can change with subsequent observations. Advice alone does not end the run: the default `stop_on_recommendation=False` continues evaluating. Check `is_final` and `stop_reason` for actual termination. |
| `total_evaluations` | Successful configuration–question evaluations, including warm start. |
| `search_cost_overshoot_usd` | Actual non-cached spend above the optional soft dollar cap. |
| `direction_eta` | Current multiplier of each search direction. Single mode reports `[1.0]`; its separate `cost_scaling_factor` stays fixed. |
| `choose(max_cost_usd=..., min_score=..., cost_weight=...)` | Select a candidate using conservative deployment criteria; returns a recommendation or `None` if infeasible. |

For the PyPI release, use [quality and cost](selectors.md#latency-support) to choose a recommendation.

`ModelResult.accuracy`, `price`, and `combined_objective` describe observed
data. Recommendation `accuracy` and `cost_usd` predict the supplied dataset's
full mean; `objective` and `conservative_objective` describe the scalar
prediction in single mode. The two kinds of values must not be conflated.
Single mode marks one `is_best` when a candidate is eligible. Multi mode
marks none: use the recommendation set and a deployment preference instead.
See [Gittins](selectors.md#gittins-single-and-multi-objective) for assumptions,
budget guards, and Gaussian uncertainty semantics.

### RandomSelectionResults

Random baselines expose the same recommendation and `choose(...)` interface, plus
`sampling` and `completed_units`. Their score/cost values are empirical means from
complete configurations or shared-question sweeps. Conservative fields equal the
means; zero std fields mean no uncertainty model was fitted. Partial units are
retained in evaluation records but excluded from recommendations. In single
mode, `get_best()` and `get_best_combo()` identify an eligible empirical winner;
in multi mode, use `get_recommendations()` and `choose(...)`. Both random methods
report actual search cost, but do not accept a dollar cap or issue stopping advice.

### Single-objective example

```python
results = selector.select_best(parallel=True)
results.print_summary()

best = results.get_best()
if best is not None:
    price = "unavailable" if best.price is None else f"${best.price:.6f}/sample"
    print(f"Best: {best.model_name}, accuracy={best.accuracy:.1%}, price={price}")

results.to_csv("all_results.csv")
if best is not None:
    results.export_config("optimized_config.yaml")
```

---

## ModelResult

One per evaluated combination. Bayesian optimization can retain an attempted
configuration with no successful observations. Such a row has zero samples
and null accuracy and latency. It is excluded from recommendations, fitting,
ranked summaries and numerical submissions.

| Field | Type | Description |
|:---|:---|:---|
| `model_name` | `str` | Combination label, e.g. `"planner=gpt-4o + solver=gpt-4o-mini"`. |
| `combo` | `Dict[str, str]?` | Primary model by role. |
| `harnesses`, `harness_versions`, `harness_config_ids` | `Dict[str, str]?` | Optional per-role [harness identity](../getting-started/model-harness.md). |
| `accuracy` | `float?` | Mean eval score across evaluated datapoints. |
| `combined_objective` | `float?` | Mean per-datapoint combined score when `lambda_cost` and/or `lambda_latency` were set on the selector; `None` otherwise. See [selectors.md — Combined objective](selectors.md#combined-objective-optional-costlatency-weights). |
| `latency_seconds` | `float?` | Mean latency per datapoint. |
| `input_tokens` | `Dict[str, int]` | Input tokens by model. |
| `output_tokens` | `Dict[str, int]` | Output tokens by model. |
| `attribute` | `str` | Metric track the result was scored under. |
| `is_best` | `bool` | Whether this is the top-ranked combination. |
| `datapoint_results` | `List[DatapointResult]` | Per-datapoint breakdown. |

Properties:

| Property | Returns | |
|:---|:---|:---|
| `total_input_tokens` | `int?` | Sum across models when all counts are known. |
| `total_output_tokens` | `int?` | Sum across models when all counts are known. |
| `price` | `float?` | Per-sample USD cost, or `None` if pricing for any used model is unavailable. |
| `num_samples` | `int` | Number of successful observations. A legacy aggregate without datapoint detail counts as one. |

`str(result)` returns a one-line "name (accuracy: X%, latency: Ys, tokens: {…}, price: $…)" summary.

---

## DatapointResult

Per-datapoint detail inside `ModelResult.datapoint_results`. For type annotations,
import `ModelCall` from `agentopt.evaluation`.

| Field | Type | Description |
|:---|:---|:---|
| `datapoint_index` | `int` | Index in the dataset. |
| `score` | `float` | Eval score. |
| `latency_seconds` | `float` | End-to-end Agent latency including the cache adjustment. |
| `calls` | `List[ModelCall]` | Measured calls by actual model and role. Each entry includes source, cache status and available usage and timing. `cost_usd` holds an explicit charge. For token-priced calls, `call.price(model_prices)` computes the amount from your rates. |
| `cumulative_model_latency_seconds` | `float?` | Sum of all measured call durations, available when every call has a duration. Overlapping calls contribute separately. |
| `deployment_cost_usd` | `float?` | Cost of this datapoint including the deployment value of cache hits. |
| `input_tokens` | `Dict[str, int]` | Input tokens by model. |
| `output_tokens` | `Dict[str, int]` | Output tokens by model. |
