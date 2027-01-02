# AgentOpt evaluation reference

Apply the approval and per-run sharing rules in [SKILL.md](../SKILL.md) before running examples. Paths under docs, examples or src refer to the AgentOpt source checkout.

## Run the user's workflow

Use the user's four verified inputs after approval. Here `MyAgent`, `models`, `dataset` and `eval_fn` come from the project or a thin adapter. Set `approved_benchmark_name` to the display name confirmed in the plan. Set `approved_budget_usd` to the agreed positive search allowance for paid work. Use a fresh output directory. The example below returns a quality–cost frontier. It runs locally. Replace `upload=False` only for approved categories using the explicit settings in [SKILL.md](../SKILL.md).

```python
from agentopt import ModelSelector

selector = ModelSelector(
    agent=MyAgent,
    models=models,
    dataset=dataset,
    benchmark_name=approved_benchmark_name,
    eval_fn=eval_fn,
    method="auto",
    objective_mode="multi",
    max_search_cost_usd=approved_budget_usd,
    upload=False,
)
results = selector.select_best(parallel=False, show_ui=False)
for option in results.get_recommendations():
    print(option.combo, option.conservative_accuracy, option.conservative_cost_usd)
```

Before starting paid calls, confirm the scorer's range. Gittins defaults to `score_bounds=(0, 1)`. For a percentage scorer returning values from 0 to 100, pass `score_bounds=(0, 100)` to the selector and keep the original scale.

For an adapter example, see `examples/selection/local/custom_agent.py` in the source checkout. Keep the user's actual model assignments, allowed alternatives, dataset and scorer.

## Customization

### 1. Agent contract

AgentOpt instantiates the user's agent with a combo dict and calls `run` per datapoint. Duck-typed — no base class.

```python
class MyAgent:
    def __init__(self, models):           # models = {"planner": "gpt-4o-mini", ...}
        ...
    def run(self, input_data):            # returns anything eval_fn can score
        ...
```

Keep node keys in `models` (the dict) aligned with the keys your `__init__` reads.

### 2. Dataset

Required shape: indexable, non-empty, elements unpack as `(input_data, expected)`.

```python
dataset = [
    ({"question": "..."}, "expected-answer"),
    ...
]
```

JSONL loader (recommended for reproducibility):

```python
import json
from pathlib import Path

def load_offline_dataset(path, limit=None):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        if "input" not in obj or "expected" not in obj:
            raise ValueError("Each row needs input and expected")
        rows.append((obj["input"], obj["expected"]))
        if limit and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("No labeled rows found.")
    return rows
```

### 2a. Use the existing scoring function

Locate the callable and verify argument order. AgentOpt calls `eval_fn(expected, actual)` for the output of `run(input_data)`. Confirm the score scale and that higher means better. Adapt argument order only if the existing interface requires it. Stop and request clarification on invalid rows, mismatched input shapes or an ambiguous scoring rule. Never silently drop data, create examples, fabricate labels or design a new metric.

For short text answers only, the user can explicitly select `agentopt.benchmark_runner.eval_fn`. It trims surrounding whitespace, ignores case and returns 1 for an exact match and 0 otherwise. The built-in CLI also uses this rule. It is unsuitable for tasks that need custom grading. The CLI loader requires nonempty strings for both fields. The Python interface accepts other data types as supported by the workflow and scorer.

Run selection only on the designated search data. If the user provides separate validation data, compare shortlisted configurations against the current assignment there after selection, within the approved budget.

### 3. Model space

`models` is `{node_name: [candidate, ...]}`. Cartesian product defines the combo space.

```python
models = {
    "planner": ["gpt-4o-mini", "gpt-4.1"],
    "solver":  ["gpt-4o-mini", "gpt-4.1"],
}
```

Candidates may be model-name strings or framework-specific LLM instances, as long as your agent wrapper consumes them.

### 4. Select a method and a stopping rule

Pass `method`, `objective_mode`, and the budget parameters to `ModelSelector(...)`. Single mode optimizes one score. Multi mode recommends trade-offs between quality and deployment cost.

| Method | Objective modes | Evaluation allowance |
|---|---|---|
| `auto` (default), `gittins` | Single and multi | Uniform warm start followed by adaptive sampling. Accepts a cell budget and an optional soft dollar cap. |
| `random_configurations` | Single and multi | Samples whole configurations and evaluates every question for each. Single mode also accepts `random`. |
| `random_questions` | Single and multi | Samples questions and evaluates every configuration on each. Both random methods take a cell budget and require room for at least one complete unit. |
| `ucb` (SDK alias `matrix_ucb`) | Single | Samples adaptive batches of cells. Accepts a cell fraction and an optional soft dollar cap. |
| `bayesian` | Single | `sample_fraction` applies to configurations, each evaluated on the full dataset. Samples at least two configurations when available. Accepts an optional soft dollar cap. |

For Gittins with 3 configurations and 100 questions, each configuration–question pair is one cell. Users can combine these controls:

- **Percentage**. `observation_budget_fraction=0.2` allows up to 60 of the 300 cells, including warm start. Fractional counts round up. The cap must cover one batch per configuration, or all its questions when fewer are available. The CLI spelling is `--evaluation-fraction 0.2`.
- **Money**. `max_search_cost_usd=2.0` sets a soft cap of $2 in new evaluation charges. Scheduled calls can finish above the cap. The CLI spelling is `--max-search-cost-usd 2.0`.
- **Algorithmic stopping**. Single mode reports `stop_recommended` and continues by default. Pass `stop_on_recommendation=True` or `--stop-on-recommendation` to finish when the algorithm advises stopping. Multi mode uses its own direction/eta stopping rule automatically and accepts the same percentage and dollar controls.

In either mode, call `selector.request_stop()` or press Ctrl+C in the benchmark CLI to finish after scheduled work. Inspect `results.stop_reason` for the actual reason. For custom prices use `model_prices`. Single mode also accepts `lambda_cost` and `lambda_latency` for a weighted deployment objective. See `docs/api/selectors.md` for the formulas and method-specific limits.

### 5. Concurrency

Pass `parallel=True, max_concurrent=4` to `select_best` to allow concurrent agent evaluations where supported. An evaluation can issue multiple model calls. Gittins accepts a separate `warm_start_max_concurrent` on `select_best`. Random questions runs sequential shared-question sweeps. See `docs/concepts/parallelism.md` for each method’s scheduling behavior.

### 6. Results and export

- Use `print_summary()` to inspect the run and `to_csv(path)` to export the recorded per-configuration results.
- In single mode, `get_best_combo()` returns a mapping from node names to models once a recommendation is eligible. Check for `None` before calling `export_config(path)`.
- In multi mode, use `get_recommendations()` for the quality–cost set or `choose(max_cost_usd=...)` for a deployment choice. The set can be empty, and a constraint can leave no eligible choice.
- `selection_cost` records search spending and `selection_wall_time_seconds` records elapsed time.

For the multi-objective `auto` example above, save run metadata as follows.

```python
from datetime import datetime, timezone
from pathlib import Path
import json

Path("artifacts").mkdir(parents=True, exist_ok=True)
with open("artifacts/run_metadata.json", "w", encoding="utf-8") as f:
    json.dump({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": "auto",
        "parallel": False,
        "dataset_size": len(dataset),
        "selection_wall_time_seconds": results.selection_wall_time_seconds,
        "selection_cost_usd": results.selection_cost,
        "recommendations": [item.combo for item in results.get_recommendations()],
    }, f, indent=2)
```

For benchmark sharing options, consent and submission fields, see `docs/submission-format.md`.

---

## Verification

1. Inspect the final snapshot’s `stop_reason`, recorded observations and cost. A budget or manual stop can leave some combinations partially evaluated.
2. For a run with observations, check that the CSV contains the evaluated configurations. For a single-objective winner, check that its mapping uses the expected node keys and its exported YAML lists the selected models.
3. For a multi-objective run, inspect the recommended quality–cost trade-offs. A run stopped during warm start can have observations and an empty recommendation set.

## Troubleshooting

- **`TypeError` on dataset**: elements must unpack as `(input, expected)`; sequence must be non-empty.
- **No token/cost tracking**: LLM calls must go through a supported HTTP stack — `LLMTracker` uses transport interception.
- **Too slow**: check the method’s concurrency behavior, shrink the combo space, or set a smaller evaluation budget that still covers warm start.
- **Unstable rankings**: grow the dataset; enforce deterministic prompts (temperature=0) where feasible.
- **Expensive reruns**: pass `tracker=LLMTracker(cache_dir=".agentopt_cache")` to `ModelSelector` for on-disk call cache.

## Repo pointers

- Public API: `src/agentopt/__init__.py`
- Selector base + concurrency split: `src/agentopt/model_selection/base.py`
- Method implementations: `src/agentopt/model_selection/`
- Quickstart: `docs/getting-started/quickstart.md`
- Selector reference: `docs/api/selectors.md`
- End-to-end examples: `examples/`
