---
name: agentopt
description: Use when the user wants to pick the best LLM model (or combination of models) for a multi-step agent pipeline by running offline evaluation, including when no eval dataset exists yet and one must be generated. Trigger phrases include "which model should I use", "benchmark my planner/solver", "compare GPT-4o vs GPT-4o-mini for my agent", "model selection for my agent", "offline eval of model combos", "generate an eval dataset".
metadata:
  short-description: Pick model combos and create offline eval data when needed
---

# AgentOpt

## When to use this skill

Trigger when the user asks to:
- choose among candidate LLMs for an agent with one or more LLM-calling steps (planner, solver, reviewer, etc.),
- benchmark an agent pipeline against a labeled dataset,
- tune a concurrency/cost budget for an evaluation run,
- produce shareable artifacts (ranked CSV, best config YAML) from a model-selection run.

Do not trigger for: online A/B testing, pure prompt optimization, single-model evaluation.

## Prerequisites

- Use Python 3.12 or later. From the repository root, run `python -m pip install -e . openai` for the selector and OpenAI benchmark runner. Run `agentopt-benchmark --help` to see the CLI options.
- For Bayesian optimization, also run `python -m pip install -e ".[bayesian]"`.

- API keys in env for each provider the candidate models use (e.g. `OPENAI_API_KEY`).
- Preferred: labeled offline dataset as `(input_data, expected_answer)` pairs.
- If no dataset exists: generate a draft eval dataset with the workflow in "Create an eval dataset from scratch" before running model selection.

## Minimal end-to-end example

Compare two models for one answering step using the benchmark runner’s OpenAI agent and exact-match scorer. Set `OPENAI_API_KEY` and choose models available to your account. The example makes model calls and keeps the evaluation results local.

```python
from pathlib import Path

from agentopt import ModelSelector
from agentopt.benchmark_runner import AnswerAgent, eval_fn

dataset = [("What is 2+2?", "4"), ("Capital of France?", "Paris")]
selector = ModelSelector(
    agent=AnswerAgent,
    models={"answer": ["gpt-4o-mini", "gpt-4.1-nano"]},
    eval_fn=eval_fn,
    dataset=dataset,
    method="auto",
    objective_mode="single",
    upload=False,
)

results = selector.select_best(parallel=True, max_concurrent=4, show_ui=False)
results.print_summary()
Path("artifacts").mkdir(exist_ok=True)
results.to_csv("artifacts/results.csv")
if results.get_best_combo() is not None:
    results.export_config("artifacts/best_config.yaml")
print("Best combination:", results.get_best_combo(), "Search cost (USD):", results.selection_cost)
```

For a multi-step agent, see `examples/selection/local/custom_agent.py` in the repository.

---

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
            continue
        rows.append((obj["input"], obj["expected"]))
        if limit and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("No labeled rows found.")
    return rows
```

### 2a. Create an eval dataset from scratch

Use this when the user has no labeled eval dataset. The goal is not to create a perfect benchmark automatically; it is to create a usable first offline eval set that can be inspected, refined, and versioned.

Workflow:

1. Ask the user for the task contract:
   - what the agent is supposed to do,
   - input fields,
   - output format,
   - success criteria,
   - known hard cases.

2. Use an LLM to generate diverse candidate inputs:
   - include easy, medium, hard, and edge-case examples,
   - avoid near-duplicates,
   - include realistic failure modes,
   - create at least 30 examples for a smoke eval and 100+ for a more useful eval.

3. Use an LLM to generate a scoring rubric:
   - exact-match fields when possible,
   - semantic criteria when exact match is too strict,
   - disqualifying errors,
   - optional partial-credit scale from `0.0` to `1.0`.

4. Run a strong reference model or agent to obtain expected outputs:
   - use the strongest available model (for example Opus 4.6 if available, GPT-4.1/4o class, or the user's current best model),
   - store both the raw reference output and the normalized expected answer.

5. Iterate once on inputs and rubric:
   - remove trivial examples the reference model solves too easily,
   - add harder cases where outputs expose ambiguity,
   - tighten rubric criteria where scoring is unclear,
   - keep a small sample for human inspection.

6. Save JSONL artifacts:
   - `eval_dataset.jsonl` with `input`, `expected`, `rubric`, and `id`,
   - `dataset_manifest.json` with generator model, reference model, date, size, and labeling policy.

Recommended JSONL row:

```json
{"id":"synthetic-0001","input":{"question":"..."},"expected":"...","rubric":{"score_type":"semantic","criteria":["..."],"disqualifiers":["..."]},"source":"synthetic_llm_generated","reference_model":"best_available"}
```

Loader:

```python
def load_generated_eval(path, limit=None):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        rows.append((obj["input"], {"expected": obj["expected"], "rubric": obj.get("rubric", {})}))
        if limit and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("No generated eval rows found.")
    return rows
```

Rubric-aware `eval_fn` pattern:

```python
def eval_fn(expected_obj, actual):
    expected = expected_obj["expected"] if isinstance(expected_obj, dict) else expected_obj
    text = actual.get("answer", str(actual)) if isinstance(actual, dict) else str(actual)
    return 1.0 if str(expected).lower() in text.lower() else 0.0
```

Important safeguards:

- Mark generated datasets clearly as synthetic; do not present them as human-labeled benchmarks.
- Keep generated inputs, rubric, and reference outputs so the dataset can be audited.
- Prefer human review for a small sample before using results to make expensive model decisions.
- Do not let the same weak candidate model generate labels for its own evaluation.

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

For run metadata:

```python
from datetime import datetime, timezone
import json

with open("artifacts/run_metadata.json", "w", encoding="utf-8") as f:
    json.dump({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": "auto",
        "parallel": True,
        "max_concurrent": 4,
        "dataset_size": len(dataset),
        "selection_wall_time_seconds": results.selection_wall_time_seconds,
        "selection_cost_usd": results.selection_cost,
        "best_combo": results.get_best_combo(),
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
