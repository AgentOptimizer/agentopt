# Quick Start

Search model combinations for a multi-step agent using your own evaluation benchmark: inputs, reference answers, and a scoring function.

## Overview

AgentOpt evaluates candidate LLM combinations. Single-objective mode recommends one configuration; multi-objective mode returns an estimated quality–cost Pareto set. Here's the idea:

1. You define an **agent class** — it accepts a model config and runs on a datapoint
2. You provide **candidate models** for each step of your agent
3. AgentOpt tries different combinations, scores them, and reports the best ones

```
┌─────────────────────────────────────────────────────────────────┐
│  models = {                                                     │
│      "planner": ["gpt-4o", "gpt-4o-mini", "gpt-4.1-nano"],    │
│      "solver":  ["gpt-4o", "gpt-4o-mini", "gpt-4.1-nano"],    │
│  }                                                              │
│                                                                 │
│  For each combination (e.g. planner=gpt-4o-mini, solver=gpt-4o)│
│  AgentOpt does:                                                 │
│                                                                 │
│    agent = MyAgent({"planner": "gpt-4o-mini", "solver": "gpt-4o"})
│                                                                 │
│    for input_data, expected in dataset:                         │
│        output = agent.run(input_data)                           │
│        score  = eval_fn(expected, output)                       │
│                                                                 │
│  Then recommends a configuration or quality–cost alternatives.      │
└─────────────────────────────────────────────────────────────────┘
```

Adaptive selectors decide which evaluations to run next based on the observations
collected so far. Parallel evaluation can reduce waiting time, and response
caching can reuse matching requests once a response is available. See
[Run Your Benchmark](your-benchmark.md) for live recommendations and stopping.

---

## Step 1: Define Your Agent

Write a class with two methods:

- `__init__(self, models)` — receives a `dict` mapping step names to model names (e.g. `{"planner": "gpt-4o-mini", "solver": "gpt-4o"}`)
- `run(self, input_data)` — processes one datapoint and returns the output

```python
from openai import OpenAI

class MyAgent:
    def __init__(self, models):
        self.client = OpenAI()
        self.planner_model = models["planner"]
        self.solver_model = models["solver"]

    def run(self, input_data):
        # Step 1: Plan
        plan = self.client.chat.completions.create(
            model=self.planner_model,
            messages=[{"role": "user", "content": f"Plan: {input_data}"}],
        ).choices[0].message.content

        # Step 2: Solve
        answer = self.client.chat.completions.create(
            model=self.solver_model,
            messages=[
                {"role": "system", "content": f"Follow this plan:\n{plan}"},
                {"role": "user", "content": input_data},
            ],
        ).choices[0].message.content
        return answer
```

!!! info "No base class required"
    Just implement `__init__` and `run` — duck typing only. Works with any framework: OpenAI, LangChain, CrewAI, LlamaIndex, etc.

## Step 2: Prepare Your Dataset

Create a list of `(input, expected_output)` tuples:

```python
dataset = [
    ("What is the capital of France?", "Paris"),
    ("What is 2 + 2?", "4"),
    ("What color is the sky on a clear day?", "blue"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("What is H2O commonly known as?", "water"),
    # ... ideally ~100 samples for reliable results
]
```

!!! tip "Dataset size"
    More samples means more reliable rankings. We recommend **50-100 samples** for production decisions, but even 10-20 samples can surface clear winners during development.

## Step 3: Define Your Evaluation Function

Score agent output against the expected answer. Return a `float` in `[0, 1]`:

```python
def eval_fn(expected, actual):
    return 1.0 if expected.lower() in str(actual).lower() else 0.0
```

The `eval_fn` is called on the output of `agent.run(input_data)` for each datapoint.

## Step 4: Search Model Combinations {#step-4-run-model-selection}

```python
from agentopt import ModelSelector

selector = ModelSelector(
    agent=MyAgent,
    models={
        "planner": ["gpt-4o", "gpt-4o-mini", "gpt-4.1-nano"],
        "solver":  ["gpt-4o", "gpt-4o-mini", "gpt-4.1-nano"],
    },
    eval_fn=eval_fn,
    dataset=dataset,
)

results = selector.select_best(parallel=True)
results.print_summary()
```

On a local desktop with an interactive Matplotlib backend, this single-objective example opens a live score chart. After the run finishes, close the chart to print the summary. Headless runs print the summary directly.

The `models` dict maps each step name (matching the keys your `__init__` expects) to a **list of candidates**. AgentOpt picks one from each list, constructs `MyAgent({"planner": pick1, "solver": pick2})`, and evaluates it across your dataset.

With 3 candidates per step and 2 steps, that's 9 combinations. The default `ModelSelector` uses Gittins to allocate further evaluations after a warm start on each combination. Set `observation_budget_fraction` to limit configuration–question evaluations, optionally add `max_search_cost_usd` to limit spending, or stop while watching live recommendations. Single mode advises when to stop but continues by default; use `stop_on_recommendation=True` for automatic stopping. Use `objective_mode="multi"` to inspect accuracy/cost alternatives.

!!! tip "Optional: trade accuracy for cost or latency"
    Add `lambda_cost=0.3` and/or `lambda_latency=0.2` to the selector constructor to rank combinations by a scalar combined objective instead of accuracy alone. Omit them (default `0.0`) for accuracy-first selection. Details: [Combined objective](../api/selectors.md#combined-objective-optional-costlatency-weights).

## Step 5: Use the Results

```python
# Get the recommendation from the single-objective example above
best = results.get_best_combo()
print(best)  # {"planner": "gpt-4o-mini", "solver": "gpt-4.1-nano"}

# Save the result, even if an early stop leaves no eligible recommendation
from pathlib import Path
Path("results.json").write_text(results.model_dump_json(indent=2), encoding="utf-8")
if best is not None:
    results.export_config("optimized_config.yaml")
```

### Optional: explore the Pareto recommendations

To search quality and deployment cost as separate objectives, create the selector in Step 4 with `objective_mode="multi"` before running it. With the default `method="auto"`, this uses CC-Gittins. Then inspect the resulting recommendations and apply a deployment preference:

```python
recommendations = results.get_recommendations()
for recommendation in recommendations:
    print(recommendation.combo)

budget_per_1k_queries = 0.50  # Example budget, in USD.
chosen = results.choose(max_cost_usd=budget_per_1k_queries / 1000)
if chosen is not None:
    selected_models = chosen.combo
    print(selected_models)
else:
    print("No recommended combination fits this budget.")
```

Multi-objective mode does not mark a unique winning combination. The budget rule chooses the highest conservative quality estimate within the cost limit among the current recommendations. Early stopping can leave the set empty, and future observations can change the estimates.

The deployment limit above is **USD per query** in the API, converted from the displayed **USD per 1,000 queries**. It is separate from `max_search_cost_usd`, which limits new evaluation spending. See [Search cost and deployment preferences](../concepts/algorithms.md#search-cost-and-deployment-preferences).

## Reuse Cached Responses

In local mode, caching is enabled by default in `.agentopt_cache`. Choose a
directory to keep responses for repeated runs of this benchmark:

```python
from agentopt.proxy import LLMTracker

tracker = LLMTracker(cache_dir="./llm_cache")
selector = ModelSelector(
    ...,
    tracker=tracker,
)
```

!!! info "Re-running after a stop"
    Gittins saves successful evaluations and selection progress in a separate checkpoint by default when the workflow supports persistence. Re-running the same setup from the same working directory restores saved evaluations without calling the agent or scorer for them. See [continuation settings and limits](your-benchmark.md#continue-after-closing-the-window). Response caching independently reuses matching LLM responses; it does not restore selection progress. Other algorithms, or Gittins with checkpointing disabled, start selection again while reusing available cached responses. See [Response Caching](../concepts/caching.md).

---

**Next steps:**

- [Run Your Own Benchmark](your-benchmark.md) — Load examples, watch recommendations, stop a run, and choose nondefault settings
- [Selection Algorithms](../concepts/algorithms.md) — Choose a smarter strategy for large model spaces
- [How It Works](../concepts/how-it-works.md) — Understand the interception mechanism
- [Examples](../examples/openai.md) — Framework-specific examples
