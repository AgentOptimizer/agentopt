# <span id="quick-start" class="ao-legacy-target">Python Quick Start</span> {#python-quick-start}

Compare four planner–solver assignments on five short questions. Run the blocks **in order in one Python session**. Use [Python 3.12+ and the OpenAI SDK](installation.md), set `OPENAI_API_KEY` locally and choose models your account can access.
{: #overview .ao-legacy-target }

Only step 4 calls the provider. This example keeps results local, disables the live window and sets a **$1 soft evaluation limit**. Scheduled calls can exceed it. The five questions illustrate the API. Use your own representative data to make a deployment decision.

For an online chart, [enable numerical sharing](../data-sharing.md#get-a-public-result-link) before running. Private traces are optional.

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
                {"role": "system", "content": f"Use this plan and return only the short answer, without explanation.\n{plan}"},
                {"role": "user", "content": input_data},
            ],
        ).choices[0].message.content
        return answer
```

!!! info "No base class required"
    Just implement `__init__` and `run` — duck typing only. Gittins needs tracked token usage and known nonnegative prices for each call. Check [tracking coverage](../api/tracker.md) and [custom pricing](../api/selectors.md#custom-model-pricing) before using a different provider.

## Step 2: Prepare Your Dataset

Create a list of `(input, expected_output)` tuples:

```python
dataset = [
    ("What is the capital of France?", "Paris"),
    ("What is 2 + 2?", "4"),
    ("What color is the sky on a clear day?", "blue"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("What is H2O commonly known as?", "water"),
]
```

For your own workflow, [load labeled examples](your-benchmark.md#prepare-examples-and-a-scorer) and reserve a separate validation set.

## Step 3: Define Your Evaluation Function

For these short answers, use AgentOpt’s exact match. It ignores surrounding whitespace and case. An answer of `14` scores zero when the reference is `4`.

```python
from agentopt.benchmark_runner import eval_fn
```

For a different task, provide your own `eval_fn(expected, actual)`. Higher scores should be better. The default range is 0 to 1.

## Step 4: Search Model Combinations {#step-4-run-model-selection}

```python
from agentopt import ModelSelector

selector = ModelSelector(
    agent=MyAgent,
    models={
        "planner": ["gpt-4o-mini", "gpt-4.1-nano"],
        "solver": ["gpt-4o-mini", "gpt-4.1-nano"],
    },
    eval_fn=eval_fn,
    dataset=dataset,
    objective_mode="multi",
    max_search_cost_usd=1.0,
    upload=False,
)
results = selector.select_best(parallel=False, show_ui=False)
```

The default method uses Gittins. After an initial sample for each combination, it decides which evaluations to run next. [Watch a search live](your-benchmark.md#watch-the-estimated-pareto-frontier) or [resume a stopped run](your-benchmark.md#continue-after-closing-the-window).

## Step 5: Use the Results {#step-5-use-the-results}

Inspect the estimated frontier and apply a deployment budget of $0.50 per 1,000 queries. Python takes **USD per question**.
{: #optional-explore-the-pareto-recommendations .ao-legacy-target }

```python
from pathlib import Path

for option in results.get_recommendations():
    print(option.combo, option.conservative_accuracy, option.conservative_cost_usd)

chosen = results.choose(max_cost_usd=0.50 / 1000)
if chosen is not None:
    print(chosen.combo)
else:
    print("No recommendation fits the budget. Check coverage and the cost limit.")

Path("results.json").write_text(results.model_dump_json(indent=2), encoding="utf-8")
```

This selects the highest conservative quality estimate within the cost limit. A small evaluation budget can leave the recommendation set empty. To minimize cost at a specified score floor, use `results.choose(min_score=0.85)` instead. Validate the shortlist against your current setup on matching examples.

### Need just one winner?

Before running step 4, change `objective_mode` to `"single"` (the API default). Replace the recommendation loop and `choose` call with the following code. Single mode optimizes quality unless you add [cost or latency weights](../api/selectors.md#combined-objective-optional-costlatency-weights).

```python
best = results.get_best_combo()
if best is not None:
    print(best)
    results.export_config("optimized_config.yaml")
```

[Read the results API](../api/results.md) · [Reuse cached responses](../concepts/caching.md){ #reuse-cached-responses .ao-legacy-target } · [Compare selection algorithms](../concepts/algorithms.md)
