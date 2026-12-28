# OpenAI SDK

A two-step agent (planner + solver) using the OpenAI Python SDK directly.

!!! tip "Minimal setup"
    This is the simplest integration — just pass model name strings from the `models` dict to your OpenAI client calls.

Install `python -m pip install agentopt-py openai` and set `OPENAI_API_KEY` locally. This example makes paid calls and keeps AgentOpt results local. Scheduled calls can exceed the $1 soft limit. Check [token tracking and pricing](../api/selectors.md#custom-model-pricing) before running.

```python
from openai import OpenAI
from agentopt import ModelSelector
from agentopt.benchmark_runner import eval_fn

client = OpenAI()

class MyAgent:
    def __init__(self, models):
        self.models = models

    def run(self, input_data):
        question = input_data if isinstance(input_data, str) else input_data["question"]

        # Step 1: Planner generates a plan
        plan = client.chat.completions.create(
            model=self.models["planner"],
            messages=[
                {"role": "system", "content": "Create a brief plan to answer the question."},
                {"role": "user", "content": question},
            ],
        ).choices[0].message.content

        # Step 2: Solver executes the plan
        answer = client.chat.completions.create(
            model=self.models["solver"],
            messages=[
                {"role": "system", "content": f"Follow this plan. Return only the short answer without explanation.\n{plan}"},
                {"role": "user", "content": question},
            ],
        ).choices[0].message.content
        return answer

# Illustrative short answers. Use your own examples and scorer for real comparisons.
dataset = [
    ("What is the capital of France?", "Paris"),
    ("What is 2 + 2?", "4"),
    ("What color is the sky on a clear day?", "blue"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("What is H2O commonly known as?", "water"),
]

selector = ModelSelector(
    agent=MyAgent,
    models={
        "planner": ["gpt-4o-mini", "gpt-4.1-nano"],
        "solver":  ["gpt-4o-mini", "gpt-4.1-nano"],
    },
    eval_fn=eval_fn,
    dataset=dataset,
    objective_mode="multi",
    max_search_cost_usd=1.0,
    upload=False,
)

results = selector.select_best(parallel=False, show_ui=False)
for option in results.get_recommendations():
    print(option.combo, option.conservative_accuracy, option.conservative_cost_usd)
```

[:octicons-file-code-24: Full example on GitHub](https://github.com/AgentOptimizer/agentopt/blob/main/examples/selection/local/custom_agent.py)
