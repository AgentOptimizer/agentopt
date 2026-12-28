# LlamaIndex

Using AgentOpt with LlamaIndex LLM instances.

!!! info "Model names"
    Pass model name strings in `models`. The workflow creates each LlamaIndex `OpenAI` instance from its name.

Install `python -m pip install agentopt-py llama-index-core llama-index-llms-openai` and set `OPENAI_API_KEY` locally. This example makes paid calls and keeps AgentOpt results local. Scheduled calls can exceed the $1 soft limit. Check [token tracking and pricing](../api/selectors.md#custom-model-pricing) before running.

```python
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from agentopt import ModelSelector
from agentopt.benchmark_runner import eval_fn

class MyAgent:
    def __init__(self, models):
        self.models = models

    def run(self, input_data):
        question = input_data if isinstance(input_data, str) else input_data["question"]

        planner = LlamaOpenAI(model=self.models["planner"])
        solver = LlamaOpenAI(model=self.models["solver"])

        plan = planner.complete(f"Create a brief plan to answer: {question}").text

        answer = solver.complete(
            f"Follow this plan. Return only the short answer without explanation.\n{plan}\n\nQuestion: {question}"
        ).text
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
        "planner": ["gpt-4o", "gpt-4o-mini"],
        "solver":  ["gpt-4o", "gpt-4o-mini"],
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

[:octicons-file-code-24: Full example on GitHub](https://github.com/AgentOptimizer/agentopt/blob/main/examples/selection/local/llamaindex.py)
