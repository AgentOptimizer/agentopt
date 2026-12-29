# LangChain

Using AgentOpt with LangChain's `ChatOpenAI` model instances.

!!! info "Model objects, not strings"
    With LangChain, the `models` dict contains `ChatOpenAI` instances rather than plain strings.

Install `python -m pip install agentopt-py langchain-openai` and set `OPENAI_API_KEY` locally. This example makes paid calls and keeps AgentOpt results local. Scheduled calls can exceed the $1 soft limit. Check [token tracking and pricing](../api/selectors.md#custom-model-pricing) before running.

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from agentopt import ModelSelector
from agentopt.benchmark_runner import eval_fn

class MyAgent:
    def __init__(self, models):
        self.planner = models["planner"]  # ChatOpenAI instance
        self.solver = models["solver"]    # ChatOpenAI instance

    def run(self, input_data):
        question = input_data if isinstance(input_data, str) else input_data["question"]

        # Step 1: Plan
        plan = self.planner.invoke([
            SystemMessage(content="Create a brief plan to answer the question."),
            HumanMessage(content=question),
        ]).content

        # Step 2: Solve
        answer = self.solver.invoke([
            SystemMessage(content=f"Follow this plan. Return only the short answer without explanation.\n{plan}"),
            HumanMessage(content=question),
        ]).content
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
        "planner": [ChatOpenAI(model="gpt-4o"), ChatOpenAI(model="gpt-4o-mini")],
        "solver":  [ChatOpenAI(model="gpt-4o"), ChatOpenAI(model="gpt-4o-mini")],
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

[:octicons-file-code-24: Full example on GitHub](https://github.com/AgentOptimizer/agentopt/blob/main/examples/selection/local/langchain.py)
