# CrewAI

Using AgentOpt with CrewAI agents and tasks.

!!! info "Model strings as `llm` parameter"
    CrewAI agents accept a model string via the `llm` parameter. Pass values from the `models` dict directly.

Install `python -m pip install agentopt-py crewai` and set `OPENAI_API_KEY` locally. This example makes paid calls and keeps AgentOpt results local. Scheduled calls can exceed the $1 soft limit. Check [token tracking and pricing](../api/selectors.md#custom-model-pricing) before running.

```python
from crewai import Agent, Crew, Task
from agentopt import ModelSelector
from agentopt.benchmark_runner import eval_fn

class MyAgent:
    def __init__(self, models):
        self.models = models

    def run(self, input_data):
        question = input_data if isinstance(input_data, str) else input_data["question"]

        planner = Agent(
            role="Planner",
            goal="Create a plan to answer the question",
            backstory="You are a planning assistant.",
            llm=self.models["planner"],
        )
        solver = Agent(
            role="Solver",
            goal="Answer the question following the plan",
            backstory="You are a problem solver.",
            llm=self.models["solver"],
        )

        plan_task = Task(description=f"Plan: {question}", agent=planner, expected_output="A plan")
        solve_task = Task(description=question, agent=solver, expected_output="Only the short answer without explanation")

        crew = Crew(agents=[planner, solver], tasks=[plan_task, solve_task])
        result = crew.kickoff()
        return str(result)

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

[:octicons-file-code-24: Full example on GitHub](https://github.com/AgentOptimizer/agentopt/blob/main/examples/selection/local/crewai_workflow.py)
