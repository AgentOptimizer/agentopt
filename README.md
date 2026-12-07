<p align="center">
  <img width="360" alt="AgentOpt" src="docs/assets/logo.png" />
</p>

<p align="center">
  <strong>Find the right LLM models for your AI agents.</strong>
</p>

<p align="center">
  <em>Explore model trade-offs for your agent with cost-efficient search.</em>
</p>

<p align="center">
  <a href="https://pypi.org/project/agentopt-py/"><img src="https://img.shields.io/pypi/v/agentopt-py?logo=python&logoColor=white&color=3776ab" alt="PyPI"></a>
  <!-- <a href="https://pepy.tech/projects/agentopt-py"><img src="https://static.pepy.tech/badge/agentopt-py" alt="Downloads"></a> -->
  <!-- <a href="https://github.com/AgentOptimizer/agentopt"><img src="https://img.shields.io/github/stars/AgentOptimizer/agentopt?style=flat&logo=github&color=181717" alt="GitHub stars"></a> -->
  <a href="https://github.com/AgentOptimizer/agentopt/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat" alt="License"></a>
  <a href="https://agentoptimizer.github.io/agentopt/"><img src="https://img.shields.io/badge/docs-website-blue?style=flat&logo=materialformkdocs&logoColor=white" alt="Docs"></a>
</p>

<p align="center">
  AgentOpt is supported by <a href="https://daplab.cs.columbia.edu/">DAPLab</a> at Columbia University.
</p>

<p align="center">
  <img width="900" alt="HotpotQA evaluation cost and recommendations by mean F1 and deployment cost per 1,000 queries" src="docs/assets/hotpotqa_cost_frontier_20seed_recommendations.png" />
</p>

---

## Watch the demo

[![AgentOpt demo: explore the Pareto frontier and choose a model assignment](docs/assets/video/agentopt-cover.png)](https://agentoptimizer.github.io/agentopt/demo/)

<sub>Video by Yueli He and Yucheng Pan. Thank you for creating this walkthrough.</sub>

[Watch the walkthrough](https://agentoptimizer.github.io/agentopt/demo/) · [Download the video](https://agentoptimizer.github.io/agentopt/assets/video/agentopt-demo.mp4)

The HotpotQA segment visualizes a recorded AgentOpt run using real evaluation records. It shows how Cost-Coupled Gittins (CC-Gittins), AgentOpt's core algorithm for multi-objective model recommendation, explores quality–cost trade-offs.

Its presentation layout is designed for the video rather than captured from the current product interface. To watch your own search as evaluations finish, [run the live Pareto view](docs/getting-started/your-benchmark.md#watch-the-estimated-pareto-frontier).

## Why AgentOpt

Choosing models for an agent means balancing quality, deployment cost, and latency across its workflow. For example, with 10 candidate models for each of three roles, there are already **1,000 configurations** to compare. Each configuration assigns a model to each role in the workflow. AgentOpt helps you explore those choices using your own benchmark.

- **Cost-efficient model selection and recommendation** — use single-objective mode to select one configuration for your scoring objective, or multi-objective mode to explore estimated quality–cost trade-offs. Allocate evaluations using estimated quality, uncertainty, and evaluation cost, and reuse cached responses across matching requests.
- **Usage, cost, and latency tracking** — record per-call token usage and API latency, and estimate costs from token counts and model pricing. Use the [tracker](docs/api/tracker.md) independently or alongside model selection.
- **Framework flexibility** — use your existing Python agent or a supported command-line agent, with examples for common frameworks.

Our algorithm paper, [*Which Model for Which Role? Cost-Efficient Pareto Recommendation for LLM Agentic Workflows*](https://arxiv.org/abs/2610.26676), introduces **Cost-Coupled Gittins (CC-Gittins)** for cost-efficient multi-objective model recommendation. The [companion codebase](https://github.com/AgentOptimizer/agentopt-research#setup-and-quick-start) provides the algorithm and experiment code.

**Latency can also be an objective.** In the package, [single-objective selection](docs/api/selectors.md#combined-objective-optional-costlatency-weights) supports `lambda_latency` alongside the quality score and an optional cost penalty; `objective_mode="multi"` currently recommends quality–cost trade-offs. The companion codebase supports **quality–cost–latency Pareto recommendation**.

Selection and recommendation compare configurations before deployment.

**Routing (under development)** aims to choose a model for each LLM call during execution. See the [routing development reference](docs/api/router.md) for the current interfaces and limitations.

## Installation

Requires **Python 3.12+**. Install the published PyPI release with:

```bash
pip install agentopt-py
```

The example below targets the code in this checkout. From the repository root, install it with the OpenAI SDK:

```bash
python -m pip install -e . openai
```

See [installation options](docs/getting-started/installation.md) for requirements and development setup.

## Quick Start

This example compares models for a planner and a solver, returns a Pareto recommendation set, and chooses a configuration under a deployment budget. Set `OPENAI_API_KEY` first and use models available to your account; the example makes real model API calls.

```python
from openai import OpenAI
from agentopt import ModelSelector


class MyAgent:
    def __init__(self, models):
        self.client = OpenAI()
        self.planner_model = models["planner"]
        self.solver_model = models["solver"]

    def run(self, input_data):
        plan = self.client.chat.completions.create(
            model=self.planner_model,
            messages=[{"role": "user", "content": f"Plan: {input_data}"}],
        ).choices[0].message.content
        return self.client.chat.completions.create(
            model=self.solver_model,
            messages=[
                {"role": "system", "content": f"Follow this plan:\n{plan}"},
                {"role": "user", "content": input_data},
            ],
        ).choices[0].message.content


dataset = [
    ("What is the capital of France?", "Paris"),
    ("What is 2 + 2?", "4"),
    ("What color is the sky?", "blue"),
]


def eval_fn(expected, actual):
    return 1.0 if expected.lower() in str(actual).lower() else 0.0


selector = ModelSelector(
    agent=MyAgent,
    models={
        "planner": ["gpt-4o", "gpt-4o-mini", "gpt-4.1-nano"],
        "solver": ["gpt-4o", "gpt-4o-mini", "gpt-4.1-nano"],
    },
    eval_fn=eval_fn,
    dataset=dataset,
    objective_mode="multi",
    upload=False,  # run locally
    max_search_cost_usd=1.0,  # soft limit on evaluation spending
)
results = selector.select_best(show_ui=False)

for candidate in results.get_recommendations():
    print(candidate.combo, candidate.conservative_accuracy,
          candidate.conservative_cost_usd)

chosen = results.choose(max_cost_usd=0.01)  # deployment cost in USD per question
if chosen is not None:
    print("Selected models:", chosen.combo)
else:
    print("No recommendation fits this deployment budget.")
```

`get_recommendations()` returns alternatives with conservative quality and cost estimates. `choose(...)` applies your deployment preference to that set. Multi-objective mode has no unique best configuration.

- **Evaluation budget:** `max_search_cost_usd` limits new search spending. It is a soft cap: work already scheduled can exceed it, and a small budget can leave no recommendation.
- **Deployment budget:** `choose(max_cost_usd=...)` sets the estimated cost limit **per question** for your chosen configuration. This is separate from the evaluation budget.
- **Benchmark quality:** these three questions illustrate the API and fit entirely within initialization. Use representative examples and a task-appropriate scorer for a deployment decision. Estimates do not guarantee future performance or the complete true Pareto frontier.

For one recommendation based on your scoring objective, use `objective_mode="single"` and `results.get_best_combo()`. Single-objective mode is the API default. See the [step-by-step tutorial](docs/getting-started/quickstart.md) for the agent, dataset, and scorer contracts.

For recorded model measurements and single-objective selector comparisons, see the [benchmark results](docs/benchmark-results/index.md#single-objective-evaluation-scope).

### Watch and resume your search

In a desktop script, change the call to `selector.select_best(show_ui=True)` to open the live Pareto chart. You can inspect recommendations, pause, continue, or finish after in-flight work completes.

Gittins saves progress automatically when the workflow supports checkpointing. Re-running the same setup from the same working directory can restore saved evaluations. See [live chart controls](docs/getting-started/your-benchmark.md#watch-the-estimated-pareto-frontier) and [continuation settings and limits](docs/getting-started/your-benchmark.md#continue-after-closing-the-window).

### Use your own workflow

Provide your agent class, candidate models for each role, evaluation examples, and a scoring function. LLM-as-judge scoring is supported; tracked judge calls count toward evaluation spending.

The [Run Your Benchmark guide](docs/getting-started/your-benchmark.md) covers loading JSONL examples, connecting your agent, setting budgets, and saving results. For a command-line entry point, use [the benchmark runner](examples/selection/README.md#run-your-own-benchmark).

From the repository root, run the sample with models available to your account:

```bash
agentopt-benchmark --dataset examples/selection/benchmark_sample.jsonl --models gpt-4o-mini --output results.json
```

| For this run | Append to the command |
| --- | --- |
| Show the frontier in the Explorer using metrics only | `--confirm-sharing --share-numerical-results --no-share-text` |
| Also share questions, model inputs and outputs, workflow records and final answers privately | `--confirm-sharing --share-numerical-results --share-text` |
| Evaluate and save results locally | `--no-upload` |

In a terminal, the first run asks two independent yes/no questions before evaluation. In CI, supply a choice or use one saved for the same receiver. All modes save local evaluation traces under `~/.agentopt/traces/<run-id>/`. For unattended Python, pass `sharing=SharingOptions(numerical_results=True, questions_and_responses=False)` for the Explorer, or `upload=False` for local evaluation. See [sharing settings](docs/submission-format.md#two-consent-options).

## Frameworks and examples

Examples cover OpenAI Agents SDK, LangChain, LangGraph, CrewAI, LlamaIndex, AG2, and plain Python with an OpenAI-compatible API. Command-line examples include Gemini CLI, OpenHarness, Terminal Bench, and OpenClaw. Availability and setup vary by framework and feature; consult the example notes.

| What you want to do | Start here |
|---|---|
| Recommend models for a Python or command-line agent | [Selection examples](examples/selection/README.md) |
| Explore per-call routing (under development) | [Routing examples and development notes](examples/routing/README.md) |
| Share a backend across clients with `agentopt serve` | [Deployment examples](examples/README.md) and [daemon setup](docs/api/proxy.md#local-vs-daemon-mode-where-the-proxy-lives) |
| Track token usage, latency, and cost | [Tracker guide](docs/api/tracker.md#quick-patterns) |

## Documentation

The [documentation website](https://agentoptimizer.github.io/agentopt/) provides the full guides. The links below open documentation alongside this version of the code.

| Topic | Reference |
|---|---|
| Recorded Pareto frontiers, including latency views | [Pareto Explorer](https://agentoptimizer.github.io/agentopt/benchmark-results/frontiers/) |
| Data, scoring, live recommendations, stopping, and continuation | [Run Your Benchmark](docs/getting-started/your-benchmark.md) |
| CC-Gittins algorithm and multi-objective experiments | [*Which Model for Which Role? Cost-Efficient Pareto Recommendation for LLM Agentic Workflows*](https://arxiv.org/abs/2610.26676) (algorithm paper) and [companion codebase](https://github.com/AgentOptimizer/agentopt-research) |
| Algorithms, objective modes, and evaluation strategy | [Selection Algorithms](docs/concepts/algorithms.md) |
| Budgets, concurrency, custom pricing, and algorithm parameters | [Selectors](docs/api/selectors.md) and [Parallel Evaluation](docs/concepts/parallelism.md) |
| Recommendation fields, choosing a configuration, and exports | [Results API](docs/api/results.md) |
| Routing interfaces and policies (under development) | [Router development reference](docs/api/router.md) |
| Response reuse and cache settings | [Response Caching](docs/concepts/caching.md) |
| Framework model objects such as `ChatOpenAI` | [LangChain example](docs/examples/langchain.md) |
| Evaluation flow, HTTP interception, proxy setup, and certificates | [How It Works](docs/concepts/how-it-works.md) and [Interception Architecture](docs/api/proxy.md) |

## News

[2026/04] Version 0.1.0 released. Read the [*AgentOpt v0.1 Technical Report: Client-Side Optimization for LLM-Based Agent*](https://arxiv.org/abs/2604.06296).

## License

Apache 2.0
