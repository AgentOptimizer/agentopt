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
  <strong>
    <a href="https://agentoptimizer.github.io/agentopt/">Project Page</a> &nbsp;·&nbsp;
    <a href="https://agentoptimizer.github.io/agentopt/blog/">Blog</a> &nbsp;·&nbsp;
    <a href="https://arxiv.org/abs/2612.17228">Technical Report v0.2</a> &nbsp;·&nbsp;
    <a href="https://arxiv.org/abs/2604.06296">Technical Report v0.1</a> &nbsp;·&nbsp;
    <a href="https://arxiv.org/abs/2610.26676">Algorithm Paper</a> &nbsp;·&nbsp;
    <a href="https://app.slack.com/t/agentopt/join/q6lqc7pVxtt">Join Slack</a>
  </strong>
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

Explore the [recorded benchmark results](https://agentoptimizer.github.io/agentopt/benchmark-results/frontiers/) in your browser. To watch the quality–cost frontier update during your own evaluation, run the [Quick Start](#quick-start) on a local desktop.

## Why AgentOpt

Choosing models for an agent means balancing quality, deployment cost, and latency across its workflow. For example, with 10 candidate models for each of three roles, there are already **1,000 configurations** to compare. Each configuration assigns a model to each role in the workflow. AgentOpt helps you explore those choices using your own benchmark.

- **Usage, cost, and latency tracking** — record per-call token usage and API latency, and estimate costs from token counts and model pricing. Use the [tracker](docs/api/tracker.md) independently or alongside model selection.
- **Cost-efficient model recommendation** — use single-objective mode to recommend one model configuration based on your scoring objective, or multi-objective mode to recommend a set of Pareto-efficient model configurations representing different estimated quality–cost trade-offs. Allocate evaluations using estimated quality, uncertainty, and evaluation cost, and reuse cached responses across matching requests.
- **Framework flexibility** — use your existing Python agent or a supported command-line agent, with examples for common frameworks.

Read the [*AgentOpt v0.2 Technical Report: Cost-Efficient Multi-Objective Client-Side Optimization for LLM Agent Systems*](https://arxiv.org/abs/2612.17228) for the system description.

Our algorithm paper, [*Which Model for Which Role? Cost-Efficient Pareto Recommendation for LLM Agentic Workflows*](https://arxiv.org/abs/2610.26676), introduces **Cost-Coupled Gittins (CC-Gittins)** for cost-efficient multi-objective model recommendation. The [companion codebase](https://github.com/AgentOptimizer/agentopt-research#setup-and-quick-start) provides the algorithm and experiment code.

**Latency can also be an objective.** In the package, [single-objective selection](docs/api/selectors.md#combined-objective-optional-costlatency-weights) supports `lambda_latency` alongside the quality score and an optional cost penalty; `objective_mode="multi"` currently recommends quality–cost trade-offs. The companion codebase supports **quality–cost–latency Pareto recommendation**.

The default selector is single-objective Gittins. Both objective modes also offer random baselines that sample whole configurations or shared questions. Single-objective runs additionally support UCB and optional Bayesian optimization. [Selection algorithms](docs/concepts/algorithms.md)

The two local dashboards below replay the same HotpotQA planner–solver matrix. Open either image at full size, or see the [benchmark guide](docs/getting-started/your-benchmark.md#watch-the-estimated-pareto-frontier) for help reading the recommendations.

<p>
  <a href="docs/assets/hotpotqa-single-ui.png"><img width="49%" alt="Single-objective Gittins: the two highest-ranked configurations at each checkpoint" src="docs/assets/hotpotqa-single-ui.png"></a>
  <a href="docs/assets/hotpotqa-multi-ui.png"><img width="49%" alt="CC-Gittins: the estimated quality–cost frontier and deployment options" src="docs/assets/hotpotqa-multi-ui.png"></a>
</p>

**Routing (under development)** aims to choose a model for each LLM call during execution. See the [routing development reference](docs/api/router.md) for the current interfaces and limitations.

## Installation

Use **Python 3.12 or later**. To run the Quick Start, install AgentOpt 0.2.0 and the OpenAI SDK together.

```bash
python -m pip install "agentopt-py==0.2.0" openai
```

For source installs and optional dependencies, see the [installation guide](docs/getting-started/installation.md).

## Quick Start

This example compares nine planner–solver configurations, returns quality–cost Pareto recommendations, and selects one under a deployment budget. Set `OPENAI_API_KEY` and use models available to your account. Model calls may incur API charges. Evaluation results stay local.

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
    upload=False,  # keep results and traces on this machine
    max_search_cost_usd=1.0,  # soft limit on evaluation spending
)
results = selector.select_best()

for candidate in results.get_recommendations():
    print(candidate.combo, candidate.conservative_accuracy,
          candidate.conservative_cost_usd)

chosen = results.choose(max_cost_usd=0.01)  # deployment cost in USD per question
if chosen is not None:
    print("Selected models:", chosen.combo)
else:
    print("No recommendation fits this deployment budget.")
```

### Expected Output

Example from a mock run. Each recommendation shows the model configuration, conservative quality estimate and estimated deployment cost in USD per question. The last line shows the choice under the $0.01 per-question budget.

```text
{'planner': 'gpt-4.1-nano', 'solver': 'gpt-4.1-nano'} 1.0 2.2e-06
Selected models: {'planner': 'gpt-4.1-nano', 'solver': 'gpt-4.1-nano'}
```

`choose(...)` applies your deployment preference to the recommendation set. Multi-objective mode has no unique best configuration.

- **Evaluation budget:** `max_search_cost_usd` limits new search spending. It is a soft cap: work already scheduled can exceed it, and a small budget can leave no recommendation.
- **Deployment budget:** `choose(max_cost_usd=...)` sets the estimated cost limit **per question** for your chosen configuration. This is separate from the evaluation budget.
- **Benchmark quality:** these three questions illustrate the API and fit entirely within initialization. Use representative examples and a task-appropriate scorer for a deployment decision. Estimates do not guarantee future performance or the complete true Pareto frontier.

For one recommendation based on your scoring objective, use `objective_mode="single"` and `results.get_best_combo()`. Single-objective mode is the API default. See the [step-by-step tutorial](docs/getting-started/quickstart.md) for the agent, dataset, and scorer contracts.

For recorded model measurements and single-objective selector comparisons, see the [benchmark results](docs/benchmark-results/index.md).

### When does Gittins stop?

For a single-objective run, you can set a dollar budget, limit the fraction of evaluations, or let Gittins stop on its recommendation. The following command combines all three on the 10-question sample with two models.

```bash
agentopt-benchmark --dataset examples/selection/benchmark_sample.jsonl --models gpt-4o-mini gpt-4.1-nano \
  --method gittins --objective-mode single --max-search-cost-usd 1.00 \
  --evaluation-fraction 0.75 --stop-on-recommendation --output single.json --no-upload
```

In Python, pass the same controls to `ModelSelector`.

- `max_search_cost_usd=1.00` gives the search a soft $1 budget. Gittins checks recorded spending and the estimated cost of the next batch. Work already in flight can take spending over $1.
- `observation_budget_fraction=0.75` allows up to 15 evaluations here (0.75 × 2 configurations × 10 questions). Gittins rounds the allowance up to a whole configuration–question pair. It must cover initial sampling (eight pairs here). A run can finish below 15 if the next batch would exceed the allowance.
- `stop_on_recommendation=True` lets single-objective Gittins finish as soon as it advises stopping, even with budget left. By default it reports that advice and keeps searching.

**For two objectives** (quality and cost), use `--objective-mode multi`, omit the single-objective `--stop-on-recommendation` flag, and choose a separate output such as `--output multi.json` for its checkpoint. Both budgets work the same way. The Pareto search continues until a budget prevents further evaluation, you stop it, or all configuration–question pairs have been evaluated.

### Watch and resume your search

On a local desktop with an interactive Matplotlib backend, `select_best()` opens the live chart automatically. The benchmark CLI does the same in an interactive terminal. The Quick Start shows quality against estimated deployment cost per 1,000 queries. In single-objective Gittins, the chart shows the recommended configuration’s estimated mean score against the percentage of configuration–question pairs evaluated and marks the initial sampling phase.

Use **Pause**, **Continue**, or **Finish** in either window. Once the run finishes, close the chart to let the Quick Start print its recommendation. Headless runs continue without a window. To run without opening a chart window, pass `show_ui=False` in Python or `--no-live-plot` on the CLI. Ctrl+C in the CLI requests a finish after scheduled work completes.

Gittins saves completed evaluations in a SQLite checkpoint. The CLI defaults to `<output>.checkpoint.sqlite3`. Run the same command to resume, or raise a budget to extend the run. Saved evaluations count toward the total and the single-objective chart restores its score history. With sharing enabled, reopening an unchanged snapshot for the same receiver and sharing settings skips a new upload. See [checkpoint settings and limits](docs/getting-started/your-benchmark.md#continue-after-closing-the-window).

### Use your own workflow

Provide your agent class, candidate models for each role, evaluation examples, and a scoring function. LLM-as-judge scoring is supported; tracked judge calls count toward evaluation spending.

The [Run Your Benchmark guide](docs/getting-started/your-benchmark.md) covers loading JSONL examples, connecting your agent, setting budgets, and saving results. For a command-line entry point, use [the benchmark runner](examples/selection/README.md#run-your-own-benchmark).

The runner accepts a JSONL file with one `{"input": "...", "expected": "..."}` pair per line. From the repository root, compare two models on the bundled sample:

```bash
agentopt-benchmark --dataset examples/selection/benchmark_sample.jsonl --models gpt-4o-mini gpt-4.1-nano --output results.json
```

| For this run | Append to the command |
| --- | --- |
| Show the frontier in the Explorer using metrics only | `--confirm-sharing --share-numerical-results --no-share-text` |
| Share metrics publicly and questions, answers and captured traces privately | `--confirm-sharing --share-numerical-results --share-text` |
| Share questions, answers and captured traces privately only | `--confirm-sharing --no-share-numerical-results --share-text` |
| Evaluate and save results locally | `--no-upload` |

On first use with a receiver, the terminal asks separately about metrics and private text. In CI, supply a choice or use one saved for that receiver. The Python selector prints its run folder (`~/.agentopt/runs/<run-id>/`), which contains the results, chart and local `traces/` even with uploads off. For unattended Python, import `SharingOptions` from `agentopt` and pass `sharing=SharingOptions(numerical_results=True, questions_and_responses=False)` for the Explorer, or `upload=False` to keep results local. See [sharing settings](docs/submission-format.md#two-consent-options).

## Frameworks and examples

Examples cover OpenAI Agents SDK, LangChain, LangGraph, CrewAI, LlamaIndex, AG2, and plain Python with an OpenAI-compatible API. Command-line examples include Gemini CLI, OpenHarness, Terminal Bench, and OpenClaw. Each [selection example](examples/selection/local/) lists its framework or CLI prerequisites.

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
| Recorded benchmarks, shared numerical runs, and latency views where measurements are available | [Pareto Explorer](https://agentoptimizer.github.io/agentopt/benchmark-results/frontiers/) |
| What gets saved locally, shared privately, or displayed publicly | [Submission format and sharing options](docs/submission-format.md#two-consent-options) |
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

- December 2026 — [*AgentOpt v0.2 Technical Report: Cost-Efficient Multi-Objective Client-Side Optimization for LLM Agent Systems*](https://arxiv.org/abs/2612.17228).
- April 2026 — [*AgentOpt v0.1 Technical Report: Client-Side Optimization for LLM-Based Agent*](https://arxiv.org/abs/2604.06296).
- March 2026 — [AgentOpt 0.1.0 released on PyPI](https://pypi.org/project/agentopt-py/0.1.0/).

## License

[Apache License 2.0](LICENSE)
