---
title: Home
hide:
  - navigation
  - toc
  - footer
---

<section class="ao-intro">
<canvas id="ao-hero-canvas" aria-hidden="true"></canvas>
<div class="ao-pitch">
<h1>Find the best model combination for your agent.</h1>
<p class="ao-lede">Balance quality, cost, and latency in your agent’s workflow.</p>
<div class="ao-shortcuts">
<a class="ao-btn" href="getting-started/">Get Started <span aria-hidden="true">→</span></a>
<a href="benchmark-results/frontiers/">Explore Pareto Frontiers <span aria-hidden="true">↗</span></a>
</div>
<p class="ao-start-hint">Get started with a single prompt in your coding agent.</p>
<nav class="ao-resources" aria-label="Project resources">
  <div class="ao-papers">
    <span class="ao-reports">
      <a href="https://arxiv.org/abs/2612.17228"><svg aria-hidden="true" viewBox="0 0 24 24"><path d="M14 3H5v18h14V8zM14 3v5h5M9 12h6m-6 4h4"/></svg>Technical Report v0.2</a>
      <span aria-hidden="true">/</span>
      <a href="https://arxiv.org/abs/2604.06296" aria-label="Technical Report v0.1">v0.1</a>
    </span>
    <a href="https://arxiv.org/abs/2610.26676"><svg aria-hidden="true" viewBox="0 0 24 24"><path d="m2 9 10-5 10 5-10 5zM6 11v6q6 4 12 0v-6M22 9v7"/></svg>Algorithm Paper</a>
  </div>
  <div class="ao-community">
    <a href="#watch-the-demo"><svg aria-hidden="true" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="m10 8.5 5.5 3.5-5.5 3.5z"/></svg>Watch demo</a>
    <a href="blog/"><svg aria-hidden="true" viewBox="0 0 24 24"><path d="M12 4H4v16h16v-8M9 15l1-4 9-9 3 3-9 9z"/></svg>Blog</a>
    <a href="https://app.slack.com/t/agentopt/join/q6lqc7pVxtt"><svg aria-hidden="true" viewBox="0 0 24 24"><path d="M5 4h14q2 0 2 2v10q0 2-2 2h-9l-6 4v-4q-1 0-1-2V6q0-2 2-2zM8 9h8m-8 4h5"/></svg>Join Slack</a>
  </div>
</nav>
</div>
</section>

## AgentOpt in action

<figure class="ao-overview">
<div class="ao-chart-grid">
<section class="ao-chart-panel">
<h3>HotpotQA search cost</h3>
<p class="ao-chart-summary"><strong>84.1%</strong> lower evaluation spend</p>
--8<-- "hotpotqa-evaluation.svg"
<p class="ao-chart-note">Mean across 20 runs. Error bar shows ±2 standard errors.</p>
</section>
<section class="ao-chart-panel">
<h3>Recommended configurations</h3>
<p class="ao-chart-summary"><strong>64.33%</strong> recall · <strong>97.66%</strong> precision</p>
--8<-- "hotpotqa-recommendations.svg"
<p class="ao-chart-note">Runs recommending a configuration <span class="ao-frequency">0 <i aria-hidden="true"></i> 20</span></p>
</section>
</div>
<figcaption>CC-Gittins spent $9.93 on evaluation versus $62.58 for exhaustive search. The recommendations panel shows the quality and deployment cost per 1,000 queries for the recommended configurations. Checkpoints were selected retrospectively for this illustration.</figcaption>
</figure>

<section class="ao-walk" markdown>

## Watch the demo

<video class="ao-demo" controls playsinline preload="metadata" poster="assets/video/agentopt-cover.png" aria-label="AgentOpt walkthrough with a recorded HotpotQA quality–cost recommendation run">
  <source src="assets/video/agentopt-demo.mp4" type="video/mp4">
  Your browser does not support embedded video. <a href="assets/video/agentopt-demo.mp4">Open the MP4 video.</a>
</video>

<small>Video by Yueli He and Yucheng Pan.</small>

The HotpotQA walkthrough shows a recorded run of **Cost-Coupled Gittins (CC-Gittins)**, AgentOpt's core algorithm for multi-objective model recommendation. The video's presentation layout differs from the live interface. [See demo details](demo.md).

</section>

## Why AgentOpt

Choosing models for an agent means balancing quality, deployment cost, and latency across its workflow. For example, with **10 candidate models for each of three roles**, there are already **1,000 configurations** to compare. A planner's output affects what a solver can do, so AgentOpt evaluates complete model assignments against your task's final score.

<div class="grid cards" markdown>

-   :material-chart-scatter-plot:{ .lg .middle } **Cost-efficient model selection and recommendation**

    ---

    Select one configuration for your scoring objective in single-objective mode, or explore estimated quality–cost trade-offs in multi-objective mode. Allocate evaluations using quality estimates, uncertainty, and evaluation cost, and reuse cached responses.

-   :material-speedometer:{ .lg .middle } **Usage, cost, and latency tracking**

    ---

    Record per-call token usage and API latency, and estimate costs from token counts and model pricing. Use the [tracker](api/tracker.md) independently or alongside model selection.

-   :material-puzzle-outline:{ .lg .middle } **Framework flexibility**

    ---

    Use your existing Python agent or a supported command-line agent, with examples for common frameworks.

</div>

## Pareto frontiers across benchmarks

The **Pareto frontier** contains configurations for which improving quality requires spending more: no other evaluated configuration is at least as good on both objectives and strictly better on one. Different points serve different deployment budgets.

[Explore Pareto frontiers](benchmark-results/frontiers.md){ .md-button .md-button--primary }

Compare recorded quality–cost frontiers across HotpotQA, MathQA, and six SCOPE datasets. Click a point to see the model assigned to each role. Switch HotpotQA or MathQA to the **quality–cost–latency** view to explore three-objective frontiers.

The explorer shows complete benchmark measurements. To see estimated recommendations evolve during an AgentOpt search, [watch the demo](demo.md) or [run the live Pareto view on your own benchmark](getting-started/your-benchmark.md#watch-the-estimated-pareto-frontier).

## Choose the output you need

| | Multi-objective recommendation | Single-objective selection |
|---|---|---|
| Your goal | Explore quality and deployment cost together | Optimize one scoring objective |
| Output | An estimated Pareto recommendation set | One recommended configuration |
| Mode | `objective_mode="multi"` | `objective_mode="single"` (API default) |
| Learn more | [Live recommendation guide](getting-started/your-benchmark.md) | [Single-objective algorithms](concepts/algorithms.md) |

The [AgentOpt technical report](https://arxiv.org/abs/2612.17228) describes the system. Our algorithm paper, [*Which Model for Which Role? Cost-Efficient Pareto Recommendation for LLM Agentic Workflows*](https://arxiv.org/abs/2610.26676), introduces **Cost-Coupled Gittins (CC-Gittins)** for cost-efficient multi-objective model recommendation. See [how the algorithms work](concepts/algorithms.md).

**Latency** can be a third objective in the repository's [multi-objective Gittins search](api/selectors.md#multi-objective-search-and-recommendations). Set `report_latency=True` with `objective_mode="multi"`. For [single-objective selection](api/selectors.md#combined-objective-optional-costlatency-weights), use `lambda_latency` to penalize latency in the score. See the [companion codebase](https://github.com/AgentOptimizer/agentopt-research#setup-and-quick-start) for experiments.

<div class="ao-long" markdown>

## Try it on your workflow

Provide an agent, candidate models for each role, evaluation inputs, reference answers, and a scoring function. The [Quick Start](getting-started/quickstart.md) defines `MyAgent`, `dataset`, and `eval_fn` used below. These examples target the repository checkout; see [installation options](getting-started/installation.md).

```python
from agentopt import ModelSelector

selector = ModelSelector(
    agent=MyAgent,
    models={
        "planner": ["gpt-4o", "gpt-4o-mini", "gpt-4.1-nano"],
        "solver": ["gpt-4o", "gpt-4o-mini", "gpt-4.1-nano"],
    },
    eval_fn=eval_fn,
    dataset=dataset,
    objective_mode="multi",
    upload=False,
    max_search_cost_usd=1.0,  # soft limit on evaluation spending
)
results = selector.select_best(show_ui=False)
recommendations = results.get_recommendations()

chosen = results.choose(max_cost_usd=0.01)  # deployment USD per question
if chosen is not None:
    print(chosen.combo)
else:
    print("No recommendation fits this deployment budget.")
```

The **evaluation budget** limits spending on the search; work already scheduled can exceed this soft cap. The **deployment budget** selects from the returned recommendations using estimated cost per question. A small search budget can leave the set empty, and estimates can change as more evaluations finish.

[Run your benchmark](getting-started/your-benchmark.md){ .md-button .md-button--primary }
[Browse framework examples](examples/openai.md){ .md-button }

For live charts, stopping, and continuation, see [Run Your Benchmark](getting-started/your-benchmark.md). For implementation details, see the [API reference](api/selectors.md), the [Tracker guide](api/tracker.md) and [Tracking Internals](concepts/how-it-works.md).

Recommendation compares configurations before deployment. **Routing (under development)** aims to choose a model for each LLM call during execution; see the [development reference](api/router.md) for its current interfaces and limitations.

</div>
