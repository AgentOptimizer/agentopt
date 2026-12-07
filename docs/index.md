---
hide:
  - navigation
  - toc
  - footer
---

<section class="ao-hero" markdown>
<canvas id="ao-hero-canvas"></canvas>

<div class="ao-hero-inner" markdown>

<p class="ao-eyebrow">
<span class="ao-eyebrow-rule"></span>
Multi-objective model recommendation
<span class="ao-eyebrow-rule"></span>
</p>

# Find the right models for your agents. <span class="ao-accent">Choose your trade-off.</span>

<p class="ao-sub">
AgentOpt searches model assignments across your workflow and recommends a set of quality–cost trade-offs. Evaluate on your own benchmark, then choose a configuration that fits your deployment budget.
</p>

<div class="ao-ctas" markdown>

[Explore Pareto frontiers](benchmark-results/frontiers.md){ .md-button .md-button--primary }
[Watch the demo](#watch-the-demo){ .md-button }
[Get started](getting-started/quickstart.md){ .md-button }

</div>

</div>

<div class="ao-stats">
<div class="ao-stat">
<div class="ao-stat-num"><span class="ao-accent">Pareto set</span></div>
<div class="ao-stat-label">quality–cost choices</div>
</div>
<div class="ao-stat">
<div class="ao-stat-num">Your benchmark</div>
<div class="ao-stat-label">your workflow and scorer</div>
</div>
<div class="ao-stat">
<div class="ao-stat-num">Cost-aware</div>
<div class="ao-stat-label">evaluation search</div>
</div>
<div class="ao-stat">
<div class="ao-stat-num">Python &amp; CLI</div>
<div class="ao-stat-label">workflow examples</div>
</div>
</div>

</section>

---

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

## Watch the demo

<video class="ao-demo" controls playsinline preload="metadata" poster="assets/video/agentopt-cover.png" aria-label="AgentOpt walkthrough with a recorded HotpotQA quality–cost recommendation run">
  <source src="assets/video/agentopt-demo.mp4" type="video/mp4">
  Your browser does not support embedded video. <a href="assets/video/agentopt-demo.mp4">Open the MP4 video.</a>
</video>

The HotpotQA walkthrough shows a recorded run of **Cost-Coupled Gittins (CC-Gittins)**, AgentOpt's core algorithm for multi-objective model recommendation. The video's presentation layout differs from the live interface. [See demo details](demo.md).

<small>Video by Yueli He and Yucheng Pan.</small>

## Why AgentOpt

Choosing models for an agent means balancing quality, deployment cost, and latency across its workflow. For example, with **10 candidate models for each of three roles**, there are already **1,000 configurations** to compare. A planner's output affects what a solver can do, so AgentOpt evaluates complete model assignments against your task's final score.

<div class="grid cards" markdown>

-   :material-chart-scatter-plot:{ .lg .middle } **Multi-objective recommendation**

    ---

    Get a set of configurations representing estimated quality–cost trade-offs, then choose one that fits your deployment budget.

-   :material-speedometer:{ .lg .middle } **Cost-efficient evaluation**

    ---

    Allocate evaluation effort using estimated quality, uncertainty, and evaluation cost. Reuse cached responses across matching requests.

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

**Cost-Coupled Gittins (CC-Gittins)** is AgentOpt's core algorithm for multi-objective model recommendation. It allocates evaluations across configurations and questions to explore quality–cost trade-offs. See [how the algorithms work](concepts/algorithms.md).

**Latency is also supported as an objective** through `lambda_latency` in [single-objective selection](api/selectors.md#combined-objective-optional-costlatency-weights). The package's multi-objective API currently recommends quality–cost trade-offs. For three-objective quality–cost–latency Pareto search, see our algorithm paper, [*Which Model for Which Role? Cost-Efficient Pareto Recommendation for LLM Agentic Workflows*](https://arxiv.org/abs/2610.26676), and its [companion codebase](https://github.com/AgentOptimizer/agentopt-research#setup-and-quick-start).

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

For live charts, stopping, and continuation, see [Run Your Benchmark](getting-started/your-benchmark.md). For usage tracking and implementation details, see the [Tracker guide](api/tracker.md) and [How It Works](concepts/how-it-works.md).

Recommendation compares configurations before deployment. **Routing (under development)** aims to choose a model for each LLM call during execution; see the [development reference](api/router.md) for its current interfaces and limitations.
