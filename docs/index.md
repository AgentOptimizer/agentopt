---
title: Home
hide:
  - navigation
  - toc
  - footer
---

<section id="find-the-right-models-for-your-agents-choose-your-trade-off" class="ao-intro ao-legacy-target">
<canvas id="ao-hero-canvas" aria-hidden="true"></canvas>
<div class="ao-pitch">
<p class="ao-support">AgentOpt is supported by <a href="https://daplab.cs.columbia.edu/">DAPLab at Columbia University</a>.</p>
<h1>Choose the right models for your agent.</h1>
<p class="ao-lede">Compare quality and cost across model combinations on your own benchmark.</p>
<div class="ao-shortcuts">
<a class="ao-btn" href="getting-started/">Get Started <span aria-hidden="true">→</span></a>
<a href="benchmark-results/frontiers/">Explore Pareto Frontiers <span aria-hidden="true">↗</span></a>
</div>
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
<figcaption>On HotpotQA, CC-Gittins spent $9.93 on evaluation versus $62.58 for exhaustive search. The second chart shows deployment cost per 1,000 queries. This example uses checkpoints chosen after the runs.</figcaption>
</figure>

[Explore all 100 HotpotQA configurations](benchmark-results/frontiers.md#hotpotqa) · [See benchmark results](benchmark-results/index.md)
{: #pareto-frontiers-across-benchmarks .ao-legacy-target }

<section class="ao-walk" markdown>

## Watch the demo

<video class="ao-demo" controls playsinline preload="metadata" poster="assets/video/agentopt-cover.png" aria-label="AgentOpt walkthrough with a recorded HotpotQA quality–cost recommendation run">
  <source src="assets/video/agentopt-demo.mp4" type="video/mp4">
  Your browser does not support embedded video. <a href="assets/video/agentopt-demo.mp4">Open the MP4 video.</a>
</video>

<small>Video by Yueli He and Yucheng Pan.</small>

Watch CC-Gittins compare planners and solvers on HotpotQA. The video replays a recorded search with a custom layout. [See the live interface](getting-started/your-benchmark.md#watch-the-estimated-pareto-frontier) · [Demo details](demo.md)

</section>

## How should AgentOpt choose?

A planner’s output shapes what the solver sees. With 10 models for each of three roles, you have 1,000 combinations. AgentOpt evaluates the whole workflow against your scoring function and uses the results to decide what to try next.
{: #why-agentopt .ao-legacy-target }

<div id="choose-the-output-you-need" class="ao-decisions ao-legacy-target" markdown>
<section markdown>

### I want one configuration

The default single-objective search recommends one assignment when enough evidence is available. Optimize quality alone or include cost and latency penalties.

[Choose a scoring objective](api/selectors.md#combined-objective-optional-costlatency-weights)

</section>
<section markdown>

### I want to compare trade-offs

Multi-objective search estimates a quality–cost frontier. Choose the highest estimated quality within a budget or the lowest cost that meets a score target.

[Compare recommendations](getting-started/quickstart.md#step-5-use-the-results)

</section>
</div>

[Run your own benchmark](getting-started/index.md){ .md-button .md-button--primary }
[Browse framework examples](overview.md#framework-examples){ .md-button }
{: #try-it-on-your-workflow .ao-legacy-target }

[Latency support by version](api/selectors.md#latency-support) · [Track model calls independently](api/tracker.md)
