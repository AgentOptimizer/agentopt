---
hide:
  - navigation
  - toc
---

# Pareto Explorer

<div class="ao-brief" markdown>

Explore recorded benchmark results. Select a point to see the model for each role. [How to read the charts](#how-to-read-this) · [Run your own benchmark](../getting-started/index.md)

</div>

<div id="fr-app" data-src="../../assets/frontiers/data.json"></div>

<noscript>The interactive frontier explorer needs JavaScript.</noscript>

## How to read this

Compare the measured **quality–cost Pareto frontiers** of **HotpotQA, MathQA, and six SCOPE datasets**. Each point is a complete model assignment. Highlighted points lie on the Pareto frontier. HotpotQA and MathQA also offer **quality–cost–latency** frontiers.

Select a point or a row in the frontier table to inspect a configuration. **Copy configuration** copies the selected roles and model display names as JSON. Match these to your provider’s model IDs and verify the configuration on your own tasks before deployment.

The published benchmarks contain **complete measurements**. When a [submission feed](../submission-format.md#preview-stored-runs-in-the-local-pareto-explorer) is connected, **Submitted runs** also shows sparse evaluations with known costs for all observed cells. Their frontier compares mean metrics over the questions evaluated for each assignment. Check the coverage and each point’s sample size when comparing assignments that covered different questions.

For benchmarks with latency, drag the three-axis chart or use the arrow keys to rotate it. Its gray mesh connects measured Pareto points as a visual guide. Only the points represent measured assignments. Select an assignment to locate it in the three projections. In a two-axis plot, drag a box to zoom, press Escape to cancel the drag, or use ↺ to restore the full range. To watch recommendations during a search, [run your benchmark with the live Pareto view](../getting-started/your-benchmark.md#watch-the-estimated-pareto-frontier).

- **Quality** is the mean score over every question in the benchmark. **Cost** is the mean token-derived cost per question, scaled to 1,000 queries, from recorded token counts and model prices. It is not a provider invoice.
- A configuration is dominated when another is at least as good on every displayed objective and strictly better on at least one: higher quality, lower cost, and (in the three-objective view) lower latency. The quality–cost frontier displays one representative for identical objective values. Numbers follow your chosen sort order, lowest cost first by default.
- The latency view explores recorded data. For three-objective search experiments, see the algorithm paper, [*Which Model for Which Role? Cost-Efficient Pareto Recommendation for LLM Agentic Workflows*](https://arxiv.org/abs/2610.26676), and its [companion codebase](https://github.com/AgentOptimizer/agentopt-research#setup-and-quick-start). The package's multi-objective API searches quality and cost; latency weights are available in [single-objective mode](../api/selectors.md#combined-objective-optional-costlatency-weights).
- In the published collection, **latency** is available for HotpotQA and MathQA. These benchmarks measure cumulative server-side LLM latency per question in seconds, excluding tool execution time. Four MathQA cells (Qwen3 32B answering, DeepSeek R1 critiquing) hit a context overflow, so their latency is a lower bound. For submitted runs, the plot uses the latency metric recorded by the runner.
- Data: [agentopt-research, `data/` at commit 9be395d](https://github.com/AgentOptimizer/agentopt-research/tree/9be395d59558c9612e7707010b6600134ca345c4/data). The explorer reads `docs/assets/frontiers/data.json`, which `scripts/make_frontier_data.py` regenerates from those files.

[Run your own benchmark](../getting-started/your-benchmark.md) to explore recommendations for your workflow.
