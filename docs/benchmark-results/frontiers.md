---
hide:
  - navigation
  - toc
---

# Pareto Explorer

Explore quality–cost trade-offs across complete recorded benchmarks. Each point assigns a model to every role in a workflow; the frontier highlights assignments that no other assignment dominates. Pick a benchmark, then click a point to inspect its models.

These are **complete benchmark measurements**, not the estimated recommendations from a running AgentOpt search. For search results and their scope, see [Multi-objective Recommendation](multi-objective.md).

<div id="fr-app" data-src="../../assets/frontiers/data.json"></div>

<noscript>The interactive frontier explorer needs JavaScript.</noscript>

## How to read this

- **Quality** is the mean score over every question in the benchmark. **Cost** is the mean token-derived cost per question, scaled to 1,000 queries, from recorded token counts and model prices. It is not a provider invoice.
- A configuration is dominated when another is at least as good on every displayed objective and strictly better on at least one: higher quality, lower cost, and (in the three-objective view) lower latency. The quality–cost frontier displays one representative for identical objective values. Numbers follow your chosen sort order, lowest cost first by default.
- The latency view explores recorded data. AgentOpt's documented multi-objective recommendation API searches quality and cost; it does not expose this three-objective latency search.
- **Latency** is available for HotpotQA and MathQA only. In the data collected for these two benchmarks, it is the cumulative server-side LLM latency per question, in seconds, and it excludes tool execution time. This applies only to the collected HotpotQA and MathQA data, not to future latency measurements. Four MathQA cells (Qwen3 32B answering, DeepSeek R1 critiquing) hit a context overflow, so their latency is a lower bound.
- Data: [agentopt-research, `data/` at commit 9be395d](https://github.com/AgentOptimizer/agentopt-research/tree/9be395d59558c9612e7707010b6600134ca345c4/data). The explorer reads `docs/assets/frontiers/data.json`, which `scripts/make_frontier_data.py` regenerates from those files.

See [Single-objective Benchmark Results](single-objective.md) for quality rankings and selector comparisons, or [run your own benchmark](../getting-started/your-benchmark.md) to explore recommendations for your workflow.
