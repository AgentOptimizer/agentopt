---
hide:
  - navigation
  - toc
---

# Pareto Explorer

Compare the measured **quality–cost Pareto frontiers** of **HotpotQA, MathQA, and six SCOPE datasets**. Each point is a complete model assignment; highlighted points lie on the Pareto frontier. Select a benchmark, then click a point to inspect the models behind it. HotpotQA and MathQA also offer **quality–cost–latency** frontiers, as a rotatable 3D plot (drag to rotate) or as three linked 2D views.

These are **complete benchmark measurements**, not estimates from a running AgentOpt search or an evaluation of its recommendation algorithm. To explore recommendations for your own workflow, [run your benchmark with the live Pareto view](../getting-started/your-benchmark.md#watch-the-estimated-pareto-frontier).

<div id="fr-app" data-src="../../assets/frontiers/data.json"></div>

<noscript>The interactive frontier explorer needs JavaScript.</noscript>

## How to read this

- **Quality** is the mean score over every question in the benchmark. **Cost** is the mean token-derived cost per question, scaled to 1,000 queries, from recorded token counts and model prices. It is not a provider invoice.
- A configuration is dominated when another is at least as good on every displayed objective and strictly better on at least one: higher quality, lower cost, and (in the three-objective view) lower latency. The quality–cost frontier displays one representative for identical objective values. Numbers follow your chosen sort order, lowest cost first by default.
- The latency view explores recorded data. For three-objective search experiments, see the [paper](https://arxiv.org/abs/2610.26676) and [research code](https://github.com/AgentOptimizer/agentopt-research#setup-and-quick-start). The package's multi-objective API searches quality and cost; latency weights are available in [single-objective mode](../api/selectors.md#combined-objective-optional-costlatency-weights).
- **Latency** is available for HotpotQA and MathQA only. In the data collected for these two benchmarks, it is the cumulative server-side LLM latency per question, in seconds, and it excludes tool execution time. This applies only to the collected HotpotQA and MathQA data, not to future latency measurements. Four MathQA cells (Qwen3 32B answering, DeepSeek R1 critiquing) hit a context overflow, so their latency is a lower bound.
- Data: [agentopt-research, `data/` at commit 9be395d](https://github.com/AgentOptimizer/agentopt-research/tree/9be395d59558c9612e7707010b6600134ca345c4/data). The explorer reads `docs/assets/frontiers/data.json`, which `scripts/make_frontier_data.py` regenerates from those files.

[Run your own benchmark](../getting-started/your-benchmark.md) to explore recommendations for your workflow.
