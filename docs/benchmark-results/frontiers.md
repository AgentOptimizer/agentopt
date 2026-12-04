---
hide:
  - toc
---

# Pareto Frontiers

Each point is one way to assign a model to every role in an agent workflow. The frontier marks the assignments that no other assignment beats. It is numbered in the order you choose, lowest cost first by default. Pick a benchmark, then click a point to see which model runs each role. Hold the left mouse button and drag across the plotted area to zoom to that rectangle. Drag in either direction; the ticks show the selected range. Press Escape to cancel a drag. Use ↺ at the top right of a plot to restore its full range. The list keeps the complete frontier in the chosen sort order. Selecting an entry reveals it in every projection, restoring only plots where the point was outside the zoomed range. For assignments at identical coordinates, choose an entry in the frontier list.

<div id="fr-app" data-src="../../assets/frontiers/data.json"></div>

<noscript>The interactive frontier explorer needs JavaScript.</noscript>

## How to read this

- **Quality** is the mean score over every question in the benchmark. **Cost** is the mean token-derived cost per question, scaled to 1,000 queries, from recorded token counts and model prices. It is not a provider invoice.
- In the quality and cost view, an assignment is on the frontier when no other assignment costs no more and scores at least as high. Ties go to the cheaper assignment. In the three-objective view, it is on the frontier when no other assignment is at least as good on quality, cost and latency and better on at least one.
- **Latency** in the published benchmark collection is available for HotpotQA and MathQA. In the data collected for these two benchmarks, it is the cumulative server-side LLM latency per question, in seconds, and it excludes tool execution time. This applies only to the collected HotpotQA and MathQA data, not to future latency measurements. Four MathQA cells (Qwen3 32B answering, DeepSeek R1 critiquing) hit a context overflow, so their latency is a lower bound.
- The published benchmark collection covers every assignment on every question.
- Data: [agentopt-research, `data/` at commit 9be395d](https://github.com/AgentOptimizer/agentopt-research/tree/9be395d59558c9612e7707010b6600134ca345c4/data). The explorer reads `docs/assets/frontiers/data.json`, which `scripts/make_frontier_data.py` regenerates from those files.

In a local [submission preview](../submission-format.md#preview-stored-runs-in-the-local-pareto-explorer), **Submitted runs** includes sparse searches with known costs for all observed cells. Their **observed frontier** compares assignments by mean quality, cost and, in the three-objective view, latency over each assignment’s evaluated questions. The chart shows overall coverage, and selecting a point shows its sample size. Assignments can cover different questions, so the frontier may change with more evaluations.

See [Benchmark Results](index.md) for the tables behind the single-objective selector comparisons.
