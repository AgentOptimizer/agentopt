---
hide:
  - navigation
  - toc
---

# Pareto Explorer

<div class="ao-brief" markdown>

Compare model assignments on a published benchmark or a submitted run. [How to read the charts](#how-to-read-this) · [Run your own benchmark](../getting-started/your-benchmark.md)

</div>

<div id="fr-local">
<div class="fr-local-row">
<strong>Open your own results</strong>
<label><input type="file" accept=".json,application/json" aria-describedby="fr-local-note"><span class="fr-local-pick">Choose a file</span></label>
<span>or drop it here</span>
</div>
<p class="fr-local-note" id="fr-local-note">Use the <code>submission.json</code> AgentOpt saved for your run (schema 1.0 or 1.1). It needs numerical results. The file is read in your browser and is never uploaded.</p>
<p class="fr-local-msg" role="status"></p>
</div>

<div id="fr-app" data-src="../../assets/frontiers/data.json"></div>

<noscript>The interactive frontier explorer needs JavaScript.</noscript>

## How to read this

For a submitted run, **Copy result link** keeps the selected configuration, chart mode and sort order. When names repeat, match the short ID to the start of the `submission_id` in your [sharing file](../data-sharing.md#check-delivery).

<div class="ao-details" markdown>

Purple points form the Pareto frontier. In the two-axis view, look toward the upper left for higher quality at lower cost. Select a point or table row to see the models for each role. When multiple configurations share a point, tap it again to cycle through them or choose one under **Selected configuration**.

**Copy model names** gives you display names as JSON. Check the model IDs with your provider before using them in code.

<details markdown>
<summary>Chart controls and three-dimensional view</summary>

For benchmarks with latency, drag the three-axis chart or use the arrow keys to rotate it. Its gray mesh connects measured Pareto points as a visual guide. Only the points represent measured assignments. Select an assignment to locate it in the three projections. In a two-axis plot, drag a box to zoom, press Escape to cancel the drag, or use ↺ to restore the full range. To watch recommendations during a search, [run your benchmark with the live Pareto view](../getting-started/your-benchmark.md#watch-the-estimated-pareto-frontier).

HotpotQA and MathQA include latency. This page displays recorded results. The desktop chart shows quality and cost during a search. [Compare latency support across versions](../api/selectors.md#latency-support).

</details>

<details markdown>
<summary>Measurement details and data coverage</summary>

The published benchmarks contain **complete measurements**. When a [submission feed](../submission-format.md#preview-stored-runs-in-the-local-pareto-explorer) is connected, **Submitted runs** also shows sparse evaluations with known costs for all observed cells. Their frontier compares mean metrics over the questions evaluated for each assignment. Check the coverage and each point’s sample size when comparing assignments that covered different questions.

- **Quality** is the mean score over the evaluated questions for that assignment. **Cost** is the mean token-derived cost per question, scaled to 1,000 queries, from recorded token counts and model prices. It is not a provider invoice.
- A configuration is dominated when another is at least as good on every displayed objective and strictly better on at least one: higher quality, lower cost, and (in the three-objective view) lower latency. The quality–cost frontier displays one representative for identical objective values. Numbers follow your chosen sort order, lowest cost first by default.
- In the published collection, **latency** is available for HotpotQA and MathQA. These benchmarks measure cumulative server-side LLM latency per question in seconds, excluding tool execution time. Four MathQA cells (Qwen3 32B answering, DeepSeek R1 critiquing) hit a context overflow, so their latency is a lower bound. For submitted runs, the plot uses the latency metric recorded by the runner.

</details>

<details markdown>
<summary>Data sources and research</summary>

- Data: [agentopt-research, `data/` at commit 9be395d](https://github.com/AgentOptimizer/agentopt-research/tree/9be395d59558c9612e7707010b6600134ca345c4/data). The explorer reads `docs/assets/frontiers/data.json`, which `scripts/make_frontier_data.py` regenerates from those files.

- [Algorithm paper](https://arxiv.org/abs/2610.26676) and [companion code](https://github.com/AgentOptimizer/agentopt-research#setup-and-quick-start).

</details>

</div>
