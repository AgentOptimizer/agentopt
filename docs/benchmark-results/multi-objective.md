# Multi-objective Recommendation

Multi-objective mode keeps quality and deployment cost as separate objectives. It returns an estimated Pareto recommendation set, letting you choose a configuration after seeing the available trade-offs. **Cost-Coupled Gittins (CC-Gittins)** is AgentOpt's core algorithm for this mode.

[Explore the recorded frontiers](frontiers.md){ .md-button .md-button--primary }
[Run your own benchmark](../getting-started/your-benchmark.md){ .md-button }

## HotpotQA recommendation experiment

[![Recorded HotpotQA experiment: evaluation spending and quality–cost recommendations across 20 seeds](../assets/hotpotqa_cost_frontier_20seed_recommendations.png)](../assets/hotpotqa_cost_frontier_20seed_recommendations.png)

The recorded HotpotQA experiment compares exhaustive evaluation with CC-Gittins across 20 seeds. The left panel shows **search spending**. The right panel shows returned model assignments in quality–cost space; color indicates how often an assignment was returned. Its horizontal axis is deployment cost in **USD per question**.

The figure reports both precision and recall because low search cost alone is not enough: recommendations should be close to the benchmark frontier and cover useful trade-offs. These are results for the recorded HotpotQA experiment, not guarantees for a different workflow, evaluation budget, or future inputs.

## A search's recommendations and a benchmark's frontier

| View | What it shows | What you can learn |
|---|---|---|
| [Pareto Explorer](frontiers.md) | Complete recorded measurements for every listed configuration | Which measured trade-offs exist in each benchmark |
| [Recorded demo](../demo.md) | An AgentOpt CC-Gittins run, presented in a video layout | How evaluation spending and recommendations evolve |
| [Live Pareto view](../getting-started/your-benchmark.md#watch-the-estimated-pareto-frontier) | Estimated recommendations as your search runs | Which configurations currently look useful for your workflow |

The explorer's complete-data frontier is a reference, not a CC-Gittins search result. It does not by itself measure frontier recovery or evaluation savings. HotpotQA and MathQA each contain **100 configurations** from 10 candidates for each of two roles.

The explorer can also include **recorded latency** for HotpotQA and MathQA. AgentOpt's documented `objective_mode="multi"` recommendation API optimizes **quality and cost**; the explorer's three-objective view does not imply a latency objective in that API.

## Choose a configuration for deployment

Run `ModelSelector` with `objective_mode="multi"`, inspect `results.get_recommendations()`, then use `results.choose(max_cost_usd=...)` to select under a deployment cost limit in USD per question. The limit is separate from the search's evaluation budget.

CC-Gittins uses conservative quality and cost estimates for its recommendations. They concern the supplied evaluation dataset and can change with additional observations. Early stopping can leave no recommendation, and the returned set need not recover the complete benchmark frontier. See [Selection Algorithms](../concepts/algorithms.md) for the estimation rules and [Results](../api/results.md) for deployment preferences.

For rankings and selector comparisons that optimize one score, see [Single-objective Benchmark Results](single-objective.md).
