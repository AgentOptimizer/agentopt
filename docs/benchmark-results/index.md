# Benchmark Results

AgentOpt supports two different recommendation goals. Choose the results that match the decision you want to make.

<div class="grid cards" markdown>

-   :material-chart-scatter-plot:{ .lg .middle } **Multi-objective recommendation**

    ---

    Explore a set of quality–cost trade-offs. Inspect the recorded HotpotQA recommendation experiment and understand the difference between a search's estimates and a complete benchmark frontier.

    [:octicons-arrow-right-24: Multi-objective results](multi-objective.md)

-   :material-trophy-outline:{ .lg .middle } **Single-objective selection**

    ---

    Compare configurations ranked by one quality metric, with deployment cost and latency alongside. Inspect selector comparisons that aim to identify one high-scoring configuration.

    [:octicons-arrow-right-24: Single-objective results](single-objective.md)

</div>

## Explore the recorded Pareto frontiers

The [Pareto Explorer](frontiers.md) lets you inspect quality–cost trade-offs across HotpotQA, MathQA, and six SCOPE datasets. HotpotQA and MathQA also include recorded latency. These are frontiers calculated from complete benchmark measurements; they are a reference for evaluating a search, not a measurement of how efficiently a search recovers the frontier.

[Open Pareto Explorer](frontiers.md){ .md-button .md-button--primary }

## Single-objective evaluation scope

The [quality rankings and selector comparisons](single-objective.md) evaluate single-objective selection. Reporting cost or latency beside a quality ranking does not turn that comparison into a multi-objective recommendation evaluation. To assess a Pareto recommendation method, measure the returned trade-offs and frontier coverage alongside evaluation spending.

## Read the cost units

**Search cost** is spending on evaluations while selecting models. **Deployment cost** is the estimated cost of running a chosen configuration on one question or task. The explorer displays deployment cost per **1,000 queries**; the `results.choose(max_cost_usd=...)` API accepts cost per **question**. Benchmark pages document their measurements, dataset sizes, and recorded accounting rates.
