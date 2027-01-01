---
date: 2026-11-30
slug: why-your-agent-needs-a-model-combo-optimizer-not-just-a-model
description: How to compare planner and solver combinations on your own tasks and choose a configuration within your deployment budget.
template: project-blog-post.html
authors:
  - qianxie
  - wenyuehua
  - yuelihe
  - sripadkarne
  - armaanagrawal
  - nikospagonas
  - eugenewu
  - kostiskaffes
  - nairencao
  - tianyipeng
categories:
  - Research
  - Pareto Recommendation
---

# Why Your Agent Needs a Model Combo Optimizer, Not Just a Model

**Project Leads (v0.2):** Qian Xie and Yueli He

**Project Leads (v0.1):** Wenyue Hua and Tianyi Peng

An agent's quality, cost, and latency depend on the models assigned throughout its workflow. A planner shapes what a solver sees; a critic changes which answers get revised. Choosing models for these roles means evaluating how they work together on your task.

AgentOpt helps you explore those choices using your own benchmark. Its multi-objective mode recommends a set of quality–cost trade-offs, so you can choose a configuration that fits your deployment budget. Latency can also enter a weighted objective; the algorithm paper's [companion codebase](https://github.com/AgentOptimizer/agentopt-research#setup-and-quick-start) supports Pareto recommendation across all three measures. Each configuration assigns a model to every role in the workflow.

[Explore the Pareto frontiers](../../benchmark-results/frontiers.md){ .md-button .md-button--primary }
[Watch the demo](../../demo.md){ .md-button }

Cost-Coupled Gittins (CC-Gittins) is the core algorithm behind AgentOpt’s multi-objective model recommendations. Our paper, [*Which Model for Which Role? Cost-Efficient Pareto Recommendation for LLM Agentic Workflows*](https://arxiv.org/abs/2610.26676), describes the algorithm and evaluates it against baselines.

<!-- more -->

## Evaluate the whole workflow

With 10 candidate models for each of three roles, there are **1,000 configurations**. Evaluating each on 200 questions would require 200,000 workflow evaluations, each potentially containing several LLM calls. This is an illustrative search space; the recorded HotpotQA and MathQA benchmarks each use two roles and 100 configurations.

A model's performance in one role depends on the rest of the workflow. A planner may produce different instructions, choose different tools, or answer directly. A solver then operates on that context. Measuring the final task score captures these interactions without requiring a separate reference answer for every intermediate step.

You provide the workflow, candidate models, evaluation inputs, reference answers, and a scoring function. The scorer defines quality for your application: for example, answer correctness, token-level F1, or a task-specific judge score. Representative inputs and an appropriate scorer are essential to making the resulting recommendations useful.

## Explore a frontier of useful choices

Quality and deployment cost can favor different configurations. Consider two assignments in the recorded HotpotQA benchmark:

| Planner | Solver | Mean F1 | Deployment cost per 1,000 queries |
|---|---|---:|---:|
| Qwen3 Next 80B A3B | gpt-oss-120b | 71.83% | $0.639 |
| Qwen3 32B | DeepSeek R1 | 74.66% | $4.038 |

These are complete 200-question measurements, using the experiment's recorded token-accounting rates. Both assignments lie on the measured quality–cost frontier. One offers lower cost; the other offers higher quality. The [HotpotQA results](../../benchmark-results/index.md#hotpotqa) document the measurements, and the [Pareto Explorer](../../benchmark-results/frontiers.md) shows the other configurations.

![The Pareto Explorer for the recorded HotpotQA benchmark, showing the quality–cost frontier and the planner and solver of the selected assignment](../../assets/blog-explorer-quality-cost.png)

*Figure 1. The [Pareto Explorer](../../benchmark-results/frontiers.md) for the recorded HotpotQA benchmark. Each point is a complete planner–solver assignment, and blue points lie on the quality–cost frontier. The selected point, Qwen3 32B with DeepSeek R1, is the higher-quality assignment in the table above.*

A configuration is **Pareto-optimal** within the evaluated set when no other configuration is at least as good on both quality and cost and strictly better on one. A frontier can therefore contain several useful choices, each suited to a different deployment preference.

The complete-data frontier describes the available trade-offs. During a search, AgentOpt has only partial observations and returns an **estimated Pareto recommendation set**. More evaluations can change that set; recovering the full benchmark frontier and performing well on future inputs are separate questions.

## Search with CC-Gittins

**Cost-Coupled Gittins (CC-Gittins)** is AgentOpt's core algorithm for multi-objective model recommendation. It uses a practical connection: a configuration that costs more to deploy also costs more to evaluate. Search spending accumulates across every tested configuration, including those you never deploy. CC-Gittins uses these evaluation costs, estimated quality, and uncertainty to decide which observations are worth buying next.

The search begins with a small batch of questions for every configuration. Those observations establish initial quality and cost estimates. It then alternates between quality and deployment-cost directions, selecting further batches to evaluate and sharing each observation between both directions.

As evaluations finish, AgentOpt updates its estimates of each configuration's mean quality and cost over the supplied dataset. By default, multi-objective recommendations use a conservative quality estimate and a conservative cost estimate: the quality mean minus one model-based standard deviation, and the cost mean plus one. The non-dominated configurations under these estimates form the recommendation set.

These estimates help account for incomplete evaluation; they are not statistical guarantees about future performance. You can inspect the set as the search runs and stop when you have enough evidence for a decision. Evaluation budgets and completion of the finite dataset also limit the search. See [Selection Algorithms](../../concepts/algorithms.md) for the sampling and stopping rules.

![AgentOpt's live Pareto view during a HotpotQA search, with the estimated frontier and the list of recommended combinations](../../assets/hotpotqa-multi-ui.png)

*Figure 2. The live Pareto view during a replayed HotpotQA search over 100 planner–solver assignments and 200 questions. The chart shows the estimated frontier, and the cards list the current recommendations with the number of questions tested for each. At this point the search had completed 50% of its assignment–question evaluations.*

## How much does it cost to find good trade-offs?

We compared CC-Gittins with baseline methods on eight quality–cost benchmarks across 20 matched seeds. In each replay, we charged the recorded API cost for every evaluation the search selected and used the complete benchmark measurements as the reference frontier. The benchmarks span two to five roles and up to 1,681 configurations.

At 10% of exhaustive evaluation cost, mean precision and recall on Stack Overflow are 97% and 98%. Coverage varies: HotpotQA reaches 99% precision but 74% recall at 30% cost. Precision measures how many recommendations are truly Pareto-optimal; recall measures how much of the frontier is recovered. High precision can coexist with incomplete coverage. See [Sections 5.1–5.2](https://arxiv.org/pdf/2610.26676#page=7) for the protocol and comparisons.

## When latency matters

Latency can change which configuration you would deploy. Two assignments with similar quality and dollar cost may take different amounts of time, making response speed a useful additional objective.

The paper evaluates **quality–cost–latency Pareto recommendation** on HotpotQA and MathQA. Its latency metric sums server-reported LLM durations per question, excluding tool execution time; it is not end-to-end user waiting time. See [Section 5.3 and Appendix D](https://arxiv.org/pdf/2610.26676#page=9).

You can explore those recorded three-objective frontiers in the [Pareto Explorer](../../benchmark-results/frontiers.md), and run three-objective search with the paper's [companion codebase](https://github.com/AgentOptimizer/agentopt-research#setup-and-quick-start). The PyPI 0.2.0 release supports `lambda_latency` in single mode. The source checkout also offers [optional three-objective Gittins search](../../api/selectors.md#latency-support).

![The Pareto Explorer's three-objective view of HotpotQA: a rotatable 3D plot and three linked two-axis plots](../../assets/blog-explorer-three-objective.png)

*Figure 3. The Explorer's quality–cost–latency view of the recorded HotpotQA measurements. Drag the 3D plot to rotate it. The three smaller plots show each pair of objectives, and the selected assignment is marked in all four.*

## Choose one objective or several trade-offs

AgentOpt supports both decision styles:

| | Multi-objective recommendation | Single-objective selection |
|---|---|---|
| Goal | Explore quality and deployment cost separately | Optimize one scoring rule |
| Output | An estimated Pareto recommendation set | One recommended configuration |
| Mode | `objective_mode="multi"` | `objective_mode="single"` |
| Default algorithm | CC-Gittins | Single-objective Gittins |
| Read the result | `get_recommendations()` and `choose(...)` | `get_best_combo()` |

Single-objective mode is the API default. It optimizes quality unless you supply cost or latency weights to form a scalar combined objective. Multi-objective mode keeps quality and cost separate, allowing you to apply a deployment preference after seeing the alternatives.

For a latency-aware scalar objective, combine your quality score with `lambda_latency` and, optionally, `lambda_cost`. The [Selectors reference](../../api/selectors.md#combined-objective-optional-costlatency-weights) explains normalization and weighting. These weights express deployment preferences; they are separate from the cost of conducting the search.

## Keep evaluation and deployment budgets separate

Searching for a configuration and running it in deployment incur different costs:

- **Evaluation budget:** `max_search_cost_usd` limits new spending during the search. It is a soft cap because work already scheduled can exceed the limit.
- **Deployment budget:** `results.choose(max_cost_usd=...)` selects from the returned recommendations using a cost limit in **USD per question**.

Follow the [Quick Start](../../getting-started/quickstart.md) to define `MyAgent`, `dataset`, and `eval_fn`, and use candidate models available to your account. Then request quality–cost recommendations:

```python
from agentopt import ModelSelector

selector = ModelSelector(
    agent=MyAgent,
    models={
        "planner": ["gpt-4o", "gpt-4o-mini", "gpt-4.1-nano"],
        "solver": ["gpt-4o", "gpt-4o-mini", "gpt-4.1-nano"],
    },
    dataset=dataset,
    eval_fn=eval_fn,
    objective_mode="multi",
    upload=False,
    max_search_cost_usd=1.0,  # soft limit on evaluation spending
)
results = selector.select_best(show_ui=False)

for candidate in results.get_recommendations():
    print(candidate.combo, candidate.conservative_accuracy,
          candidate.conservative_cost_usd)

chosen = results.choose(max_cost_usd=0.01)  # deployment USD per question
if chosen is not None:
    print("Selected models:", chosen.combo)
else:
    print("No recommendation fits this deployment budget.")
```

A small evaluation budget can leave too little evidence to recommend anything. A strict deployment limit can leave no eligible configuration. Use the [Results API](../../api/results.md) to inspect estimates and apply a cost limit, score floor, or cost weight.

## Inspect the evidence and try your own benchmark

The [Pareto Explorer](../../benchmark-results/frontiers.md) provides frontiers computed from complete recorded measurements for HotpotQA, MathQA, and six SCOPE datasets. It shows which measured trade-offs exist and which models make up each configuration. It does not by itself measure how efficiently a search discovers those trade-offs.

[Benchmark Results](../../benchmark-results/index.md#single-objective-evaluation-scope) contains model and configuration measurements, plus GPQA and BFCL comparisons of single-objective selectors. Those selector comparisons measure finding one high-scoring model, rather than the quality or coverage of a Pareto recommendation set.

To explore your own workflow, use [Run Your Benchmark](../../getting-started/your-benchmark.md) for data preparation, live Pareto charts, budgets, stopping, and continuation. The [demo](../../demo.md) illustrates a recorded AgentOpt run with a presentation layout made for the video.

Recommendation compares configurations before deployment. Per-call **routing is under development**; its [development reference](../../api/router.md) describes the current interfaces and limitations.

*Read the [original blog post (March 22, 2026)](../2026/03/22/why-your-agent-needs-a-model-optimizer-not-just-a-model/index.md).*
