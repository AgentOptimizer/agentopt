# Cost and Latency

The search spends money to compare configurations. Once you choose one, each new query has its own deployment cost.

## Set the evaluation budget

Use `max_search_cost_usd` for the search budget in supported methods. Work already scheduled can take the total above this soft limit. Small budgets may leave you with too few observations for a recommendation.

[Evaluation fractions and budgets](../api/selectors.md#evaluation-fractions-and-budgets)

## Compare deployment costs

Pareto Explorer shows estimated deployment cost in USD per 1,000 queries. The Python API accepts a limit in USD per query.

For example, a budget of $2 per 1,000 queries corresponds to $0.002 per query. After a multi-objective search, apply that limit to your recommendations.

```python
choice = results.choose(max_cost_usd=0.002)
if choice is not None:
    print(choice.combo)
else:
    print("No recommendation fits this budget.")
```

Costs depend on measured token use and the prices used for the evaluation. Verify current provider rates before planning a rollout.

## Read latency measurements

For a latency penalty or an optional third search objective, [check your installed API](../api/selectors.md#latency-support).
For HotpotQA and MathQA, Pareto Explorer reports mean cumulative model server time per question in seconds. It excludes tool execution. Submitted runs can use a different timer, including cache-adjusted agent runtime. Compare results measured with the same timer.

[Explore recorded assignments](../benchmark-results/frontiers.md) · [Check how timing is recorded](../submission-format.md) · [Track calls in Python](../api/tracker.md)
