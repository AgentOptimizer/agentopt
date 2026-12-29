# How It Works

Suppose your agent uses a planner to break down a question and a solver to answer it. With three candidate models for each role, you have nine possible assignments. A plan that helps one solver may confuse another, so AgentOpt evaluates each assignment by the final answer.

## Define what counts as success

Give AgentOpt the available models for each role, examples with expected answers, and a scoring function. Higher scores should indicate better outcomes. Use your current configuration as a baseline.

[Prepare your examples and scorer](../getting-started/your-benchmark.md#prepare-examples-and-a-scorer)

## Choose the output

- **One recommendation** fits a workflow with a single scoring objective. Use the default `objective_mode="single"`.
- **Several cost and quality options** help when you want to decide how much to spend after the search. Use `objective_mode="multi"` to get a set of estimated trade-offs.

AgentOpt allocates evaluation work across configurations. The default Gittins methods can recommend candidates before evaluating every combination on every question. [Compare selection algorithms](algorithms.md).

## Check the recommendation

Compare the suggested configuration and your baseline on the same held-out examples. Check the score, cost and latency before switching. If the scores are close, more examples can help you decide whether the change is worthwhile.

[Read the results](../api/results.md) · [Understand cost and latency](cost-and-latency.md) · [See how calls are tracked](how-it-works.md)
