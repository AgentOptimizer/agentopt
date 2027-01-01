# Tracking Internals {#how-it-works}

## Architecture Overview

AgentOpt observes LLM requests to track usage, reuse responses, and apply routing policies. Model recommendation uses those records while evaluating candidate workflow configurations. The diagram shows the in-process Python path:

```mermaid
graph TD
    subgraph "Your Code (unchanged)"
        A[Agent] --> B[LLM Framework]
    end
    subgraph "Transport Layer"
        B --> C["httpx.Client.send()"]
    end
    subgraph "AgentOpt (transparent)"
        C --> D[Interceptor]
        D --> E[Response Cache]
        D --> F[Call Recorder]
        F --> G[Token Counter]
        F --> H[Latency Timer]
    end
    C --> I[LLM API]
```

## The Interception Layer

For in-process SDKs that use `httpx`, AgentOpt patches `httpx.Client.send()` and `httpx.AsyncClient.send()` to observe supported LLM API requests:

```
your_agent(input)
  +-- framework internals (LangChain, CrewAI, etc.)
        +-- httpx.Client.send()   <-- intercepted here
              +-- LLM API (OpenAI, Anthropic, etc.)
```

Subprocess agents run outside that Python process. AgentOpt directs supported CLI requests through a session proxy and supplies the proxy and certificate settings to child processes.

| Agent shape | Interception point | Setup |
|---|---|---|
| In-process Python agent | HTTP client before encryption | `httpx` patch during tracking |
| Subprocess or CLI agent | HTTPS traffic through a session proxy | Child-process proxy and certificate settings |

Both paths share tracking, caching, and routing. They can use a local backend or a shared `agentopt serve` daemon selected with `AGENTOPT_GATEWAY_URL`. See [Interception Architecture](../api/proxy.md) for proxy setup, certificate trust, supported API hosts, Docker handling, and the complete local/daemon flow. Framework-specific constraints are documented in the [selection examples](https://github.com/AgentOptimizer/agentopt/tree/main/examples/selection) and [routing examples](https://github.com/AgentOptimizer/agentopt/tree/main/examples/routing).

## What Gets Tracked

For each intercepted call, AgentOpt records:

| Field | Description |
|:------|:------------|
| `model` | Model name (e.g., `gpt-4o`) |
| `prompt_tokens` | Input token count |
| `completion_tokens` | Output token count |
| `latency_seconds` | Wall-clock API call duration |
| `data_id` | Which datapoint triggered this call |
| `combo_id` | Which model combination was being evaluated |
| `cached` | Whether the response was served from cache |

## Attribution with ContextVars

AgentOpt uses Python's `contextvars` to attribute in-process LLM calls to the active datapoint and model configuration:

```python
with tracker.track(data_id="dp_1", combo_id="gpt4o+haiku"):
    result = agent(input_data)
    # All LLM calls in this block are tagged with dp_1 + gpt4o+haiku
```

Parallel evaluations use separate tracking sessions. Custom thread or task creation must preserve the active context; see [context propagation limits](../api/proxy.md#contextvar-propagation-limits).

## Response Caching

AgentOpt caches at the HTTP level:

| Property | Detail |
|:---------|:-------|
| **Cache key** | SHA-256 of the full URL, routed request body (including response format), request headers except transport and per-attempt metadata, and the harness identity when present |
| **In-memory** | Thread-safe dict, always active |
| **On disk** | Optional SQLite database, flushed by background thread |

When an eligible request matches the [cache key](caching.md), AgentOpt returns the stored response and preserves the original latency measurement for fair comparisons.

!!! example "Cache savings in practice"
    If two model combinations share the same planner model, the planner call for each datapoint is identical and hits the cache. With 9 combinations and 3 planner models, you only pay for 3 unique planner calls per datapoint — not 9.

## The Selection Loop

The selector repeats these steps within the evaluation allowance:

1. **Choose work** — Select configurations and benchmark examples using the requested algorithm
2. **Run** — Instantiate the agent with a candidate model assignment and evaluate the selected examples
3. **Track** — Record token usage, latency, and cost via the interception layer
4. **Score** — Evaluate each output using `eval_fn(expected, actual)`
5. **Recommend** — Use the observations to produce one configuration in single-objective mode or a quality–cost recommendation set in multi-objective mode
6. **Continue or stop** — Publish progress and apply budget, user-stop, and algorithm-specific stopping rules

The default Gittins algorithm allocates further evaluations using their expected information value and cost; it can recommend configurations before every example has been evaluated. Other methods use different sampling and recommendation rules. See [Selection Algorithms](algorithms.md), [deployment preferences](../api/selectors.md#combined-objective-optional-costlatency-weights), and [live recommendations](../api/selectors.md#live-recommendations-and-user-stopping).
