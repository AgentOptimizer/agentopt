# Response Caching

AgentOpt caches LLM responses at the HTTP level to avoid redundant API calls during model selection.

## How It Works

```mermaid
graph LR
    A[LLM Call] --> B{In cache?}
    B -->|Yes| C[Return cached response]
    B -->|No| D[Call API]
    D --> E[Store in memory]
    E --> F[Background flush to SQLite]
```

| Property | Detail |
|:---------|:-------|
| **Cache key** | SHA-256 of the full URL, routed request body (including response format), request headers except transport and per-attempt metadata, and the harness identity when present |
| **In-memory** | Thread-safe dict — always active when caching is on |
| **On disk** | Optional SQLite database (`cache.db`), flushed every 10 seconds by a background thread |

Cached responses retain their original token usage and latency measurement.
Selection results use these to estimate deployment cost and latency, while
`selection_cost` excludes cache hits because they incur no new provider charge.
The `response-v4` key leaves old files in place and starts with a cold cache.
Older keys could mix anonymous requests with calls authenticated by request
hooks or custom gateway headers. The first request for each entry contacts
the provider again and may incur a charge. Successful calls with unmeasurable
token usage are recorded and omitted from the response cache.

### Account isolation and storage

AgentOpt includes cookies, provider keys, workspace IDs and custom gateway
headers in the request hash. Header names are case-insensitive. Different
values of `apikey`, `Ocp-Apim-Subscription-Key`, `CF-AIG-Authorization`,
`X-Goog-User-Project` or `X-Workspace` produce different cache entries.
Common transport fields, trace IDs and SDK retry counters are omitted.
If the provider sends `Vary: *` or varies by an omitted field, AgentOpt
skips storage. Other `Vary` fields are already covered by the request hash.

`Cache-Control: no-store`, `private` and `no-cache` prevent storage in
memory and on disk. A request with these directives also bypasses existing
entries. Only `Content-Type` and `Content-Language` are retained from the
provider's response headers. Protect the cache directory as sensitive data.
Response bodies can contain private information, and upgrading does not
remove headers stored by older versions.

Call records omit URL user information and redact recognized credential parameters
such as `key` and `api-key`. The actual request and its cache key still use
the original URL. Avoid putting secrets in paths or custom query parameters.
In-process HTTPX calls using an authentication handler (`auth=`) or request
hooks bypass caching because they can change credentials after AgentOpt's
lookup. Responses reached through HTTPX redirects or after a transport
changes the request identity are excluded from storage. Requests with
credentials already set in headers can use the cache. If a custom transport
uses credentials invisible to AgentOpt, disable caching for that tracker.

### Python SDK transports

Local AgentOpt sessions can also measure direct `aiohttp` model POSTs, including
asynchronous Google GenAI calls. The observer reads the same chunks as the
caller and preserves client TLS settings and streaming. It does not change
models, request additional usage fields or cache responses. Repeating these
calls can incur a new charge. A response closed before a final receipt leaves
the charge unknown.

An explicit proxy takes precedence and disables this observer to avoid double
counting. In daemon mode, `aiohttp` calls must actually pass through the
session proxy to be measured. Other transports that bypass both the in-process
hooks and the session proxy have no automatic coverage.

Offline SDK checks used loopback providers for Google GenAI, Anthropic Messages,
OpenAI Chat Completions and OpenAI Responses. The checks covered synchronous
and asynchronous JSON and streaming calls. They verify the SDK integration
against simulated receipts. Actual providers control which counts are returned.

## Why It Matters

During model selection, many LLM calls are identical:

!!! example "Shared model calls"
    If two configurations produce the same planner request, the second can reuse the first response once it is cached. Matching depends on the request path and body, including the model, messages, and parameters. Concurrent cache misses can still make separate provider calls.

!!! example "Using your own harness"
    AgentOpt separates harness responses by role, candidate model, harness name,
    version and configuration ID. A planner using the same public identity and
    request can reuse its response when another role changes or a run restarts.
    Change the version or configuration ID when the harness behavior changes.
    Sample and trial IDs do not affect matching. Ordinary Role-Model requests
    retain their existing cache keys.

    Calls outside a named role in a multi-role harness evaluation use the full
    set of candidates to avoid attributing a shared request to the wrong role.
    The same rules apply to intercepted subprocesses. Upgrade the daemon along
    with the client before running harness evaluations through a gateway.
    Responses cached before harness isolation are not reused for harness calls.

!!! example "Re-running a benchmark"
    A new run can reuse matching requests from an earlier run, including when only the scoring function changes. New requests or changed prompts can incur charges; scoring and selection still take time.

!!! info "Stopping and restarting"
    A user stop ends the selection run after the currently scheduled work completes. Gittins can restore saved evaluations and selection progress from its separate checkpoint; see [continuation settings and limits](../getting-started/your-benchmark.md#continue-after-closing-the-window). Response caching reuses matching LLM responses independently of checkpointing. For other algorithms, or with checkpointing disabled, a new selector starts selection again while reusing available cached responses. Cache entries already flushed to disk survive process restarts; an abrupt exit can lose more recent entries.

## Choosing a Cache Directory

In local mode, `LLMTracker()` enables caching in `.agentopt_cache` by default.
Set `cache_dir` to use a benchmark-specific directory:

```python
from agentopt.proxy import LLMTracker

tracker = LLMTracker(cache_dir="./llm_cache")
selector = ModelSelector(
    ...,
    tracker=tracker,
)
results = selector.select_best()
# Cache automatically flushed to ./llm_cache/cache.db
```

On subsequent runs with the same `cache_dir`, entries are loaded from disk at
startup. Use `LLMTracker(cache_dir=None)` for memory-only caching. If
`AGENTOPT_GATEWAY_URL` selects daemon mode, cache storage is managed by the
daemon rather than these local tracker settings.

## Cache Lifecycle

| Event | What Happens |
|:------|:-------------|
| `LLMTracker(cache_dir=...)` | Creates DB if needed, loads existing entries into memory |
| LLM call (cache miss) | Response stored in memory, marked dirty |
| Background flush (every 10s) | Dirty entries written to SQLite |
| `tracker.stop()` / `select_best()` returns | Final flush to disk |
| `tracker.clear_cache()` | Clears memory and deletes all DB rows |

## Disabling Cache

```python
tracker = LLMTracker(cache=False)
```

## Inspecting the Cache

The cache is a standard SQLite database:

=== "Count entries"

    ```bash
    sqlite3 ./llm_cache/cache.db "SELECT COUNT(*) FROM cache"
    ```

=== "Inspect stored latency"

    ```bash
    sqlite3 ./llm_cache/cache.db "SELECT key, json_extract(data_json, '$.latency_seconds') FROM cache LIMIT 10"
    ```

=== "Database size"

    ```bash
    ls -lh ./llm_cache/cache.db
    ```
