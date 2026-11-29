<p align="center">
  <img width="360" alt="AgentOpt" src="docs/assets/logo.png" />
</p>

<p align="center">
  <strong>Find the right LLM models for your AI agents.</strong>
</p>

<p align="center">
  <em>Explore quality–cost trade-offs for your agent with cost-efficient search.</em>
</p>

<p align="center">
  <a href="https://pypi.org/project/agentopt-py/"><img src="https://img.shields.io/pypi/v/agentopt-py?logo=python&logoColor=white&color=3776ab" alt="PyPI"></a>
  <!-- <a href="https://pepy.tech/projects/agentopt-py"><img src="https://static.pepy.tech/badge/agentopt-py" alt="Downloads"></a> -->
  <!-- <a href="https://github.com/AgentOptimizer/agentopt"><img src="https://img.shields.io/github/stars/AgentOptimizer/agentopt?style=flat&logo=github&color=181717" alt="GitHub stars"></a> -->
  <a href="https://github.com/AgentOptimizer/agentopt/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat" alt="License"></a>
  <a href="https://agentoptimizer.github.io/agentopt/"><img src="https://img.shields.io/badge/docs-website-blue?style=flat&logo=materialformkdocs&logoColor=white" alt="Docs"></a>
</p>

<p align="center">
  AgentOpt is supported by <a href="https://daplab.cs.columbia.edu/">DAPLab</a> at Columbia University.
</p>

<p align="center">
  <img width="900" alt="HotpotQA evaluation cost and quality–cost recommendations" src="docs/assets/hotpotqa_cost_frontier_20seed_recommendations.png" />
</p>

---

## Watch the demo

[![AgentOpt demo: explore the Pareto frontier and choose a model assignment](docs/assets/video/agentopt-cover.png)](https://agentoptimizer.github.io/agentopt/demo/)

[Watch the walkthrough](https://agentoptimizer.github.io/agentopt/demo/) · [Download the video](https://agentoptimizer.github.io/agentopt/assets/video/agentopt-demo.mp4)

The HotpotQA segment visualizes a recorded AgentOpt run using real evaluation records. It shows how Cost-Coupled Gittins (CC-Gittins), AgentOpt's core algorithm for multi-objective model recommendation, explores quality–cost trade-offs.

Its presentation layout is designed for the video rather than captured from the current product interface. To watch your own search as evaluations finish, [run the live Pareto view](docs/getting-started/your-benchmark.md#watch-the-estimated-pareto-frontier).

<sub>Video by Yueli He and Yucheng Pan. Thank you for creating this walkthrough.</sub>

## News
[2026/04] Version 0.1.0 released.


## Why AgentOpt

**Framework-agnostic by construction.** AgentOpt intercepts LLM calls at the one place every SDK eventually goes through — the outbound HTTP request — so it works the same with anything that ships an LLM call over the wire. No framework adapters, no plugin per provider, no wrapping your client. In-process Python frameworks (LangChain, LangGraph, CrewAI, LlamaIndex, AG2, OpenAI Agents SDK, plain `openai`/`anthropic`) attach through an `httpx` patch; subprocess and CLI agents (Claude Code, Gemini CLI, OpenHarness, Terminal Bench, OpenClaw) attach through `HTTPS_PROXY` with a local CA. The same code works on both — and on anything custom you write tomorrow.

On top of that one primitive, AgentOpt gives you three capabilities that share the same proxy, the same record schema, and the same cache:

- **Model recommendation** — explore quality–cost trade-offs across model configurations and recommend deployment options for your agent.
- **Routing** — swap models *per call* at runtime based on prompt, history, or any policy you write.
- **Tracking** — just record token usage, latency, and per-query cost across an agent run.

**Model choices multiply across roles.** Our two-role benchmarks use 10 candidate models per role, yielding **100 configurations**. Exhaustively evaluating those configurations on just 100 examples requires **10,000 workflow runs**, each potentially involving multiple LLM calls. AgentOpt supports user-defined roles and candidate model sets: with 10 candidates per role, a five-role workflow would have **100,000 configurations**.

AgentOpt uses Gittins selection by default to allocate evaluation effort using estimated quality, uncertainty, and evaluation cost, and the routing API lets you keep refining at runtime once you've shipped.

## Use Cases

### Multi-objective model recommendation — explore quality–cost trade-offs

Give AgentOpt your agent, candidate models, benchmark questions and a scorer. A configuration assigns a model to each role in your workflow. AgentOpt evaluates these configurations before deployment and recommends options based on your benchmark. Choose the result you need:

- **Multi-objective Pareto recommendations** provide a set of configurations representing estimated quality–cost trade-offs. Set `objective_mode="multi"` to inspect the recommendations and choose a configuration within your deployment budget per question.
- **Single-objective selection** recommends one combination for your scoring objective. This is the default.

For example, these benchmark runs found combinations with similar accuracy at very different costs:

| Benchmark | Expensive Combo | Acc | Cost | Budget Combo | Acc | Cost | Savings |
|-----------|----------------|-----|------|-------------|-----|------|---------|
| BFCL | Opus | 72% | $60.78 | Qwen3 Next | 71% | $1.87 | **32x** |
| HotpotQA | Opus + Opus | ~73% | $2.71 | Qwen3 Next + gpt-oss-120b | 71.3% | $0.13 | **21x** |
| MathQA | Opus + Opus | ~98.5% | $5.89 | Ministral + C3 Haiku | 94.0% | $0.05 | **118x** |

Read more about these benchmarks in our [blog post](https://agentoptimizer.github.io/agentopt/blog/2026/03/22/why-your-agent-needs-a-model-combo-optimizer-not-just-a-model/).

### Online model routing — pick a different model per call

A `Router` chooses a model for each LLM call during execution, based on the prompt, prior calls in the session, or any feature you can compute. This lets you adapt model choices to each request's complexity and context. Common policies:

- **Length/complexity-based** — short prompts → small model, long context or tool-call-heavy → big model.
- **First-call-big** — a strong model for the planning hop, cheap models for the follow-ups.
- **Bandit / learned routing** — feed selection results back into a contextual bandit so routing decisions improve with traffic.
- **Provider failover & A/B** — route a fraction of traffic to a candidate model for live comparison without redeploying.

The routing API runs the same in-process or through the `agentopt serve` daemon, so you can prototype locally and switch a single env var to share the policy across many clients.

## Installation

```bash
pip install agentopt-py
```

This command installs the published PyPI release. The examples below describe the code in this checkout. To run them from source with the OpenAI SDK and the optional live chart, install from the repository root:

```bash
python -m pip install -e ".[plot]" openai
```

## Quick Start

Two axes determine which entry point you reach for:

- **Recommendation vs routing** — compare model assignments for your workflow's roles before deployment with `ModelSelector`, or choose a model *per LLM call* at runtime with `Router`.
- **In-process vs subprocess** — does your agent live in the same Python process as your script (LangChain, OpenAI SDK, …), or run as an external CLI / Docker container (Gemini CLI, Terminal Bench, Claude Code, …)?

A third deployment axis — **local proxy vs `agentopt serve` daemon** — is just an env-var flip; the code below is byte-identical between modes. The four canonical setups follow.

### 1. In-process agent + model recommendation

This example uses the OpenAI SDK and makes model API calls. Set `OPENAI_API_KEY` before running it. Each combination assigns one model to the planner and one to the solver.

```python
from openai import OpenAI
from agentopt import ModelSelector


class MyAgent:
    def __init__(self, models):
        self.client = OpenAI()
        self.planner_model = models["planner"]
        self.solver_model = models["solver"]

    def run(self, input_data):
        plan = self.client.chat.completions.create(
            model=self.planner_model,
            messages=[{"role": "user", "content": f"Plan: {input_data}"}],
        ).choices[0].message.content
        return self.client.chat.completions.create(
            model=self.solver_model,
            messages=[
                {"role": "system", "content": f"Follow this plan:\n{plan}"},
                {"role": "user", "content": input_data},
            ],
        ).choices[0].message.content


dataset = [
    ("What is the capital of France?", "Paris"),
    ("What is 2 + 2?", "4"),
    ("What color is the sky?", "blue"),
    # 100+ samples recommended for production; 10–20 surfaces clear winners.
]

def eval_fn(expected, actual):
    return 1.0 if expected.lower() in str(actual).lower() else 0.0

models = {
    "planner": ["gpt-4o", "gpt-4o-mini", "gpt-4.1-nano"],
    "solver":  ["gpt-4o", "gpt-4o-mini", "gpt-4.1-nano"],
}
selector = ModelSelector(agent=MyAgent, models=models, eval_fn=eval_fn, dataset=dataset)
results = selector.select_best()  # single-objective Gittins
print(results.get_best_combo())
results.print_summary()
```

Example summary (scores, costs and latency depend on the run):
```
    Model Selection Results
    ----------------------------------------------------------------------------
    Rank  Model                                     Accuracy  Latency      Price
    ----------------------------------------------------------------------------
>>>    1  planner=gpt-4.1-nano + solver=gpt-4.1-nano 100.00%    0.85s  $0.000420
       2  planner=gpt-4o-mini + solver=gpt-4o-mini   100.00%    1.20s  $0.002372
       3  planner=gpt-4o + solver=gpt-4o              100.00%    2.70s  $0.014355
    ...
```

To obtain **multi-objective Pareto recommendations** for quality and deployment cost on the same agent and dataset, keep the same `models` dictionary and replace the lines starting at `selector = ModelSelector(...)` with the following:

```python
selector = ModelSelector(
    agent=MyAgent, models=models, eval_fn=eval_fn, dataset=dataset, objective_mode="multi",
)
results = selector.select_best()
chosen = results.choose(max_cost_usd=0.01)  # deployment budget in USD per question
if chosen is not None:
    print(chosen.combo)
```

Use `results.get_recommendations()` to inspect the full recommendation set before choosing a configuration. At a local interactive Python prompt with a graphical Matplotlib backend, multi-objective Gittins opens the live Pareto chart automatically. A Python script runs without a window by default, even when launched from a terminal. In a desktop script, use `selector.select_best(show_ui=True)` to open the chart. Use `show_ui=False` for a terminal-only run.

The three-question example fits entirely within the warm-up. To watch adaptive search, use a larger [benchmark dataset](docs/getting-started/your-benchmark.md). LLM-as-judge is supported — call your judge LLM inside `eval_fn`; tracked judge calls count toward search spending.

### 2. Subprocess agent + model recommendation

When the agent is an external CLI (Gemini CLI, Claude Code, Terminal Bench, OpenHarness, …), `run()` shells out via `subprocess.run`. **You write zero env-var plumbing** — while a selection is in flight, AgentOpt patches `subprocess.Popen` to inject `HTTPS_PROXY` + the CA bundle into every child, so the CLI's LLM calls are intercepted and tracked the same way as in-process ones.

```python
import subprocess
from agentopt import ModelSelector


class GeminiCLIAgent:
    def __init__(self, models):
        self.model = models["agent"]

    def run(self, prompt):
        # No agentopt imports here. The subprocess patch handles routing.
        return subprocess.run(
            ["gemini", "-m", self.model, "-p", prompt],
            capture_output=True, text=True,
        ).stdout


selector = ModelSelector(
    agent=GeminiCLIAgent,
    models={"agent": ["gemini-2.5-flash", "gemini-2.5-pro"]},
    eval_fn=eval_fn,
    dataset=dataset,
    method="auto",
)
selector.select_best(parallel=False).print_summary()
```

For agents that ignore `HTTPS_PROXY` and need the proxy URL / CA cert injected into a config file (OpenClaw is the canonical case), `agentopt.get_current_session_proxy()` is the escape hatch — see the [`OpenClawAgent`](examples/shared/openclaw_agent.py) wrapper for the pattern. Working examples per CLI: [examples/selection/local/](examples/selection/local/).

### 3. Local backend + online model routing

A `Router` decides at every LLM call which model to use — no `models=` search space, no eval dataset. The same `MyAgent` from §1 is reused; only the harness around it changes.

```python
from agentopt import LLMTracker, RandomRouter

agent = MyAgent({"planner": "gpt-4o-mini", "solver": "gpt-4o-mini"})

router = RandomRouter(candidates=["gpt-4o-mini", "gpt-4.1-nano"], seed=0)
questions = [
    "What is the capital of France?",
    "What is 2 + 2?",
    "What color is the sky?",
]

with LLMTracker(router=router) as tracker:
    for i, q in enumerate(questions, 1):
        with tracker.track(data_id=f"q{i}"):
            print(agent.run(q))
tracker.print_summary()
```

Output:
```
Paris
4
Blue.
============================================================
Routing summary
============================================================

Model usage by datapoint:
  [q1]  2 call(s), 4.11s
      gpt-4.1-nano                     2.06s
      gpt-4.1-nano                     2.06s
  [q2]  2 call(s), 2.22s
      gpt-4.1-nano                     1.11s
      gpt-4.1-nano                     1.11s
  [q3]  2 call(s), 6.03s
      gpt-4o-mini                      3.01s
      gpt-4o-mini                      3.01s

Tokens per model:
  gpt-4.1-nano   prompt= 19268   completion=     8   total= 19276
  gpt-4o-mini    prompt=  9638   completion=     6   total=  9644

Total latency: 12.37s across 6 call(s)
```

`RandomRouter` is the simplest built-in policy. Write your own by subclassing `Router` and implementing `route(ctx) -> Optional[str]` — return a model name to swap, or `None` to keep the client's choice. The same code works for subprocess agents too (CLIs are routed at the mitmproxy hop). See the [router docs](https://agentoptimizer.github.io/agentopt/api/router/) and [`examples/routing/local/`](examples/routing/local/).

### 4. Daemon backend + online model routing

Same Python code as §3 — but the proxy state (cache, records, mitmproxy masters) lives in a long-lived `agentopt serve` daemon instead of this process. One gateway can serve many clients in any language, and routing policies preloaded on the daemon apply across all of them.

Start the daemon (in its own terminal):

```bash
# Plain daemon — clients bring their own routers.
agentopt serve --port 9000 --cache-dir ./shared_cache

# Or set a daemon-wide default router (per-session overrides still allowed).
agentopt serve --port 9000 \
    --routing-policy random --candidate-models gpt-4o,gpt-4o-mini --seed 42

# Or preload custom Router subclasses for clients to push per-session.
agentopt serve --port 9000 --policy-module ./my_policies.py
```

Then run the §3 script against it — only the env var changes:

```bash
AGENTOPT_GATEWAY_URL=http://127.0.0.1:9000 python my_routing_script.py
```

`LLMTracker` detects `AGENTOPT_GATEWAY_URL` in `__init__` and routes through `RemoteBackend`; in-process httpx calls forward through the daemon's per-session proxy port, and subprocess agents get that same port injected into `HTTPS_PROXY`. See [`examples/routing/daemon/`](examples/routing/daemon/) and [`examples/selection/daemon/`](examples/selection/daemon/).

### What you provide

All four setups share the same agent contract:

- `MyAgent.__init__(self, models)` — receive a dict like `{"planner": "gpt-4o", "solver": "gpt-4o-mini"}` and build your agent. For routing, the dict is the *initial* model assignment; the router overrides per call.
- `MyAgent.run(self, input_data)` — run on a single datapoint and return the output.

Selection additionally needs a `dataset` of `(input, expected)` pairs and an `eval_fn(expected, actual) -> float`; neither is required for routing.

## Framework Compatibility

Working examples for the frameworks and CLI agents named above. Examples are organised into four quadrants under [`examples/`](examples/): `{selection, routing} × {local, daemon}`.

| Framework | Type | Selection | Routing |
|-----------|------|-----------|---------|
| OpenAI Agents SDK | in-process | [openai_sdk.py](examples/selection/local/openai_sdk.py) | [openai_sdk.py](examples/routing/local/openai_sdk.py) |
| LangChain | in-process | [langchain.py](examples/selection/local/langchain.py) | [langchain.py](examples/routing/local/langchain.py) |
| LangGraph | in-process | [langgraph.py](examples/selection/local/langgraph.py) | [langgraph.py](examples/routing/local/langgraph.py) |
| CrewAI | in-process | [crewai_workflow.py](examples/selection/local/crewai_workflow.py) | [crewai.py](examples/routing/local/crewai.py) |
| LlamaIndex | in-process | [llamaindex.py](examples/selection/local/llamaindex.py) | [llamaindex.py](examples/routing/local/llamaindex.py) |
| AG2 | in-process | [AG2 1.x example](examples/selection/local/ag2_workflow.py) | [ag2.py](examples/routing/local/ag2.py) |
| OpenAI-Compatible API | in-process | [custom_agent.py](examples/selection/local/custom_agent.py) | [custom_agent.py](examples/routing/local/custom_agent.py) |
| Gemini CLI | subprocess | [gemini_cli.py](examples/selection/local/gemini_cli.py) | [gemini_cli.py](examples/routing/local/gemini_cli.py) |
| OpenHarness | subprocess | [openharness.py](examples/selection/local/openharness.py) | [openharness.py](examples/routing/local/openharness.py) |
| Terminal Bench | subprocess (Docker) | [terminal_bench.py](examples/selection/local/terminal_bench.py) | [terminal_bench.py](examples/routing/local/terminal_bench.py) |
| OpenClaw | subprocess | [openclaw.py](examples/selection/local/openclaw.py) | [openclaw.py](examples/routing/local/openclaw.py) |

## Selection Algorithms

`method="auto"` uses **Gittins**, included in the standard installation.
Choose the output with `objective_mode`: `"single"` (default) returns one
combination; `"multi"` returns accuracy/cost tradeoffs for an explicit deployment
choice. By default Gittins evaluates up to four questions per combination during
warm-up and uses batches of four for adaptive search. Both phases run in parallel
with up to four evaluations at once by default. The default allowance covers the
full combination–question grid, with no dollar cap. Set `max_search_cost_usd`
to limit total search spend (a soft cap). After a multi-objective run, use
`results.choose(max_cost_usd=...)` to set a deployment budget per question.

| `method=` | Single objective | Multiple objectives |
|---|---|---|
| `"auto"` / `"gittins"` | Gittins winner using a finite-dataset posterior | Two-axis Gittins accuracy/cost recommendation set |
| `"random"` | Evaluate randomly ordered configurations | — |
| `"ucb"` | UCB exploration over configurations and questions | — |
| `"bayesian"` | Gaussian-process optimization; requires `pip install "agentopt-py[bayesian]"` | — |
| `"random_configurations"` | Evaluate randomly ordered configurations | Evaluate randomly ordered configurations |
| `"random_questions"` | Evaluate every configuration on shared randomly ordered questions | Evaluate every configuration on shared randomly ordered questions |

```python
selector = ModelSelector(
    agent=MyAgent, models=models, eval_fn=eval_fn, dataset=dataset,
    method="auto", objective_mode="single",
    cost_scaling_factor=1e-4,  # search penalty per USD of evaluation cost
    max_search_cost_usd=10.0,
)
results = selector.select_best(parallel=True)
print(results.get_best_combo())
```

`cost_scaling_factor` controls whether an additional evaluation is worth its
cost. It does not penalize the deployed model's score. The optional
`lambda_cost` and `lambda_latency` parameters express that separate deployment
tradeoff; both default to zero.

For several accuracy/cost alternatives:

```python
selector = ModelSelector(
    agent=MyAgent, models=models, eval_fn=eval_fn, dataset=dataset,
    method="auto", objective_mode="multi", max_search_cost_usd=10.0,
)
results = selector.select_best(parallel=True)
for candidate in results.get_recommendations():
    print(candidate.combo, candidate.conservative_accuracy, candidate.conservative_cost_usd)
chosen = results.choose(max_cost_usd=0.01)  # deployment cost per question
if chosen is not None:
    print(chosen.combo)
```

Gittins starts with a small evaluation batch for every configuration. Its search
budget counts new non-cached token charges, including that warm start. Predicted
next-batch charges can underestimate actual spending; `search_cost_overshoot_usd`
reports any excess. Multi-objective recommendations use Gaussian finite-dataset
predictions and do not guarantee the complete true Pareto frontier. See the
[selector guide](https://agentoptimizer.github.io/agentopt/api/selectors/)
for budgets, stopping, and baseline semantics.

### Live recommendations and stopping

The [Run Your Benchmark guide](docs/getting-started/your-benchmark.md) walks through
loading your examples, choosing settings, displaying recommendations, stopping,
and saving results. For a complete terminal workflow, run
[`benchmark_runner.py`](examples/selection/benchmark_runner.py) with your JSONL
file. Add `--objective-mode multi` for the quality–cost view. The runner opens
the window automatically in a supported local interactive session. Use
`--no-live-plot` for terminal output only or `--live-plot` to request the window.

Both random methods work in single and multi mode; `random` is the single-mode
alias for `random_configurations`. Every method accepts a fraction of evaluations
and lets the user stop while inspecting recommendations. Fractions count
configuration–question evaluations, not distinct questions across the run:

| Method | Fraction parameter | Optional search-dollar cap | Stopping advice |
|---|---|---|---|
| Gittins | `observation_budget_fraction` of all configuration–question pairs | `max_search_cost_usd` | Single mode reports `stop_recommended` |
| Random configurations | `observation_budget_fraction`, spent on whole configurations | — | User decides |
| Random questions | `observation_budget_fraction`, spent on shared question sweeps | — | User decides |
| UCB | `observation_budget_fraction` of all configuration–question pairs | `max_search_cost_usd` | User decides |
| Bayesian optimization | `sample_fraction` of complete configurations | `max_search_cost_usd` | User decides |

The default evaluation allowance for random, UCB, and Gittins is the full finite
grid; Bayesian optimization uses a fraction of `0.25` (at least two configurations when
available). Random baselines report spending but use evaluation counts and user
stopping, rather than a dollar cap.

Single-objective Gittins sets `stop_recommended=True` when its index rule favors
stopping. By default it continues evaluating until the user stops, a budget is
reached, or the dataset is complete. Set `stop_on_recommendation=True` to end the
run automatically on that advice. Its search-cost coefficient stays fixed in
either case.

Use `on_update` to display the latest recommendation and a shared event to let a
user stop the search:

```python
from threading import Event

selector = ModelSelector(
    agent=MyAgent, models=models, eval_fn=eval_fn, dataset=dataset,
    objective_mode="single",
)
stop = Event()  # a UI Stop button or another thread can call stop.set()

def show_progress(snapshot):
    print(snapshot.total_evaluations, snapshot.selection_cost,
          snapshot.get_best_combo())
    if snapshot.stop_recommended and not snapshot.is_final:
        print("Gittins recommends stopping; you can stop now or keep evaluating.")

results = selector.select_best(on_update=show_progress, stop_event=stop)
```

`selector.request_stop()` also requests a stop, and returning `False` from
`on_update` has the same effect. `selector.latest_results` provides the latest
snapshot. Stopping lets the currently scheduled batch finish and returns a final
snapshot with `is_final=True` and `stop_reason="user_stopped"`. Gittins needs its
warm start before recommending; random baselines recommend only from completed
configurations or shared-question sweeps. Updates can therefore contain observed
results without an eligible recommendation. See the
[live selection guide](https://agentoptimizer.github.io/agentopt/api/selectors/#live-recommendations-and-user-stopping)
for update timing and stopping limits. Stopping returns the observations collected
so far; there is no pause/resume API for restoring search state. A new run can
reuse cached responses, but starts selection again.

## How It Works

Everything in AgentOpt builds on a single primitive: **intercept every outbound LLM HTTP call.** Selection, routing, tracking, and caching all hang off that one seam.

### One primitive, two interception sites

| Agent shape | Where we intercept | What we patch |
|---|---|---|
| In-process Python (LangChain, OpenAI SDK, …) | The HTTP library, before encryption | `httpx.Client.send` |
| Subprocess / CLI / Docker (Gemini CLI, Claude Code, Terminal Bench, …) | The network, via a local mitmproxy on a per-session port | `subprocess.Popen.__init__` (to inject `HTTPS_PROXY` + CA bundle) |

```
in-process:                                subprocess:

  agent.run(input)                           agent.run(input)
   └── SDK (langchain/openai/…)               └── subprocess.run([...])  ← Popen patch
       └── httpx.Client.send()  ← patched          └── child process inherits HTTPS_PROXY
           └── LLM API                                └── mitmproxy on session port
                                                          ├── TLS-terminates with our CA
                                                          └── forwards to LLM API
```

The mitmproxy CA is generated once and merged with `certifi`'s system CAs into a bundle at `~/.mitmproxy/agentopt-bundle.pem`; the subprocess patch sets `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` / `NODE_EXTRA_CA_CERTS` so the child trusts both. **No agent code changes either way** — the patches install when `LLMTracker.start()` (or the `with LLMTracker:` context) is entered, and uninstall on exit (refcounted so concurrent trackers don't interfere).

### Three capabilities on top of the seam

| | What runs at the intercept | What it produces |
|---|---|---|
| **Tracking** | Record provider, model, tokens, latency, cache hit/miss | A `CallRecord` per LLM call |
| **Caching** | Hash request body → look up SQLite/in-memory cache → short-circuit on hit | Replays of cached responses, with original latency preserved |
| **Routing** | Run the active `Router.route(ctx)` to swap `body["model"]` before forwarding | Per-call model overrides |

Model recommendation uses the same primitive: for each configuration, `ModelSelector` instantiates `MyAgent(combo)`, runs `run()` on benchmark examples inside a tracking session, and collects scores, latency, and cost. Single-objective mode recommends one configuration; multi-objective mode returns a quality–cost recommendation set. The default Gittins algorithm allocates additional evaluations using their expected information value and cost; budget limits can stop the search before every configuration has been fully evaluated.

### Two backends, one API

Where does the mitmproxy state (cache, records, masters) live? You choose at runtime by setting one env var.

| Mode | Selected when | Proxy state lives in | Multi-language / multi-process clients |
|---|---|---|---|
| **Local** | `AGENTOPT_GATEWAY_URL` unset | The Python process running `LLMTracker` | Subprocess agents only |
| **Daemon** | `AGENTOPT_GATEWAY_URL=http://host:port` set | The `agentopt serve` process | First-class — any client that respects `HTTPS_PROXY` |

The user-facing API is byte-identical: `ModelSelector(...).select_best()`, `tracker.track()`, `tracker.get_records()`. In daemon mode the in-process httpx patch forwards through the daemon's per-session port instead of recording locally, and subprocess agents get the daemon's port injected into `HTTPS_PROXY` — the daemon does the cache + record on both paths.

### What this buys you

- **Framework-agnostic.** Anything that ships an LLM call over the wire works — no plugin per framework, no adapter per provider.
- **Subprocess agents are first-class.** Claude Code, Gemini CLI, Terminal Bench, Docker-bound agents — all intercepted with no env-var plumbing in the agent's `run()`.
- **Caching saves real money during iteration.** Identical request bodies are deduplicated across runs.
- **State outlives a single experiment** (daemon mode). Cache, providers, and (optionally) a default routing policy survive across runs and clients.
- **Model recommendation and routing compose.** Use benchmark recommendations to choose an initial model assignment for your agent, then use a routing policy to adapt model choices per call.

For the full architecture — `_active_session_var` ContextVar attribution, per-session masters, CA bundle plumbing, daemon control plane — see [docs/api/proxy.md](docs/api/proxy.md).

## Results API

The example below applies to single-objective results with an eligible winner.
Multi-objective results have no unique best configuration: use
`get_recommendations()` and `choose(...)` as above; `get_best_combo()` returns `None`.


```python
results = selector.select_best()

results.print_summary()               # formatted table
best = results.get_best()             # recommended ModelResult in single mode
combo = results.get_best_combo()      # {"planner": "gpt-4o", "solver": "gpt-4o-mini"}
results.to_csv("results.csv")         # export all results
results.export_config("config.yaml")  # export best combo as YAML
```

For multi-objective results, inspect `results.get_recommendations()` or use the
per-question budget example in [Quick Start](#quick-start). In the live desktop
view, **Finish** or closing the window requests a stop after in-flight work.
The Python-created window exports the result JSON and frontier PNG under
`.agentopt_cache/exports/`. Gittins saves progress separately in a SQLite
checkpoint for resumable runs. Repeat the same configuration from the same
working directory to continue. See [checkpoint settings](docs/getting-started/your-benchmark.md#continue-after-closing-the-window).

## Advanced Usage

**Custom model pricing** — define pricing for self-hosted or custom models:

```python
selector = ModelSelector(
    ...,
    model_prices={
        "my-custom-model": {"input_price": 2.50, "output_price": 10.00},
    },
)
```

**Custom cache directory** — LLM response caching is enabled by default (`.agentopt_cache/`). To customize:

```python
from agentopt import LLMTracker

tracker = LLMTracker(cache_dir="./my_cache")
selector = ModelSelector(..., tracker=tracker)
results = selector.select_best()  # cache flushed automatically
```

**Using prebuilt LLM instances** — pass framework-specific LLM objects instead of model name strings:

```python
from langchain_openai import ChatOpenAI

selector = ModelSelector(
    agent=MyAgent,
    models={
        "planner": [ChatOpenAI(model="gpt-4o"), ChatOpenAI(model="gpt-4o-mini")],
        "solver":  [ChatOpenAI(model="gpt-4o"), ChatOpenAI(model="gpt-4o-mini")],
    },
    eval_fn=eval_fn,
    dataset=dataset,
)
```

## Documentation

Full documentation at **[agentoptimizer.github.io/agentopt](https://agentoptimizer.github.io/agentopt/)** — including the [Selectors](https://agentoptimizer.github.io/agentopt/api/selectors/), [Router](https://agentoptimizer.github.io/agentopt/api/router/), [Tracker](https://agentoptimizer.github.io/agentopt/api/tracker/), and [Results](https://agentoptimizer.github.io/agentopt/api/results/) API references, plus guides on [how it works](https://agentoptimizer.github.io/agentopt/concepts/how-it-works/) and [response caching](https://agentoptimizer.github.io/agentopt/concepts/caching/).

## License

Apache 2.0
