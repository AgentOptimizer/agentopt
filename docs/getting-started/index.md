---
title: Getting Started
hide:
  - navigation
  - toc
  - footer
---

<div class="ao-start" markdown>

# Getting started

Use your benchmark to find the best model combination for your agent’s quality and cost targets.

<div class="ao-tabs" role="group" aria-label="Setup method">
<button type="button" data-route="agent" aria-pressed="true">Coding agent</button>
<button type="button" data-route="python" aria-pressed="false">Python</button>
<button type="button" data-route="cli" aria-pressed="false">CLI</button>
</div>

<div class="ao-setup" markdown="block">
<div class="ao-flow" markdown="block">
<section id="agent" class="ao-route">
<ol class="ao-steps">
<li>
<h2>Paste one prompt</h2>
<p>Open your project in Codex, Claude Code or Cursor and paste this into the chat. Your agent checks what’s already in the project and asks for anything missing.</p>
--8<-- "agent-prompt.html"
<details class="ao-behind">
<summary>What will my agent do?</summary>
<p>Your agent reads the <a data-guide href="../start.md">start.md</a> and <a href="../SKILL.md">SKILL.md</a>, then maps each model call to a role and identifies your current configuration. This first step is read-only and needs no model API key.</p>
<p>If the link is out of reach, attach both files in the project chat. For a local preview, use an agent on this computer.</p>
</details>
</li>
<li>
<h2>Confirm what to compare</h2>
<p>Point your agent to your benchmark and scoring function if it can’t find them. Confirm the candidate models for each role and how much to spend on the search.</p>
<div class="ao-plan">
<div class="ao-plan-title">Example search plan <span>4 combinations</span></div>
<dl>
<div><dt>Planner</dt><dd>gpt-4o-mini · gpt-4.1-nano</dd></div>
<div><dt>Solver</dt><dd>gpt-4o-mini · gpt-4.1-nano</dd></div>
<div><dt>Benchmark</dt><dd>eval.jsonl</dd></div>
<div><dt>Scoring function</dt><dd>metrics.py · eval_fn</dd></div>
<div><dt>Search budget</dt><dd>$1.00 soft limit</dd></div>
</dl>
</div>
<p class="ao-note">These are example settings. Review which providers may receive your inputs before approving a run.</p>
</li>
<li>
<h2>Choose a model for each role</h2>
<p>After approval, AgentOpt evaluates combinations on your benchmark. Compare the results with your current setup, then pick the highest score within your budget or the lowest cost that meets your quality target.</p>
<p class="ao-ask">Try asking your agent</p>
<blockquote>Which setup costs the least while keeping accuracy within two percentage points of my current setup?</blockquote>
<p>Review the recommended models and measured latency before changing your configuration. Your agent leaves the deployed workflow unchanged.</p>
<details class="ao-behind">
<summary>See a recorded HotpotQA comparison</summary>
<p>Both configurations use gpt-oss-120b as the solver on the same 200 questions. The planner changes.</p>
<div class="ao-example-pair">
<div><strong>Qwen3 32B</strong><span>Mean answer score <b>0.7004</b></span><span>Cost per 1,000 queries <b>$0.63044</b></span><span>Mean latency <b>2.6617 s</b></span></div>
<div><strong>Qwen3 Next 80B A3B</strong><span>Mean answer score <b>0.7183</b></span><span>Cost per 1,000 queries <b>$0.63943</b></span><span>Mean latency <b>3.0710 s</b></span></div>
</div>
<p><a href="../benchmark-results/frontiers/">Compare all 100 configurations in Pareto Explorer</a></p>
</details>
</li>
</ol>
</section>
<section id="python" class="ao-route" markdown>

## Add AgentOpt to your workflow

Use Python 3.12 or later. Install the package and the provider SDK in your project environment.

```bash
python -m pip install agentopt-py openai
```

Use [Quick Start steps 1–3](quickstart.md#step-1-define-your-agent) to define `MyAgent`, `dataset` and `eval_fn`. **Replace step 4** with the code below so you start just one search. It makes paid provider calls, keeps results local and sets a soft $1 evaluation limit. Calls already scheduled can take spending over that limit.

```python
from agentopt import ModelSelector

selector = ModelSelector(
    agent=MyAgent,
    models={
        "planner": ["gpt-4o-mini", "gpt-4.1-nano"],
        "solver": ["gpt-4o-mini", "gpt-4.1-nano"],
    },
    dataset=dataset,
    eval_fn=eval_fn,
    objective_mode="multi",
    max_search_cost_usd=1.0,
    upload=False,
)
results = selector.select_best(show_ui=False)
for option in results.get_recommendations():
    print(option.combo)
```

[View the results API](../api/results.md) · [Compare selection methods](../concepts/algorithms.md)

</section>
<section id="cli" class="ao-route" markdown>

## Run the sample from a terminal

Use Python 3.12+ in an isolated environment. From a fresh directory, install the repository checkout and inspect the command options.

```bash
git clone https://github.com/AgentOptimizer/agentopt.git
cd agentopt
python -m pip install -e . openai
agentopt-benchmark --help
```

Set `OPENAI_API_KEY` in your environment. Replace the models with ones your account supports. The next command makes paid calls and keeps results local.

```bash
agentopt-benchmark --dataset examples/selection/benchmark_sample.jsonl --models gpt-4o-mini gpt-4.1-nano --output results.json --no-upload
```

This single-role example checks the setup with exact-match scoring. [Prepare your own JSONL dataset](your-benchmark.md#prepare-examples-and-a-scorer) or use Python for multiple roles.

</section>
</div>
<aside class="ao-check" markdown>

### What you provide

Files already in your project can stay where they are. A path or function name is enough.

- **Workflow** — where your agent runs and which models it uses today.
- **Candidates** — models you can access for each role.
- **Benchmark** — task inputs paired with expected outputs.
- **Scorer** — your function that grades each output against its reference.

[See the dataset and scorer format](your-benchmark.md#prepare-examples-and-a-scorer)

### Before the run

Use Python 3.12+ and configure model access locally. Confirm the selection goal and search budget. Keep API keys out of chat.

### Two different budgets

**Evaluation** pays for the search. Calls already in progress can take the total above the soft limit.

**Deployment** is what you’re willing to spend when serving queries. The API uses USD per question. Explorer shows USD per 1,000 queries.

### Data sharing

These examples keep results and traces local. Your chosen model providers still receive inference requests.

### Just exploring?

[Try the recorded benchmarks](../benchmark-results/frontiers.md) without an API key.

</aside>
</div>

## Setup and sharing

<details markdown>
<summary>What if I don’t have a benchmark or scorer?</summary>

You can still paste the prompt to identify your workflow and model roles. The run waits for your [labeled examples and scoring function](your-benchmark.md#prepare-examples-and-a-scorer). This flow does not generate either one.

For short answers you can explicitly choose AgentOpt’s built-in exact match. It ignores case and surrounding whitespace. To explore without your own data or API key, [compare recorded runs in Pareto Explorer](../benchmark-results/frontiers.md).

</details>

<details markdown>
<summary>Where do my results and traces go?</summary>

Use `upload=False` or `--no-upload` to keep AgentOpt results and traces local. Your selected providers still receive inference requests. Numerical results and private text are separate sharing choices. [Review what gets shared](../submission-format.md#two-consent-options)

</details>

<details markdown>
<summary>How can I stop or resume a search?</summary>

Gittins supports checkpoints. Resume with the same configuration and checkpoint path. [Read the continuation guide](your-benchmark.md#continue-after-closing-the-window)

</details>

## Full guides

[Installation](installation.md) · [Python Quick Start](quickstart.md) · [Run your benchmark](your-benchmark.md) · [OpenAI SDK](../examples/openai.md) · [LangChain](../examples/langchain.md) · [CrewAI](../examples/crewai.md) · [LlamaIndex](../examples/llamaindex.md)

</div>
