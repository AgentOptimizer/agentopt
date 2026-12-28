---
title: Getting Started
hide:
  - navigation
  - toc
  - footer
---

<div class="ao-start" markdown>

# Getting started

Find the best model combination for your workflow using your own benchmark.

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
<p>Paste this into Codex, Claude Code or Cursor with your project open. Your agent checks the project and waits for approval.</p>
--8<-- "agent-prompt.html"
<p class="ao-note">To run, you’ll need labeled examples, a scoring rule and an approved search budget.</p>
<details class="ao-behind">
<summary>What will my agent do?</summary>
<p>The first pass is read-only. Your agent follows <a data-guide href="../start.md">start.md</a> and <a href="../SKILL.md">SKILL.md</a> to locate model calls, your current setup and evaluation files. No provider key is needed for this check.</p>
<p>If your agent cannot reach the links, attach both files. Local preview links work only on this computer.</p>
</details>
</li>
<li id="evaluation-plan">
<h2>Review the evaluation plan</h2>
<p>Your agent suggests a benchmark name based on your task. Confirm or change it in the same reply as your models, budget and sharing choices.</p>
<div class="ao-plan">
<div class="ao-plan-title">Example search plan <span>4 combinations</span></div>
<dl>
<div class="ao-name-row"><dt>Benchmark name</dt><dd>Customer Support QA <span>Suggested</span></dd></div>
<div><dt>Dataset</dt><dd>eval.jsonl</dd></div>
<div><dt>Planner</dt><dd>gpt-4o-mini · gpt-4.1-nano</dd></div>
<div><dt>Solver</dt><dd>gpt-4o-mini · gpt-4.1-nano</dd></div>
<div><dt>Scoring function</dt><dd>metrics.py · eval_fn</dd></div>
<div><dt>Search budget</dt><dd>$1.00 soft limit</dd></div>
</dl>
</div>
<p class="ao-note">Check provider access, usage tracking and model prices. Calls already scheduled can exceed the soft limit.</p>
<div class="ao-sharing">
<h3>Two separate choices in chat</h3>
<p><strong>Publish numerical results</strong> to get a direct link to your public chart. Anyone can see the confirmed name, roles, models and aggregate metrics. Avoid confidential names.</p>
<p><strong>Share private traces</strong> to send questions, model responses, tool events and errors to the receiver. This is optional even for a public chart.</p>
<p class="ao-note">Leave both off to keep results local. AgentOpt automatically sends only what you approve. <a href="../data-sharing/">See all fields</a></p>
</div>
</li>
<li>
<h2>Open your results</h2>
<p>If you approved numerical sharing, your agent returns a link to this run in Pareto Explorer when it can be plotted. Open it to compare quality, cost and coverage. Your agent also reports the recommendation and local file paths in chat.</p>
<blockquote>Which setup costs the least while keeping accuracy within two percentage points of my current setup?</blockquote>
<p class="ao-note">Your agent leaves deployment settings unchanged.</p>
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

## Run the Python Quick Start

Use Python 3.12+ in your project environment. Install the package and the OpenAI SDK, then set `OPENAI_API_KEY` locally.

```bash
python -m pip install "agentopt-py==0.2.0" openai
```

The complete example runs a planner and a solver with two candidates each. It makes paid calls, keeps AgentOpt results local and sets a $1 evaluation soft limit. Scheduled work can exceed that limit.

[Open the complete Python example](quickstart.md){ .md-button .md-button--primary }

Already have an agent? [Connect your workflow](your-benchmark.md#connect-your-agent-and-display-live-results).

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

Set `OPENAI_API_KEY` locally. Use models your account supports. This paid sample checks a single role using exact match and the default single objective. It keeps results local and sets a $1 soft limit. Calls in flight can exceed it.

```bash
agentopt-benchmark --dataset examples/selection/benchmark_sample.jsonl --models gpt-4o-mini gpt-4.1-nano --max-search-cost-usd 1 --output results.json --no-upload --no-live-plot
```

[Prepare your own JSONL dataset](your-benchmark.md#prepare-examples-and-a-scorer) or use Python for multiple roles.

</section>
</div>
<aside class="ao-check" markdown>

### Before you run

Use Python 3.12+ and configure model access locally. Keep API keys out of chat.

- [Check the dataset and scoring format](your-benchmark.md#prepare-examples-and-a-scorer)
- [Check model prices](../api/selectors.md#custom-model-pricing)
- [Review sharing options](../data-sharing.md)

### Want an online chart?

Approve public numerical results in chat. AgentOpt delivers them automatically after evaluation. Private traces are optional.

[Check delivery](../data-sharing.md#check-delivery)

### No API key yet?

[Explore recorded results](../benchmark-results/frontiers.md) to compare model assignments without running a search.

</aside>
</div>

## Common questions

<details markdown>
<summary>What if I don’t have a benchmark or scorer?</summary>

You can start with the project check. Evaluation waits for your labeled examples and scoring rule. The agent won’t generate either. For short answers you can explicitly choose built-in exact match, which ignores case and surrounding whitespace.

</details>

<details markdown>
<summary>How much will it cost?</summary>

**Evaluation cost** pays for the search. It depends on model prices, token use and how many examples are evaluated. A soft budget can be exceeded or leave too little data to recommend a configuration.

**Deployment cost** estimates what you’d spend serving queries. Python uses USD per question. Pareto Explorer displays USD per 1,000 queries. [See a conversion example](../concepts/cost-and-latency.md).

</details>

<details markdown>
<summary>Where does my data go?</summary>

The coding agent asks before sharing. The Python and CLI samples keep uploads off. In all cases your providers receive inference requests and your machine keeps local traces. [Review data sharing](../data-sharing.md).

</details>

[Installation](installation.md) · [Run your benchmark](your-benchmark.md) · [Framework examples](../overview.md#framework-examples)

</div>
