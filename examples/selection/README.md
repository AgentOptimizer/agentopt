# Selection examples

`ModelSelector` evaluates candidate model assignments for a multi-step agent against your dataset. Single-objective mode recommends one configuration; multi-objective mode returns estimated quality–cost trade-offs. The same script runs with either backend:

- [`local/`](local/) — default; in-process mitmproxy per session.
- [`daemon/`](daemon/) — set `AGENTOPT_GATEWAY_URL` and let a shared `agentopt serve` process do the work.

## Replay ALE-CLI locally

**Full desktop demo.** With your AgentOpt Python environment active, run these
commands from the repository root. This uses the code in this checkout and skips
the picker. Keep the `agentopt-research` checkout beside this one, or append
`--data-dir "/path/to/agentopt-research/data/finding_the_right_fit/ale_cli"`.

```bash
cd src
python -m agentopt.harness_replay
```

All 22 measured pairs run on 99 tasks. Pause to inspect a recommendation,
continue, or finish early. A complete replay has 2,178 cells. For a headless
check, append `--no-window` to the same command.

![Paused ALE-CLI replay with a selected model and harness](../../docs/assets/ale-cli-replay.png)

The default data location is a sibling `agentopt-research/data/finding_the_right_fit/ale_cli`
directory containing the [six ALE-CLI files](https://github.com/AgentOptimizer/agentopt-research/tree/b0b4bb2/data/finding_the_right_fit/ale_cli).
The matrices come from [Finding the Right Fit](https://huggingface.co/datasets/yixuanli97/finding-the-right-fit)
under the release's research and evaluation terms. No network requests, API keys,
image downloads or uploads are needed for replay.

For the optional Tk picker, run `python -m agentopt.harness_replay --pick`.
It starts with all 22 pairs selected and a 30% cell limit. Use **Clear** and
**Add pair** to build a shortlist. Each model lists only harnesses in `configs.json`.
**Start replay** runs two-objective CC-Gittins, sampling four tasks per pair first.
Coverage counts configuration–task cells. A 30% cell limit can represent a
different fraction of historical spend. The chart shows estimated deployment
USD per task. Historical spend sums the recorded model costs of sampled tasks.
Scores, prices and agent time are read together. The first release expects complete
ALE-CLI matrices and keeps time for inspection outside the two search objectives.

Use **Pause** and **Continue** during search. **Finish** saves the current results.
Run with `--pick`, choose **Resume…** and select a `checkpoint.json` from
`~/.agentopt/replays/ale-cli/<run>/`. Keep or raise the limit. Replay reconstructs
the saved order against the same source files before sampling more tasks. Each run
has its own checkpoint, `results.json` and `frontier.png`.

Each measured row is one SDK `ModelHarnessPair`. The replay displays Model
and Harness separately. In `results.json`, read `combo["pair"]` for the model
and `harnesses["pair"]` for the harness in both results and recommendations.
The optional `harness_versions` and `harness_config_ids` maps use the same key.
Existing two-field ALE-CLI checkpoints and compact update histories remain
readable. If multiple variants match `--pair`, use `--pick` to select one.

For live evaluation, use the [SDK harness guide](../../docs/getting-started/model-harness.md).
The replay reads recorded measurements only. Keep live checkpoints and
provider receipts separate from replay files.

```bash
python -m agentopt.harness_replay --pair "Kimi K3" PI --pair "Kimi K3" openJiuwen
python -m agentopt.harness_replay --data-dir /path/to/ale_cli --coverage 100 --no-window
python -m agentopt.harness_replay --resume /path/to/checkpoint.json --coverage 100
```

## Run your own benchmark

[`benchmark_runner.py`](benchmark_runner.py) loads a JSONL file of `input` and
`expected` records, prints current recommendations as work completes, and saves
results after a cooperative Ctrl+C stop. From the repository root:

```bash
python -m pip install -e . openai
python examples/selection/benchmark_runner.py \
  --dataset examples/selection/benchmark_sample.jsonl \
  --models gpt-4o-mini gpt-4.1-nano \
  --output results.json
```

| For this run | Append to the command |
| --- | --- |
| Show the frontier in the Explorer using metrics only | `--confirm-sharing --share-numerical-results --no-share-text` |
| Also share questions, model inputs and outputs, workflow records and final answers privately | `--confirm-sharing --share-numerical-results --share-text` |
| Evaluate and save results locally | `--no-upload` |

A terminal asks for both choices on first use. CI needs explicit options or choices previously saved for this receiver. Metrics alone are sufficient for the Explorer. Local evaluation still saves results, traces and enabled checkpoints.

Set `OPENAI_API_KEY` first and use models available to your account; this makes
real API calls. The sample is a format illustration, not evidence of model
quality. Use `--help` to see the options, or add `--objective-mode multi` for
accuracy/cost alternatives. A stop lets scheduled work finish before saving.

Gittins automatically saves successful cells to `results.json.checkpoint.sqlite3`
(or `--checkpoint PATH`). Run the same command again to continue: saved cells
are restored without invoking the agent or scorer, and spend includes both the
previous run and new work. Closing the plot or clicking Finish keeps this file.
Keep the dataset, models, seed and algorithm settings unchanged. A different
setup is rejected before evaluation; use a new output/checkpoint path for a new
experiment. `--no-checkpoint` disables saving and reuse. The `.lock` sidecar
prevents two processes from using one checkpoint simultaneously; it is released
when the process exits, including after a crash.

An in-flight request whose result has not been saved may need to run again.
The JSON report and PNG are exports, not restart files. Other algorithms do not
yet support search continuation.

The Python Gittins selector also checkpoints automatically. To choose a custom path and workflow version, pass `checkpoint_path="run.sqlite3"` and
`checkpoint_id="my-workflow-and-scorer-v1"` to `ModelSelector(method="gittins", ...)`.
Increment the ID when prompts, tools, evaluator logic or provider configuration
change. Dataset entries and model specifications must be JSON-serializable.
Both single- and multi-objective Gittins support continuation.

The [user guide](../../docs/getting-started/your-benchmark.md) explains the dataset
and scorer contract, custom agents, evaluation fractions, dollar limits, live
callbacks, and [contributing an example](../../docs/getting-started/your-benchmark.md#contribute-a-benchmark-example).

## What's in `local/`

| File | What it shows |
|---|---|
| [`custom_agent.py`](local/custom_agent.py) | Plain Python + OpenAI SDK — the canonical starter. |
| [`advanced_algorithms.py`](local/advanced_algorithms.py) | Adaptive selection methods, including Gittins single and multi-objective modes. |
| [`openai_sdk.py`](local/openai_sdk.py) | OpenAI Agents SDK. |
| [`langchain.py`](local/langchain.py), [`langgraph.py`](local/langgraph.py) | LangChain / LangGraph. |
| [`llamaindex.py`](local/llamaindex.py) | LlamaIndex. |
| [`crewai_workflow.py`](local/crewai_workflow.py) | CrewAI. |
| [`ag2_workflow.py`](local/ag2_workflow.py) | AG2 1.x planner and solver. Install `pip install "ag2[openai]>=1,<2" agentopt-py`. |
| [`gemini_cli.py`](local/gemini_cli.py) | Subprocess agent (`gemini` CLI) — `HTTPS_PROXY` is set for you. |
| [`openharness.py`](local/openharness.py) | OpenHarness subprocess. |
| [`terminal_bench.py`](local/terminal_bench.py) | Terminal Bench subprocess. |
| [`openclaw.py`](local/openclaw.py) | OpenClaw (uses the shared `OpenClawAgent` adapter at [`../shared/openclaw_agent.py`](../shared/openclaw_agent.py)). |

## Selection modes

Install `agentopt-py` and the example's OpenAI/python-dotenv dependencies,
then provide `OPENAI_API_KEY`. These examples make real model calls:

```bash
python examples/selection/local/advanced_algorithms.py --method gittins --objective-mode single --max-search-cost-usd 1.0
python examples/selection/local/advanced_algorithms.py --method gittins --objective-mode multi --max-search-cost-usd 1.0
```

Single mode defaults to Gittins (`auto`) and also supports
`random_configurations`, `random_questions`, `ucb`, and `bayesian`.
`random` is an alias for single-objective `random_configurations`.
Multi mode supports `auto`/`gittins`, `random_configurations`, and `random_questions`.
The random-question baseline evaluates shared random questions on every configuration.

Single mode prints one best combination. Multi mode prints the terminal
recommendation set and a deployment choice under a $0.01/question cost limit.
The search cap counts new token charges including warm start; predictions
can underestimate the next batch's charge, so actual spend may overshoot.

## What's in `daemon/`

| File | What it shows |
|---|---|
| [`basic.py`](daemon/basic.py) | The exact same selector script, run against `agentopt serve` instead of an in-process proxy. The only difference is one env var. |
