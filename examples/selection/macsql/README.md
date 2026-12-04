# Reference-style MAC-SQL workflow

This example runs a three-role, read-only SQLite Text-to-SQL workflow on BIRD
Mini-Dev questions. It follows the role boundaries in
[MAC-SQL](https://github.com/wbbeyourself/MAC-SQL): Selector chooses relevant
schema, Decomposer builds progressively broader subquestions and SQL, and
Refiner repairs a query when execution reports an error or no usable result.
The prompts, schema rendering, and local model adapter are adaptations for
AgentOpt; this is not a byte-for-byte reproduction of the authors' code or a
reproduction of their published scores.

## Roles and context

The agent accepts exactly three model bindings: `selector`, `decomposer`,
and `refiner`. Each role gets the current question and evidence plus a bounded
schema view. The complete enriched schema goes straight to Decomposer when it
fits the input budget. Otherwise Selector returns table and column decisions;
the workflow validates names and retains primary and relevant foreign keys.
Invalid selection falls back to the complete schema. Context compaction first
drops optional examples and descriptions while preserving identifiers. If the
remaining required input still does not fit, the workflow fails explicitly.

Decomposer may produce several fenced SQL blocks. The last block is the final
answer; intermediate blocks are reasoning artifacts and are not executed.
The final SQL is compiled and executed with read-only SQLite tools. Refiner is
called on an execution error, an empty preview, or a preview containing NULL,
for at most three repairs. An executable nonempty result is returned without a
mandatory semantic review. Execution success therefore does not imply that
the SQL answers the question.

Each invocation starts with fresh LangGraph state. Model calls and tool
feedback can be saved as JSONL events. The `Question` passed to the agent has
no reference SQL field; the reference is used only by the separate scorer.

## Local BIRD run

Use Python 3.12 or newer in an independent environment:

```powershell
python -m pip install -e ".[macsql,dev]"
python -m examples.selection.macsql.fetch_bird --data-dir D:/agentopt-data/bird
python -m examples.selection.macsql.metadata --output-dir D:/agentopt-data/bird-docs
python -m examples.selection.macsql.preflight_bird --data-dir D:/agentopt-data/bird --output-dir D:/agentopt-runs/bird-preflight --timeout 30
```

For one question, start a local Ollama server with an already downloaded GGUF
model and run:

```powershell
python -m examples.selection.macsql.run_local --data-dir D:/agentopt-data/bird --metadata D:/agentopt-data/bird-docs/column-metadata.json --output-dir D:/agentopt-runs/bird-q4 --question-id 4 --model qwen3:4b-instruct --context-window 16384 --input-budget 14000
```

`run_local` accepts only a loopback Ollama server, does not pull model weights,
and makes no cloud API requests. It sets thinking off and records local token
counts in `trace.jsonl`; `manifest.json` records inputs and inference
settings, and `result.json` records the final SQL, execution feedback, score,
and elapsed time. Use a new output directory outside the source checkout for
each run. Local inference time is measured, but provider API cost is zero.

The BIRD scorer compares complete result sets, ignoring order and duplicate
rows. SQL execution errors score zero. Gold query errors and configured
full-result limits fail evaluation instead of using a preview as the score.
The SQL tools enforce read-only access, bounded execution, strict identifier
checks, and truncated previews; they never run model-generated writes.

## HPC and AgentOpt interface

`hpc/cpu_pilot.sbatch` runs one question per CPU array task using an independent
node-local SQLite copy. `hpc/local_database.py` verifies and cleans each copy.
Prepare assets and a private environment outside the source tree, then set the
run root and source snapshot paths required by the script. Keep datasets,
databases, logs, traces, and plots outside the checkout.

`make_agent_class(config)` returns an agent class with the
`__init__(models)` / `run(input_data)` contract expected by AgentOpt's
`ModelSelector`. `WorkflowConfig` receives the SQLite tools and a callable
model adapter. The local Ollama runner evaluates one fixed model per role; an
online AgentOpt selection run still needs the user's candidate models, verified
provider adapter and prices, benchmark subset, and LiveParetoPlot runner.

Offline tests for the reference path:

```powershell
python -m pytest tests/test_macsql_reference_baseline.py tests/test_macsql_local.py tests/test_bird_preflight.py -q
```
