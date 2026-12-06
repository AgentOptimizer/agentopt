# Taking over benchmark submissions (#94)

The `auto-upload` branch takes a local AgentOpt evaluation through sharing confirmation, JSON export, HTTP validation and SQLite storage. It builds on Aavyan's `docs/submission-format` draft at `af7cad0`. The next milestone is to make a newly contributed numerical run appear in the existing Pareto explorer. The explorer currently reads a static benchmark file.

## Start here

If you received the Git bundle, clone it into a fresh directory:

```shell
git clone -b auto-upload agentopt-auto-upload.bundle agentopt-upload-work
cd agentopt-upload-work
git remote add upstream https://github.com/AgentOptimizer/agentopt.git
```

This checkout's `origin` points to the bundle. Use `upstream` to fetch changes from the project. Before integrating website changes, check them with `git fetch upstream main` and `git diff HEAD...upstream/main -- docs/benchmark-results docs/javascripts/frontiers.js`.

## Run one submission without a model API key

From the checkout in a Python 3.12+ virtual environment, run:

```shell
python -m pip install -e ".[dev]" jsonschema
agentopt serve-submissions
```

In a second terminal in the same checkout and environment, send the included numbers-only example. Use `curl.exe` on Windows PowerShell.

```shell
curl -i -H "Content-Type: application/json" --data-binary "@examples/submission/submission.numbers-only.example.json" http://127.0.0.1:8765/v1/submissions
```

A fresh database returns `201 stored`. Sending the same file again returns `200 already_stored`. The default database is `instance/submissions.sqlite3`. For an offline check of the real HotpotQA data, run:

```shell
python -m pytest -q tests/test_submission_format.py tests/test_sharing_preferences.py tests/test_submission_api.py tests/test_submission_sharing.py tests/test_benchmark_runner.py -k "hotpotqa_matrix_roundtrip or cli_sharing_writes_only_selected_sections or consent_and_persistence or remember_decline"
```

These tests cover both HotpotQA replays, all four combinations of answers to the two first-run sharing questions, and database readback. The full replay has 20,000 observed cells (100 configurations by 200 questions). The adaptive replay has 5,488 on the same axes.

## Where to make changes

| Area | Entry point |
| --- | --- |
| First-run prompt and saved choices | [sharing_preferences.py](src/agentopt/sharing_preferences.py) |
| Capture question, actual final answer and metrics | [base.py](src/agentopt/model_selection/base.py) |
| Runner export and automatic local delivery | [benchmark_runner.py](examples/selection/benchmark_runner.py), [submission_client.py](src/agentopt/submission_client.py) |
| JSON format, coverage and latency definitions | [format guide](docs/submission-format.md), [validator](src/agentopt/submission_format.py) |
| POST endpoint and the two SQLite tables | [submission_api.py](src/agentopt/submission_api.py) |
| Existing plots and their data source | [frontiers.md](docs/benchmark-results/frontiers.md), [frontiers.js](docs/javascripts/frontiers.js) |

## Suggested next tasks

1. **Expose one numerical run for the explorer.** Add a read endpoint or a generated public JSON feed from SQLite. Only include runs with numerical sharing enabled. Return the submission ID, benchmark, roles, per-configuration quality and cost per 1,000 queries, available latency and its definition, and coverage. Keep text-only runs and question/answer records out of this feed.
2. **Connect the existing explorer.** Agree on a sample response with the website contributor. Display contributed runs alongside the paper benchmarks. Keep the clickable role assignments. Label partial runs and show their observed/total cell counts. Decide with Qian whether to publish partial frontiers and whether their points represent observed means or algorithm estimates. Treat missing cells and unknown costs explicitly.
3. **Move beyond localhost.** Choose a shared persistent backend and an HTTPS endpoint, then configure the package and website to use it. Keep first-use consent scoped to the actual destination. Agree on who can submit, how private text is accessed or removed, and how the database is backed up. SQLite is sufficient for local integration; PostgreSQL is a deployment decision.

**First acceptance check:** submit the full HotpotQA replay, refresh the local website preview, and open a plotted point to see its model assignment. Submit the adaptive replay and verify its coverage reads 5,488 / 20,000. A text-only submission must leave the public numerical feed unchanged. The same flow against the shared endpoint is the release check.
