# Data sharing

You can run a full model comparison without uploading results to AgentOpt. The coding agent asks for both choices in chat. The Python and CLI examples start with uploads off.

## Keep this run local

| How you run | What to set |
| --- | --- |
| Python | Pass `upload=False` to `ModelSelector(...)`. |
| Command line | Add `--no-upload` to `agentopt-benchmark`. |

Your model providers still receive inference requests. AgentOpt saves results and traces on your machine. Traces can include prompts, model responses, tool outputs and errors. Review them before sharing files.

## What can I share?

You control two independent choices. You can enable either, both or neither.

**Numerical results** can appear in the public [Pareto Explorer](benchmark-results/frontiers.md). They include model assignments, scores, latency, costs, token counts and question identifiers. Check the benchmark name and identifiers for sensitive information.

**Questions and responses** go to the configured receiver privately. They can include questions, reference answers, model inputs and outputs, workflow events, final answers and failure details. This text stays out of the public Explorer.

## Get a public result link

For a plottable run on the team receiver, approve numerical sharing in chat. To do this from the [CLI sample](getting-started/index.md#cli), replace `--no-upload` with `--confirm-sharing --share-numerical-results --no-share-text`. In [Python](getting-started/quickstart.md), import `SharingOptions` from `agentopt` and replace `upload=False` with `upload=True, sharing=SharingOptions(numerical_results=True, questions_and_responses=False)`.

## Check delivery

The current source checkout prints a link for eligible runs and a command with your submission ID. Python also returns `result.explorer_url` and `result.submission_id`. Run it on the same machine and user account. Older releases may lack this command.

```bash
agentopt upload-status <submission_id> --wait
```

The command waits up to ten seconds. **Queued** or **retrying** means delivery is pending. **Stored** confirms a matching receipt. The public chart can take longer to appear. **Rejected** means the receiver refused the upload. **Unknown** means no local record is available. Keep your files and check again without repeating the evaluation.

The public Explorer needs numerical results and known costs. Private-only submissions have no public link. A custom receiver may use its own viewer. For a local test, start the receiver with `--explorer-site` to serve the chart. A resumed checkpoint can replace an older chart.

## How do I change my choice?

By default the SDK and CLI use the team receiver. On the first interactive run with sharing enabled and no saved preferences, answer both prompts. Answer `n` twice to decline both. AgentOpt remembers the choices for that receiver. Use `--review-sharing` in a terminal to change them.

Without a terminal, supply explicit choices or use saved preferences. Otherwise the SDK raises `SharingChoiceRequired` before evaluation. The local settings above skip the prompts and prevent this run from starting uploads.

Changing a preference does not recall previously shared data or cancel queued deliveries. [See consent flags and delivery behavior](submission-format.md#two-consent-options).

## Technical reference

[Submission format](submission-format.md) · [Storage and visibility](submission-format.md#private-storage-and-the-public-explorer) · [Validation](submission-format.md#validation)
