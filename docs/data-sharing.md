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

**Numerical results** can appear in the public [Pareto Explorer](benchmark-results/frontiers.md). They include model assignments, scores, latency, costs, token counts and question identifiers. The receiver also saves [available token breakdowns](submission-format.md#token-breakdowns-13) by question and model under the same numerical permission. These include cache, reasoning and audio counts. The public Explorer feed omits these details. Numerical sharing alone sends no raw requests or tool outputs. For [model and harness searches](submission-format.md#identify-a-harness-configuration-12), they can also include harness names, versions and configuration IDs. Check the benchmark name and identifiers for sensitive information.

**Questions and responses** go to the configured receiver privately. They can include questions, reference answers, model inputs and outputs, workflow events, final answers and failure details. This text stays out of the public Explorer.

The `question_text` and `response_text` functions select the question and final answer. Model transcripts and workflow events can still contain the original input or output. Keep text sharing off if those records contain sensitive material.

When a checkpoint resumes, completed evaluations and costs are reused without repeating model calls. Earlier text and traces can be shared again only when both runs enabled text sharing and used the same built-in text extraction policy. Older checkpoints without a policy marker restore metrics only.

With a custom text function, only newly evaluated cells and current failures contribute text. The checkpoint stores metrics for these cells and omits their text. If you share text alone and no text is available, AgentOpt skips the upload. Local logs and already queued submissions remain in place.

## Get a public result link

For a plottable run on the team receiver, approve numerical sharing in chat. To do this from the [CLI sample](getting-started/index.md#cli), replace `--no-upload` with `--confirm-sharing --share-numerical-results --no-share-text`. In [Python](getting-started/quickstart.md), import `SharingOptions` from `agentopt` and replace `upload=False` with `upload=True, sharing=SharingOptions(numerical_results=True, questions_and_responses=False)`.

## Find your result {#check-delivery}

AgentOpt 0.2.0 saves a sharing file and queues the upload. Your coding agent uses that file to link to your chart. For a manual run with public numerical sharing enabled on the team receiver:

1. Find the path printed for this run. Python prints `Local submission:` with a path under `~/.agentopt/submissions/`. The CLI prints `Saved local submission to` and normally writes `submission.json` beside the output.
2. Read the top-level `submission_id` locally. Keep the file private. It can also contain traces.
3. Open [Pareto Explorer](benchmark-results/frontiers.md) and select your benchmark under **Submitted runs**. For a direct link, replace any existing URL fragment with `#run-` followed by the full submission ID. For duplicate names, match the short ID in the list.

**Queued** means the upload is scheduled. A visible chart confirms the public result is available. If it is still pending or the feed is offline, use **Retry** on the same page. Keep your local files. You do not need another evaluation.

The public Explorer needs numerical results and known costs. Private-only submissions have no public link. A custom receiver may use its own viewer. A resumed checkpoint can replace an older chart.

## How do I change my choice?

By default the SDK and CLI use the team receiver. On the first interactive run with sharing enabled and no saved preferences, answer both prompts. Answer `n` twice to decline both. AgentOpt remembers the choices for that receiver. Use `--review-sharing` in a terminal to change them. Your review answers also apply to the current run, overriding any category flags supplied on that command.

Without a terminal, supply explicit choices or use saved preferences. Otherwise the SDK raises `SharingChoiceRequired` before evaluation. The local settings above skip the prompts and prevent this run from starting uploads.

Changing a preference does not recall previously shared data or cancel queued deliveries. [See consent flags and delivery behavior](submission-format.md#two-consent-options).

## Technical reference

[Submission format](submission-format.md) · [Storage and visibility](submission-format.md#private-storage-and-the-public-explorer) · [Validation](submission-format.md#validation)
