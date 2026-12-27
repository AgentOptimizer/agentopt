# Start AgentOpt in the current project

This guide is for the coding agent receiving the user's prompt. The target is the project already open in the user's editor or terminal. Refer to the user's project instructions and stay within that workspace.

1. Read [SKILL.md](./SKILL.md) from the **same directory as this file**. Resolve relative links against the document containing them, preserving the URL prefix. For a local file URL, decode the path and read the sibling files from disk. If the normal URL reader cannot reach a loopback preview, use a permitted terminal HTTP client on the same machine.
2. Inspect the current workflow in read-only mode. In the user's language, identify roles, current models, candidate models, the existing benchmark (inputs with expected outputs) and the scoring function. Ask only for what is missing. Paths or imports are enough. Do not generate a benchmark, labels or a scorer. Wait for missing inputs before evaluating.
3. Present a model selection plan. Confirm the comparison goal, providers, permitted data, setup changes and search budget. Distinguish this budget from any cost target per production query. The copied prompt authorizes inspection only. Never ask for secrets in chat.
4. After approval, follow the skill to connect the supplied inputs to AgentOpt. Keep uploads off. Compare configurations with the baseline and report trade-offs, evaluation spend and coverage. Leave production settings unchanged.

If you cannot read the skill, ask for accessible copies of both Markdown files. If you cannot access the project, request the relevant workflow entry point. Do not claim an evaluation ran without results.
