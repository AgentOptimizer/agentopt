# Examples

Model recommendation examples cover local and daemon backends. Routing examples are under development.

| | Local backend (in-process proxy) | Daemon backend (`agentopt serve`) |
|---|---|---|
| **Model recommendation** | [`selection/local/`](selection/local/) | [`selection/daemon/`](selection/daemon/) |
| **Routing (under development)** | [`routing/local/`](routing/local/) | [`routing/daemon/`](routing/daemon/) |

The user-facing API is identical between local and daemon mode — setting `AGENTOPT_GATEWAY_URL` is the entire switch. See [`docs/api/router.md`](../docs/api/router.md) and [`docs/api/proxy.md`](../docs/api/proxy.md).

[`shared/`](shared/) holds adapters reused by more than one example (e.g. the `OpenClawAgent` wrapper used by both selection and routing).

## Selection vs. routing — when to use which

- **Model recommendation** evaluates candidate model assignments for your workflow's roles against a benchmark before deployment. `ModelSelector` returns one recommendation in single-objective mode or a quality–cost recommendation set in multi-objective mode.
- **Routing (under development)** explores choosing a model **per individual LLM call** at request time, based on prompt content, session history, or a policy. See the [development notes and limitations](routing/README.md).

The routing interfaces and examples are for development and experimentation; routing is not currently a supported user workflow.

## Prerequisites

Most examples need:

```bash
pip install "agentopt-py[examples]"
export OPENAI_API_KEY=...   # or the relevant provider key
```

Daemon-mode examples need a daemon running in a separate terminal:

```bash
agentopt serve                            # default port 9000
# in another shell:
export AGENTOPT_GATEWAY_URL=http://127.0.0.1:9000
```
