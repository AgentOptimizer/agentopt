# Installation

## Quick Install

The [Python Quick Start](quickstart.md) uses the OpenAI SDK with the published package. In your project environment, run `python -m pip install "agentopt-py==0.2.0" openai`. Set `OPENAI_API_KEY` locally. For another provider, install its own SDK alongside the base package below.

These examples use the PyPI release. [Latency support](../api/selectors.md#latency-support) differs in development builds.

=== "pip"

    ```bash
    pip install "agentopt-py==0.2.0"
    ```

=== "uv"

    ```bash
    uv add "agentopt-py==0.2.0"
    ```

Gittins, UCB, and random selection are included in the standard installation.
SciPy is installed automatically for Gittins’ normal-distribution calculations
and numerical root finding. The standard installation also includes Matplotlib for the live Pareto chart.

## Optional Dependencies

=== "Bayesian Optimization"

    Requires PyTorch and BoTorch:

    ```bash
    pip install "agentopt-py[bayesian]==0.2.0"
    ```

## Development Setup

```bash
git clone https://github.com/AgentOptimizer/agentopt.git
cd agentopt
uv sync --extra dev
uv run pytest
```

## Requirements

- **Python** >= 3.12
- **Provider credentials** when calling a provider that requires them. The [local harness example](model-harness.md#run-your-own-harness) runs without an API key.

!!! tip "No framework dependency"
    AgentOpt uses `httpx`, `pydantic`, `aiohttp`, `mitmproxy`, NumPy, SciPy, and Matplotlib. It works alongside whatever LLM framework you already use — no need to install framework-specific adapters.
