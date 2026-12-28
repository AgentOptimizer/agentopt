# Installation

## Quick Install

The [Python Quick Start](quickstart.md) uses the OpenAI SDK with the published package. In your project environment, run `python -m pip install "agentopt-py==0.2.0" openai`. Set `OPENAI_API_KEY` locally. For another provider, install its own SDK alongside the base package below.

The source checkout also supports [optional three-objective Gittins search](../api/selectors.md#latency-support). Check the installed API before using that option.

=== "pip"

    ```bash
    pip install agentopt-py
    ```

=== "uv"

    ```bash
    uv add agentopt-py
    ```

Gittins, UCB, and random selection are included in the standard installation.
SciPy is installed automatically for Gittins’ normal-distribution calculations
and numerical root finding. The standard installation also includes Matplotlib for the live Pareto chart.

## Optional Dependencies

=== "Bayesian Optimization"

    Requires PyTorch and BoTorch:

    ```bash
    pip install "agentopt-py[bayesian]"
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
- **LLM API key** (e.g., `OPENAI_API_KEY` set in your environment)

!!! tip "No framework dependency"
    AgentOpt uses `httpx`, `pydantic`, `aiohttp`, `mitmproxy`, NumPy, SciPy, and Matplotlib. It works alongside whatever LLM framework you already use — no need to install framework-specific adapters.
