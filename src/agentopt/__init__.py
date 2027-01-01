"""
agentopt — Framework-agnostic LLM model selection optimizer for agents.

Define an agent class with ``__init__(self, models)`` and
``run(self, input_data)``, then let a ModelSelector find the best
model combination.
"""

__version__ = "0.2.0"

from dataclasses import dataclass
from typing import Any, Literal, Optional, overload

from agentopt.proxy import CallRecord, LLMTracker, SessionInfo


@dataclass(frozen=True)
class SessionProxy:
    """Proxy connection details for the current tracking session.

    Returned by :func:`get_current_session_proxy`. Subprocess agents use
    these primitives to route LLM traffic through agentopt's tracking proxy.

    For tools that respect ``HTTPS_PROXY`` env vars, call :meth:`env_dict`
    for a ready-to-spread mapping. For tools like OpenClaw that ignore
    env vars and need config-file injection, read ``url`` and ``ca_pem``
    directly.
    """

    url: str
    port: int
    ca_pem: str
    ca_bundle_path: str

    def env_dict(self) -> dict:
        """Env-var-shaped form for ``HTTPS_PROXY``-respecting subprocesses.

        Spread into ``subprocess.run`` env::

            proxy = agentopt.get_current_session_proxy()
            env = {**os.environ, **(proxy.env_dict() if proxy else {})}
            subprocess.run(["gemini", "cli", ...], env=env)
        """
        from agentopt.proxy.interceptor import child_environment

        return child_environment(self.url, self.ca_bundle_path)


def get_current_session_proxy() -> Optional[SessionProxy]:
    """Return proxy details for the current tracking session, or ``None``.

    Each :meth:`LLMTracker.track` scope has its own mitmproxy port
    (via ContextVar), so this is safe for parallel evaluation. Returns
    ``None`` when no tracking session is active.
    """
    from agentopt.proxy.interceptor import _active_session_var, _session_env_for

    active = _active_session_var.get()
    if active is None:
        return None

    env = _session_env_for(active)
    ca_pem: str | None
    if active.ca_bundle_path is None:
        from agentopt.proxy._backend import _MITMPROXY_CA_CERT

        ca_pem = _MITMPROXY_CA_CERT.read_text(encoding="ascii").strip()
    else:
        # Inline trust settings need only this gateway's CA, not every
        # public root in the merged certificate bundle.
        ca_pem = active.session.proxy_ca_pem
        if not ca_pem:
            raise RuntimeError("The active gateway did not provide a proxy CA certificate")

    return SessionProxy(
        url=env["HTTPS_PROXY"],
        port=active.port,
        ca_pem=ca_pem,
        ca_bundle_path=env["SSL_CERT_FILE"],
    )


from .base_models import AgentFn, Dataset, EvalFn, ModelsConfig
from .routing import RandomRouter, Router
from .model_selection.base import SharingOptions
from .sharing_preferences import SharingChoiceRequired
from .workflow_trace import record_trace_event
from .submission_client import upload_submission
from .model_selection import (
    BaseModelSelector,
    DatapointResult,
    GittinsModelSelector,
    GittinsRecommendation,
    GittinsSelectionResults,
    MatrixUCBModelSelector,
    RandomSearchModelSelector,
    RandomSelectionResults,
    ModelResult,
    SelectionResults,
)

# Bayesian is optional (requires torch/botorch)
try:
    from .model_selection import BayesianOptimizationModelSelector
except ImportError:
    BayesianOptimizationModelSelector = None

_METHODS = {
    "auto": GittinsModelSelector,
    "gittins": GittinsModelSelector,
    "random": RandomSearchModelSelector,
    "ucb": MatrixUCBModelSelector,
    "matrix_ucb": MatrixUCBModelSelector,
    "bayesian": BayesianOptimizationModelSelector,
    "random_configurations": RandomSearchModelSelector,
    "random_questions": RandomSearchModelSelector,
}
_MODE_METHODS = {
    "single": ("auto", "gittins", "random", "random_configurations", "random_questions", "ucb", "matrix_ucb", "bayesian"),
    "multi": ("auto", "gittins", "random_configurations", "random_questions"),
}


@overload
def ModelSelector(
    agent: AgentFn | None = None, models: ModelsConfig | None = None, eval_fn: EvalFn | None = None,
    dataset: Dataset | None = None,
    method: Literal["auto", "gittins", "random", "random_questions", "random_configurations"] = "auto",
    *, objective_mode: str = "single", preflight: "Preflight | None" = None, submission_url: str | None = None,
    upload: bool = True, benchmark_name: str | None = None, **kwargs: Any,
) -> GittinsModelSelector: ...


@overload
def ModelSelector(
    agent: AgentFn | None = None, models: ModelsConfig | None = None, eval_fn: EvalFn | None = None,
    dataset: Dataset | None = None, method: str = "auto",
    *, objective_mode: str = "single", preflight: "Preflight | None" = None, submission_url: str | None = None,
    upload: bool = True, benchmark_name: str | None = None, **kwargs: Any,
) -> BaseModelSelector: ...


def ModelSelector(
    agent: AgentFn | None = None, models: ModelsConfig | None = None, eval_fn: EvalFn | None = None,
    dataset: Dataset | None = None, method: str = "auto",
    *, objective_mode: str = "single", preflight: "Preflight | None" = None, submission_url: str | None = None,
    upload: bool = True, benchmark_name: str | None = None, **kwargs: Any,
) -> BaseModelSelector:
    """Create a selector for a single score or an accuracy/cost frontier.

    For a single role, bind user harnesses with ``adapter_pair(model, harness)``
    and omit ``agent``. The selector runs local checks and dispatches each pair.
    An explicit Agent always owns execution, including multi-role workflows.

    ``auto`` uses Gittins in both objective modes. Both modes support
    ``random_configurations`` (complete random configurations) and
    ``random_questions`` (shared random questions across all configurations).
    Single mode also supports ``random`` as an alias for configurations,
    ``ucb``, and ``bayesian``.

    Gittins single uses ``cost_scaling_factor=1e-4`` to price search evaluations
    inside its stopping problem. The separate ``lambda_cost`` and
    ``lambda_latency`` parameters optionally penalize deployment cost and
    latency in a scalar score; they default to zero and require single mode.
    Algorithm-specific arguments are passed through to the selected class.
    """
    if objective_mode not in _MODE_METHODS:
        raise ValueError("objective_mode must be 'single' or 'multi'")
    supported = _MODE_METHODS[objective_mode]
    if method not in supported:
        raise ValueError(
            f"Method {method!r} does not support objective_mode={objective_mode!r}. "
            f"Choose from: {', '.join(supported)}"
        )
    cls = _METHODS[method]
    if cls is None:
        raise ImportError('Bayesian optimization requires `pip install "agentopt-py[bayesian]"`')
    if cls is GittinsModelSelector:
        kwargs["objective_mode"] = objective_mode
    elif cls is RandomSearchModelSelector:
        kwargs["objective_mode"] = objective_mode
        kwargs["sampling"] = "questions" if method == "random_questions" else "configurations"
    from .submission_client import https_endpoint
    if upload and submission_url is not None:
        submission_url = https_endpoint(submission_url)
    if agent is None and models is not None:
        from .preflight import _single_role_agent
        agent = _single_role_agent(models)
        if preflight is None:
            preflight = Preflight("local")
    report = None
    if preflight is not None:
        from inspect import signature
        from .base_models import validate_dataset
        from .model_price import validate_model_prices
        from .model_selection import _validate_probe_options
        from .model_selection.checkpoint import AUTO_CHECKPOINT
        from .preflight import _preflight

        bound = signature(cls).bind(agent=agent, models=models, eval_fn=eval_fn, dataset=dataset, **kwargs)
        if not callable(agent) or not callable(eval_fn):
            raise TypeError("Preflight requires callable agent and eval_fn")
        validate_dataset(dataset)
        validate_model_prices(kwargs.get("model_prices"))
        journal = None
        if isinstance(preflight, Preflight) and preflight.mode == "live":
            bound.apply_defaults()
            _validate_probe_options(cls, bound.arguments)
            if "score_bounds" in kwargs:
                kwargs["score_bounds"] = bound.arguments["score_bounds"]
            path = bound.arguments.get("checkpoint_path")
            if cls is GittinsModelSelector and path is not AUTO_CHECKPOINT and path is not None:
                from .model_selection.probe_journal import ProbeJournal
                journal = ProbeJournal(path, bound.arguments["checkpoint_id"], preflight.on_failure)
                kwargs["checkpoint_path"] = journal.paths["checkpoint"]
        if models is None:
            raise ValueError("Every model node must have at least one candidate")
        models, report = _preflight(models, preflight, journal)
    try:
        selector = cls(agent=agent, models=models, eval_fn=eval_fn, dataset=dataset, **kwargs)
    except Exception as exc:
        if report and report.requests:
            raise PreflightError("Selector initialization failed after live probes. Check the probe ledger", report) from exc
        raise
    selector.preflight_report = report
    if not upload:
        selector._submission_url = None
    elif submission_url is not None:
        selector._submission_url = submission_url
    if benchmark_name is not None:
        selector._benchmark_name = benchmark_name
    return selector


from .evaluation import EvaluationContext, current_evaluation
from .preflight import (Check, CheckState, HarnessAdapter, Preflight, PreflightError, Probe,
                        adapter_pair, preflight as check_candidates)
from .harness import ModelHarnessPair, model_harness_pairs, pair_fields, split_pair

__all__ = [
    # Metadata
    "__version__",
    # (model, harness) candidates
    "current_evaluation", "EvaluationContext",
    "Check", "CheckState", "HarnessAdapter", "Preflight", "PreflightError", "Probe",
    "adapter_pair", "check_candidates",
    "ModelHarnessPair",
    "model_harness_pairs",
    "pair_fields",
    "split_pair",
    # Core API
    "ModelSelector",
    "SharingOptions",
    "SharingChoiceRequired",
    "record_trace_event",
    "upload_submission",
    "BaseModelSelector",
    "LLMTracker",
    "CallRecord",
    # Selectors
    "GittinsModelSelector",
    "GittinsRecommendation",
    "GittinsSelectionResults",
    "MatrixUCBModelSelector",
    "RandomSearchModelSelector",
    "RandomSelectionResults",
    "BayesianOptimizationModelSelector",
    # Result types
    "DatapointResult",
    "ModelResult",
    "SelectionResults",
    # Type aliases
    "AgentFn",
    "Dataset",
    "EvalFn",
    "ModelsConfig",
    # Proxy / session helpers
    "SessionInfo",
    "SessionProxy",
    "get_current_session_proxy",
    # Routing
    "Router",
    "RandomRouter",
]
