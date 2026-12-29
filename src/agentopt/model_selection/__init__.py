"""Model selection algorithms."""

from .base import BaseModelSelector, DatapointResult, ModelResult, SelectionResults
from .matrix_ucb import MatrixUCBModelSelector
from .gittins import GittinsModelSelector, GittinsRecommendation, GittinsSelectionResults
from .random_search import RandomSearchModelSelector, RandomSelectionResults

# Bayesian is optional (requires torch/botorch)
try:
    from .bayesian_optimization import BayesianOptimizationModelSelector
except ImportError:
    pass

__all__ = [
    "BaseModelSelector",
    "MatrixUCBModelSelector",
    "RandomSearchModelSelector",
    "RandomSelectionResults",
    "GittinsModelSelector",
    "GittinsRecommendation",
    "GittinsSelectionResults",
    "BayesianOptimizationModelSelector",
    "DatapointResult",
    "ModelResult",
    "SelectionResults",
]


def _validate_probe_options(cls, options):
    """Check fixed settings before an explicit live probe can spend money.

    Do not construct a selector here. Warm-start coverage, checkpoint identity
    and budgets that depend on the retained arms must wait until filtering.
    """
    import math

    from .base import SharingOptions, validate_search_limits
    from .gittins import (AUTO_CHECKPOINT, _batch_size, _integer, _observation_fraction,
                          _positive, _score_bounds, _validate_mode_flags, _validate_policy_constants)
    from .matrix_ucb import _resolve_observation_budget_fraction

    if options["sharing"] is not None and not isinstance(options["sharing"], SharingOptions):
        raise TypeError("sharing must be SharingOptions or None")
    validate_search_limits(options["lambda_cost"], options["lambda_latency"], options.get("max_search_cost_usd"))
    if cls is MatrixUCBModelSelector:
        import numpy as np
        _resolve_observation_budget_fraction(options["observation_budget_fraction"], options["sample_fraction"])
        if not math.isfinite(float(options["a"])):
            raise ValueError("a must be finite")
        np.random.default_rng(options["seed"])
        return
    if cls is BayesianOptimizationModelSelector:
        from .bayesian_optimization import _require_botorch, _sampling_limits
        _sampling_limits(options["batch_size"], options["sample_fraction"])
        _require_botorch()
        return

    multi = options["objective_mode"] == "multi"
    if multi and (options["lambda_cost"] or options["lambda_latency"]):
        raise ValueError("multi mode keeps accuracy and cost separate; lambda weights require single mode")
    _integer(options["seed"], "seed", 0)
    _observation_fraction(options["observation_budget_fraction"])
    options["score_bounds"] = _score_bounds(options["score_bounds"])
    if options["max_total_question_evaluations"] is not None:
        _integer(options["max_total_question_evaluations"], "max_total_question_evaluations")
    if cls is GittinsModelSelector:
        _batch_size(options["batch_size"], options["warm_start_batch_size"])
        _integer(options["grid_size"], "grid_size", 17)
        _integer(options["recommendation_min_samples"], "recommendation_min_samples", 0)
        _validate_mode_flags(options["objective_mode"], options["report_latency"], options["stop_on_recommendation"])
        for name in ("cost_scaling_factor", "prior_variance", "score_noise_variance",
                     "search_cost_scale_eta", "eta_initial", "effective_cost_bin_anchor"):
            _positive(options[name], name)
        if options["cost_reference_usd"] is not None:
            _positive(options["cost_reference_usd"], "cost_reference_usd")
        _validate_policy_constants(options["prior_mean"], options["recommendation_beta"], options["stop_tolerance"],
                                   options["eta_decay"], options["effective_cost_bin_ratio"])
        path, key = options["checkpoint_path"], options["checkpoint_id"]
        if path is not None and path is not AUTO_CHECKPOINT:
            from .checkpoint import fingerprint, validate_checkpoint_path
            from .gittins import _ordered_prices
            validate_checkpoint_path(path)
            dataset = options["dataset"]
            # Reject values an explicit checkpoint cannot represent before
            # budgeted connectivity checks. The probe never sees these rows.
            fingerprint([[dataset[i] for i in range(len(dataset))], _ordered_prices(options["model_prices"])])
        if path is not None and (path is not AUTO_CHECKPOINT or key is not None):
            if not isinstance(key, str) or not key.strip():
                raise ValueError("checkpoint_id is required: give a stable workflow/evaluator version")
