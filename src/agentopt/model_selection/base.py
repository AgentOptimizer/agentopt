"""
Base classes and result types for model selection.
"""

import asyncio
import inspect
import itertools
import json
import logging
import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from uuid import uuid4
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from pathlib import Path
from threading import Event, Lock
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

from pydantic import BaseModel, Field, PrivateAttr, model_validator

from agentopt.proxy import LLMTracker
from agentopt.proxy.models import http_success
from agentopt.proxy.output_text import assistant_text, model_inputs
from agentopt.workflow_trace import _external_output, capture_workflow_trace, shared_failure_event

from ..base_models import (
    Dataset,
    EvalFn,
    ModelCandidate,
    ModelsConfig,
    dataset_display_name,
    validate_dataset,
)
from ..evaluation import ModelCall, call_totals, evaluation_scope, proxy_calls, resolve_role
from ..harness import (
    HARNESS_FIELDS, ModelHarnessPair, candidate_label, configuration_fields, display_combo, model_of,
    stable_candidate_label, validate_models,
)
from ..model_price import compute_price, token_charge, validate_model_prices
from ..preflight import _validate_bound_identity

logger = logging.getLogger(__name__)
# A window can show completed cells before a full recommendation batch is ready.
_initial_sample_observer = ContextVar("_initial_sample_observer", default=None)


def validate_search_limits(lambda_cost, lambda_latency, max_search_cost_usd):
    """Check candidate-independent settings before invoking any probe."""
    for name, value in (("lambda_cost", lambda_cost), ("lambda_latency", lambda_latency)):
        weight = float(value)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if max_search_cost_usd is not None:
        limit = float(max_search_cost_usd)
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("max_search_cost_usd must be finite and positive")
        return limit
    return None


def save_json(path, payload):
    """Replace a result only after a complete JSON write succeeds."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


@dataclass(frozen=True)
class SharingOptions:
    """Opt in to each category. Field selectors extract text for the private archive."""

    numerical_results: bool = False
    questions_and_responses: bool = False
    question_text: Optional[Callable[[Any], str]] = None
    response_text: Optional[Callable[[Any], str]] = None

    def __post_init__(self):
        if type(self.numerical_results) is not bool or type(self.questions_and_responses) is not bool:
            raise TypeError("Sharing choices must be booleans")

    @property
    def _checkpoint_text_policy(self) -> Optional[str]:
        # A callable can change behavior through globals or mutable closure
        # state even when the same function object is reused across runs.
        if self.questions_and_responses and self.question_text is None and self.response_text is None:
            return "default-v1"
        return None


class DatapointResult(BaseModel):
    """Metrics for a single datapoint evaluation."""

    _shared_text: Optional[Tuple[str, Optional[str]]] = PrivateAttr(default=None)
    # Allocate private records only when the workflow actually captures text.
    _workflow_trace: Optional[list] = PrivateAttr(default=None)
    _transcript: Optional[list] = PrivateAttr(default=None)
    calls: list[ModelCall] = Field(default_factory=list)

    @property
    def cumulative_model_latency_seconds(self):
        if not self.calls or any(c.latency_seconds is None for c in self.calls):
            return None
        return math.fsum(c.latency_seconds for c in self.calls)

    datapoint_index: int
    score: float
    latency_seconds: float
    deployment_cost_usd: Optional[float] = Field(
        default=None, description="Cost of this workflow evaluation at the run's token prices, if known."
    )
    input_tokens: Dict[str, int] = Field(default_factory=dict)
    output_tokens: Dict[str, int] = Field(default_factory=dict)


class HarnessMetadata(BaseModel):
    harnesses: Optional[Dict[str, str]] = None
    harness_versions: Optional[Dict[str, str]] = None
    harness_config_ids: Optional[Dict[str, str]] = None


class ModelResult(HarnessMetadata):
    """Result of evaluating a single model combination."""

    model_name: str
    combo: Optional[Dict[str, str]] = None
    accuracy: Optional[float]
    latency_seconds: Optional[float]
    input_tokens: Dict[str, int] = Field(default_factory=dict)
    output_tokens: Dict[str, int] = Field(default_factory=dict)
    attribute: str
    is_best: bool = False
    datapoint_results: List[DatapointResult] = Field(default_factory=list)
    combined_objective: Optional[float] = Field(
        default=None,
        description=(
            "Per-sample mean of the combined objective "
            "(score - lambda_cost*norm_cost - lambda_latency*norm_latency). "
            "None when no lambdas were configured."
        ),
    )
    _custom_prices: Optional[Dict[str, Dict[str, float]]] = PrivateAttr(default=None)

    @model_validator(mode="after")
    def validate_observation(self):
        if self.accuracy is None or self.latency_seconds is None:
            if (self.accuracy is not None or self.latency_seconds is not None
                    or self.is_best or self.datapoint_results or self.combined_objective is not None):
                raise ValueError("An unobserved configuration cannot have metrics or be recommended")
        return self

    @property
    def num_samples(self) -> int:
        """Legacy aggregate-only rows count as one sample. Failed rows have none."""
        return len(self.datapoint_results) or int(self.accuracy is not None)

    @property
    def total_input_tokens(self) -> Optional[int]:
        if not self.input_tokens or any(
            not dp.input_tokens or any(c.prompt_tokens is None for c in dp.calls) for dp in self.datapoint_results
        ):
            return None
        return sum(self.input_tokens.values())

    @property
    def total_output_tokens(self) -> Optional[int]:
        if not self.output_tokens or any(
            not dp.output_tokens or any(c.completion_tokens is None for c in dp.calls) for dp in self.datapoint_results
        ):
            return None
        return sum(self.output_tokens.values())

    @property
    def price(self) -> Optional[float]:
        """Per-sample cost in USD, or ``None`` if pricing is unavailable."""
        if not self.num_samples:
            return None
        if self.datapoint_results and all(dp.deployment_cost_usd is not None for dp in self.datapoint_results):
            return math.fsum(dp.deployment_cost_usd for dp in self.datapoint_results) / self.num_samples
        if any(dp.calls or not (dp.input_tokens or dp.output_tokens) for dp in self.datapoint_results):
            return None
        if not self.input_tokens and not self.output_tokens:
            return None
        total = compute_price(
            self.input_tokens, self.output_tokens, custom_prices=self._custom_prices
        )
        if total is None:
            return None
        return total / self.num_samples

    def __str__(self) -> str:
        if self.accuracy is None:
            return f"{self.model_name} (no successful evaluations)"
        tok_parts = []
        for model in sorted(set(self.input_tokens) | set(self.output_tokens)):
            i = self.input_tokens.get(model, 0)
            o = self.output_tokens.get(model, 0)
            tok_parts.append(f"{model}: {i}/{o}")
        tok_str = ", ".join(tok_parts) if tok_parts else "N/A"
        p = self.price
        price_str = f"${p:.6f}" if p is not None else "N/A"
        return (
            f"{self.model_name} (accuracy: {self.accuracy:.2%}, "
            f"latency: {self.latency_seconds:.2f}s, "
            f"tokens: {{{tok_str}}}, "
            f"price: {price_str})"
        )


class MatrixConfiguration(HarnessMetadata):
    id: str
    roles: Dict[str, str]


class EvaluationMatrix(BaseModel):
    """Complete axes for indexing observed cells, including untested combinations."""

    configurations: List[MatrixConfiguration]
    question_ids: List[str]
    latency_metric: str


async def _await_answer(answer):
    # asyncio.run requires a coroutine on Python 3.12, even for other awaitables.
    return await answer


def _role_transcript(calls, config, *, legacy_labels=True):
    if legacy_labels:
        config = {role: model_of(label) for role, label in config.items()}
    steps = []
    for step in calls:
        role = resolve_role(step["role"], step["model"], config)
        steps.append({**step, "role": role})
    return steps


class SelectionResults(BaseModel):
    """Results from model selection."""

    results: List[ModelResult] = Field(default_factory=list)
    matrix: Optional[EvaluationMatrix] = None
    is_final: bool = False
    stop_reason: Optional[str] = None
    stop_recommended: bool = False
    search_cost_overshoot_usd: float = 0.0
    total_evaluations: int = 0
    selection_wall_time_seconds: Optional[float] = None
    selection_cost: Optional[float] = Field(
        default=None, description="Total selection cost in USD.",
    )

    _run_id: Optional[str] = PrivateAttr(default=None)
    _share_numbers: bool = PrivateAttr(default=False)
    _share_text: bool = PrivateAttr(default=False)
    _failed_answers: list = PrivateAttr(default_factory=list)

    def build_submission(self, *, name: str) -> Optional[dict]:
        """Build the local sharing payload using the choices made before evaluation."""
        from ..submission_format import build, validate

        if not (self._share_numbers or self._share_text):
            return None
        records = None
        if self._share_text:
            by_question = {}
            captured = 0
            for row in self.results:
                for dp in row.datapoint_results:
                    if dp._shared_text is None:
                        continue
                    question, response = dp._shared_text
                    record = by_question.setdefault(dp.datapoint_index, {
                        "datapoint_index": dp.datapoint_index, "question": question, "responses": [],
                    })
                    if record["question"] != question:
                        raise ValueError(f"Inconsistent shared question text at dataset index {dp.datapoint_index}")
                    entry = {"config": row.combo, "response": response,
                             **row.model_dump(include=set(HARNESS_FIELDS), exclude_none=True)}
                    if dp._workflow_trace:
                        entry["workflow_trace"] = dp._workflow_trace
                    if dp._transcript:
                        entry["transcript"] = _role_transcript(dp._transcript, row.combo, legacy_labels=False)
                    record["responses"].append(entry)
                    captured += 1
            for index, question, entry in self._failed_answers:
                record = by_question.setdefault(index, {
                    "datapoint_index": index, "question": question, "responses": [],
                })
                record["responses"].append(entry)
            records = [by_question[i] for i in sorted(by_question)]
            if captured < self.total_evaluations:
                logger.warning("Captured text for %d of %d completed cells. Check text extractors "
                               "and whether resumed cells used compatible text sharing settings.",
                               captured, self.total_evaluations)
            if not records and not self._share_numbers:
                return None
        doc = build(self.model_dump(mode="json"), name=name, num_questions=len(self.matrix.question_ids),
                    share_numbers=self._share_numbers, text_records=records)
        if self._run_id is not None:
            doc["run_id"] = self._run_id
        problems = validate(doc)
        if problems:
            raise ValueError("Invalid submission: " + " | ".join(problems))
        return doc

    def __iter__(self):
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def get_best(self, attribute: Optional[str] = None) -> Optional[ModelResult]:
        """Get the best model result, optionally filtered by attribute."""
        filtered = self.results
        if attribute:
            filtered = [r for r in self.results if r.attribute == attribute]
        best = [r for r in filtered if r.is_best]
        return best[0] if best else None

    def get_best_combo(self) -> Optional[Dict[str, str]]:
        """Get the best model combination as a dict of node_name -> model_name.

        Older saved results may contain only a display label.
        """
        best = self.get_best()
        if best is None:
            return None
        if best.combo is not None:
            return dict(best.combo)
        combo = {}
        previous_node = None
        for part in best.model_name.split(" + "):
            if "=" in part:
                node, model = part.split("=", 1)
                combo[node] = model
                previous_node = node
            elif previous_node is not None:
                combo[previous_node] += " + " + part
            else:
                combo[part] = part
        return combo

    def get_by_attribute(self, attribute: str) -> List[ModelResult]:
        """Get all results for a specific attribute."""
        return [r for r in self.results if r.attribute == attribute]

    def export_config(
        self, output_path: str, api_key_env_vars: Optional[Dict[str, str]] = None,
    ) -> None:
        """Export the best combination as a config YAML."""
        best_combo = self.get_best_combo()
        if best_combo is None:
            raise ValueError("No best combination found to export.")

        if api_key_env_vars is None:
            api_key_env_vars = {
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "google": "GOOGLE_API_KEY",
            }

        def _detect_provider(model_name: str) -> str:
            if "/" in model_name:
                return model_name.split("/")[0]
            lower = model_name.lower()
            if "gpt" in lower or lower.startswith("o3") or lower.startswith("o4"):
                return "openai"
            elif "claude" in lower:
                return "anthropic"
            elif "gemini" in lower:
                return "google"
            return "openai"

        def _full_model_name(model_name: str) -> str:
            if "/" in model_name:
                return model_name
            return f"{_detect_provider(model_name)}/{model_name}"

        def yaml_string(value: str) -> str:
            # Keep ordinary provider names readable. JSON quoting is also
            # valid YAML and protects aliases such as "on", "0123" and "x #2".
            if (re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_./-]*", value)
                    and value.lower() not in {"null", "yes", "no", "true", "false", "on", "off", "y", "n"}):
                return value
            return json.dumps(value, ensure_ascii=False)

        # Legacy results can embed a pair label in combo. A structured
        # harness mapping already separates the provider IDs from the labels.
        best = self.get_best()
        structured = best is not None and best.combo is not None and "harnesses" in best.model_fields_set
        unique_models = {model if structured else model_of(model) for model in best_combo.values()}
        lines = ["model_list:"]
        for model in sorted(unique_models):
            full_name = _full_model_name(model)
            provider = _detect_provider(model)
            env_var = api_key_env_vars.get(provider, "API_KEY")
            lines.append(f"  - model_name: {yaml_string(model)}")
            lines.append(f"    litellm_params:")
            lines.append(f"      model: {yaml_string(full_name)}")
            lines.append(f"      api_key: {yaml_string('os.environ/' + env_var)}")
            lines.append("")

        lines.append("# Optimized model mapping (from agentopt):")
        for node, label in (display_combo(best) or best_combo).items():
            # An older result loaded from JSON may predate printable names.
            lines.extend(f"#   {line}" for line in f"{node}: {label}".splitlines())
        lines.append("")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def to_csv(self, path: str) -> None:
        """Save results to CSV file."""
        import csv
        import json

        if not self.results:
            return

        fieldnames = [
            "model_name",
            "accuracy",
            "latency_seconds",
            "input_tokens",
            "output_tokens",
            "price",
            "attribute",
            "is_best",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for result in self.results:
                row = result.model_dump(include=set(fieldnames))
                row["input_tokens"] = json.dumps(row["input_tokens"])
                row["output_tokens"] = json.dumps(row["output_tokens"])
                p = result.price
                row["price"] = f"{p:.6f}" if p is not None else ""
                writer.writerow(row)

    @staticmethod
    def _build_prefix_sums(
        r: "ModelResult",
    ) -> Tuple[List[float], List[float], Dict[str, List[int]], Dict[str, List[int]]]:
        """Build cumulative sums from datapoint_results for O(1) layer lookups.

        Returns (cum_scores, cum_latencies, cum_input_tokens, cum_output_tokens)
        where each list has length len(datapoint_results)+1 and index 0 is 0.
        """
        dps = r.datapoint_results
        n = len(dps)
        cum_scores = [0.0] * (n + 1)
        cum_lats = [0.0] * (n + 1)
        # Collect all model names first.
        all_models: set = set()
        for dp in dps:
            all_models.update(dp.input_tokens)
            all_models.update(dp.output_tokens)
        cum_in: Dict[str, List[int]] = {m: [0] * (n + 1) for m in all_models}
        cum_out: Dict[str, List[int]] = {m: [0] * (n + 1) for m in all_models}
        for i, dp in enumerate(dps):
            cum_scores[i + 1] = cum_scores[i] + dp.score
            cum_lats[i + 1] = cum_lats[i] + dp.latency_seconds
            for m in all_models:
                cum_in[m][i + 1] = cum_in[m][i] + dp.input_tokens.get(m, 0)
                cum_out[m][i + 1] = cum_out[m][i] + dp.output_tokens.get(m, 0)
        return cum_scores, cum_lats, cum_in, cum_out

    @staticmethod
    def _metrics_at(
        prefix: Tuple[
            List[float], List[float], Dict[str, List[int]], Dict[str, List[int]]
        ],
        n: int,
        custom_prices: Optional[Dict[str, Tuple[float, float]]],
    ) -> Tuple[float, float, Optional[float]]:
        """Look up accuracy, latency, per-sample price at *n* datapoints using prefix sums."""
        cum_scores, cum_lats, cum_in, cum_out = prefix
        acc = cum_scores[n] / n
        lat = cum_lats[n] / n
        agg_in = {m: vals[n] for m, vals in cum_in.items()}
        agg_out = {m: vals[n] for m, vals in cum_out.items()}
        total = compute_price(agg_in, agg_out, custom_prices=custom_prices)
        price = total / n if total is not None and (agg_in or agg_out) else None
        return acc, lat, price

    def __str__(self) -> str:
        if not self.results:
            return "No results."

        # Deduplicate by model_name, preferring entries with is_best=True.
        seen: Dict[str, "ModelResult"] = {}
        for r in self.results:
            if r.model_name not in seen or (
                r.is_best and not seen[r.model_name].is_best
            ):
                seen[r.model_name] = r
        unique = [row for row in seen.values() if row.accuracy is not None]
        if not unique:
            return "No successful evaluations."

        # Determine layer boundaries from distinct num_samples values.
        sample_counts = sorted({r.num_samples for r in unique if r.datapoint_results})
        use_layers = len(sample_counts) > 1

        # Format helpers.
        def fmt_acc(v: float) -> str:
            return f"{v:.2%}"

        def fmt_lat(v: float) -> str:
            return f"{v:.2f}s"

        def fmt_price_val(p: Optional[float]) -> str:
            return f"${p:.6f}" if p is not None else "N/A"

        def fmt_price(r: "ModelResult") -> str:
            return fmt_price_val(r.price)

        marker = ">>>"
        pad = " " * len(marker)

        if not use_layers:
            # --- Flat table (single layer / non-bandit) ---
            unique.sort(key=lambda r: (-r.accuracy, r.latency_seconds))
            return self._render_flat(unique, fmt_acc, fmt_lat, fmt_price, marker, pad)

        # --- Layered table (bandit algorithms) ---
        total_combos = len(unique)
        lines: List[str] = []
        lines.append("")
        lines.append(pad + " Model Selection Results")

        # Precompute prefix sums once per result for O(1) layer lookups.
        prefix_cache = {
            id(r): self._build_prefix_sums(r) for r in unique if r.datapoint_results
        }

        for layer_idx, n_samples in enumerate(sample_counts):
            is_final = layer_idx == len(sample_counts) - 1
            layer_results = [r for r in unique if r.num_samples >= n_samples]
            # Look up metrics at this layer's sample count.
            recomputed: List[Tuple["ModelResult", float, float, Optional[float]]] = []
            for r in layer_results:
                pfx = prefix_cache.get(id(r))
                if pfx is not None:
                    acc, lat, price = self._metrics_at(pfx, n_samples, r._custom_prices)
                    if any(dp.calls for dp in r.datapoint_results):
                        costs = [dp.deployment_cost_usd for dp in r.datapoint_results[:n_samples]]
                        price = None if None in costs else math.fsum(costs) / n_samples
                else:
                    acc, lat, price = r.accuracy, r.latency_seconds, r.price
                recomputed.append((r, acc, lat, price))
            recomputed.sort(key=lambda t: (-t[1], t[2]))

            # Eliminated = combos with exactly this num_samples (won't appear next layer).
            eliminated = (
                [r.model_name for r in unique if r.num_samples == n_samples]
                if not is_final
                else []
            )

            # Column widths for this layer.
            rank_h, model_h, acc_h, lat_h, price_h = (
                "Rank",
                "Model",
                "Accuracy",
                "Latency",
                "Price",
            )
            rank_w = max(len(rank_h), len(str(len(recomputed))))
            model_w = max(len(model_h), *(len(t[0].model_name) for t in recomputed),)
            acc_w = max(len(acc_h), *(len(fmt_acc(t[1])) for t in recomputed))
            lat_w = max(len(lat_h), *(len(fmt_lat(t[2])) for t in recomputed))
            price_w = max(
                len(price_h), *(len(fmt_price_val(t[3])) for t in recomputed),
            )

            def row(
                rank_s: str,
                model_s: str,
                acc_s: str,
                lat_s: str,
                price_s: str,
                best: bool,
            ) -> str:
                prefix = marker if best else pad
                return (
                    f"{prefix} {rank_s:>{rank_w}}  "
                    f"{model_s:<{model_w}}  "
                    f"{acc_s:>{acc_w}}  "
                    f"{lat_s:>{lat_w}}  "
                    f"{price_s:>{price_w}}"
                )

            header_row = row(rank_h, model_h, acc_h, lat_h, price_h, False)
            sep = pad + " " + "-" * (len(header_row) - len(pad) - 1)

            label = "Final" if is_final else f"Round {layer_idx + 1}"
            lines.append("")
            lines.append(
                f"{pad} {label} "
                f"({n_samples} datapoints, "
                f"{len(layer_results)}/{total_combos} combos):"
            )
            lines.append(sep)
            lines.append(header_row)
            lines.append(sep)

            for i, (r, acc, lat, price) in enumerate(recomputed, 1):
                is_best = r.is_best and is_final
                lines.append(
                    row(
                        str(i),
                        r.model_name,
                        fmt_acc(acc),
                        fmt_lat(lat),
                        fmt_price_val(price),
                        is_best,
                    )
                )

            lines.append(sep)

            if eliminated:
                lines.append(f"{pad} Eliminated: {', '.join(eliminated)}")

        # Best result summary.
        best_result = next((r for r in unique if r.is_best), None)
        if best_result:
            lines.append("")
            lines.append(
                f"{pad} Best: {best_result.model_name} "
                f"(accuracy: {best_result.accuracy:.2%}, "
                f"latency: {best_result.latency_seconds:.2f}s, "
                f"price: {fmt_price(best_result)})"
            )
        lines.append("")

        # Selection overhead.
        parts: List[str] = []
        if self.selection_wall_time_seconds is not None:
            parts.append(f"{self.selection_wall_time_seconds:.2f}s")
        if self.selection_cost is not None:
            parts.append(f"${self.selection_cost:.6f}")
        if parts:
            lines.append(f"{pad} Selection overhead: {', '.join(parts)}")
            lines.append("")

        return "\n".join(lines)

    def _render_flat(
        self,
        unique: List["ModelResult"],
        fmt_acc: Callable[[float], str],
        fmt_lat: Callable[[float], str],
        fmt_price: Callable[["ModelResult"], str],
        marker: str,
        pad: str,
    ) -> str:
        """Render the original flat table for non-bandit selectors."""
        rank_h, model_h, acc_h, lat_h, price_h = (
            "Rank",
            "Model",
            "Accuracy",
            "Latency",
            "Price",
        )
        rank_w = max(len(rank_h), len(str(len(unique))))
        model_w = max(len(model_h), *(len(r.model_name) for r in unique))
        acc_w = max(len(acc_h), *(len(fmt_acc(r.accuracy)) for r in unique))
        lat_w = max(len(lat_h), *(len(fmt_lat(r.latency_seconds)) for r in unique))
        price_w = max(len(price_h), *(len(fmt_price(r)) for r in unique))

        def row(
            rank_s: str, model_s: str, acc_s: str, lat_s: str, price_s: str, best: bool,
        ) -> str:
            prefix = marker if best else pad
            return (
                f"{prefix} {rank_s:>{rank_w}}  "
                f"{model_s:<{model_w}}  "
                f"{acc_s:>{acc_w}}  "
                f"{lat_s:>{lat_w}}  "
                f"{price_s:>{price_w}}"
            )

        header_row = row(rank_h, model_h, acc_h, lat_h, price_h, False)
        sep = pad + " " + "-" * (len(header_row) - len(pad) - 1)

        lines: List[str] = []
        lines.append("")
        lines.append(pad + " " + "Model Selection Results")
        lines.append(sep)
        lines.append(header_row)
        lines.append(sep)

        for i, r in enumerate(unique, 1):
            lines.append(
                row(
                    str(i),
                    r.model_name,
                    fmt_acc(r.accuracy),
                    fmt_lat(r.latency_seconds),
                    fmt_price(r),
                    r.is_best,
                )
            )

        lines.append(sep)

        best_result = next((r for r in unique if r.is_best), None)
        if best_result:
            lines.append(
                f"{pad} Best: {best_result.model_name} "
                f"(accuracy: {best_result.accuracy:.2%}, "
                f"latency: {best_result.latency_seconds:.2f}s, "
                f"price: {fmt_price(best_result)})"
            )
        lines.append("")

        parts: List[str] = []
        if self.selection_wall_time_seconds is not None:
            parts.append(f"{self.selection_wall_time_seconds:.2f}s")
        if self.selection_cost is not None:
            parts.append(f"${self.selection_cost:.6f}")
        if parts:
            lines.append(f"{pad} Selection overhead: {', '.join(parts)}")
            lines.append("")

        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print the formatted summary table of all results."""
        print(self)

    # ------------------------------------------------------------------
    # Pareto frontier visualisation
    # ------------------------------------------------------------------

    @staticmethod
    def _pareto_mask(
        xs: List[float], ys: List[float], x_minimize: bool, y_minimize: bool,
    ) -> List[bool]:
        """Return a boolean mask marking Pareto-optimal points.

        A point is Pareto-optimal if no other point is strictly better on both
        objectives.
        """
        n = len(xs)
        mask = [True] * n
        for i in range(n):
            if not mask[i]:
                continue
            for j in range(n):
                if i == j or not mask[j]:
                    continue
                xi, yi, xj, yj = xs[i], ys[i], xs[j], ys[j]
                # Is j at least as good as i on both, and strictly better on one?
                x_ok = (xj <= xi) if x_minimize else (xj >= xi)
                y_ok = (yj <= yi) if y_minimize else (yj >= yi)
                x_strict = (xj < xi) if x_minimize else (xj > xi)
                y_strict = (yj < yi) if y_minimize else (yj > yi)
                if x_ok and y_ok and (x_strict or y_strict):
                    mask[i] = False
                    break
        return mask

    def plot_pareto(self, path: Optional[str] = None) -> None:
        """Generate two pairwise Pareto frontier plots.

        Subplots: Accuracy vs Latency, Accuracy vs Price.

        Uses Matplotlib, included in the standard installation.
        If *path* is given the figure is saved to that file, otherwise
        ``plt.show()`` is called.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "matplotlib is required for plot_pareto. "
                "Install it with: python -m pip install matplotlib"
            )

        # Deduplicate (same logic as __str__).
        seen: Dict[str, "ModelResult"] = {}
        for r in self.results:
            if r.model_name not in seen or (
                r.is_best and not seen[r.model_name].is_best
            ):
                seen[r.model_name] = r
        all_unique = [r for r in seen.values() if r.price is not None]

        # For bandit algorithms, only plot the final layer (combos with the
        # most datapoints) so all plotted combos are directly comparable.
        if all_unique:
            max_samples = max(r.num_samples for r in all_unique)
            unique = [r for r in all_unique if r.num_samples == max_samples]
        else:
            unique = all_unique

        # Sort so numbering matches the final results table rank order.
        unique.sort(key=lambda r: (-r.accuracy, r.latency_seconds))

        if len(unique) < 2:
            print("Not enough results with pricing data to plot.")
            return

        names = [r.model_name for r in unique]
        accs = [r.accuracy for r in unique]
        lats = [r.latency_seconds for r in unique]
        prices = [r.price for r in unique]  # type: ignore[misc]
        is_best = [r.is_best for r in unique]

        # Build numbered labels: (1), (2), ...
        num_labels = [f"({i})" for i in range(1, len(unique) + 1)]

        pairs = [
            (lats, accs, "Latency (s)", "Accuracy", True, False),
            (prices, accs, "Price ($)", "Accuracy", True, False),
        ]

        fig = plt.figure(figsize=(14, 5))
        # Reserve right margin for the legend.
        gs = fig.add_gridspec(1, 2, left=0.06, right=0.68, wspace=0.3)
        axes = [fig.add_subplot(gs[0, i]) for i in range(2)]
        fig.suptitle("Pareto Frontiers", fontsize=14, fontweight="bold")

        for ax, (xs, ys, xlabel, ylabel, x_min, y_min) in zip(axes, pairs):
            mask = self._pareto_mask(xs, ys, x_min, y_min)

            # Non-Pareto points.
            np_x = [x for x, m in zip(xs, mask) if not m]
            np_y = [y for y, m in zip(ys, mask) if not m]
            ax.scatter(
                np_x,
                np_y,
                c="lightgray",
                edgecolors="gray",
                s=60,
                zorder=2,
                label="Dominated",
            )

            # Pareto-optimal points.
            p_x = [x for x, m in zip(xs, mask) if m]
            p_y = [y for y, m in zip(ys, mask) if m]
            ax.scatter(
                p_x,
                p_y,
                c="steelblue",
                edgecolors="navy",
                s=80,
                zorder=3,
                label="Pareto-optimal",
            )

            # Connect frontier with a line (sorted by x).
            if p_x:
                order = sorted(range(len(p_x)), key=lambda i: p_x[i])
                ax.plot(
                    [p_x[i] for i in order],
                    [p_y[i] for i in order],
                    c="steelblue",
                    linewidth=1.5,
                    alpha=0.6,
                    zorder=2,
                )

            # Highlight best combo.
            for x, y, b in zip(xs, ys, is_best):
                if b:
                    ax.scatter(
                        [x],
                        [y],
                        c="gold",
                        edgecolors="darkorange",
                        s=140,
                        zorder=4,
                        marker="*",
                        label="Best",
                    )

            # Number labels on points.
            for x, y, lbl in zip(xs, ys, num_labels):
                ax.annotate(
                    lbl,
                    (x, y),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=7,
                    fontweight="bold",
                )

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=7, loc="best")
            ax.grid(True, alpha=0.3)

        # External legend mapping numbers to combo names.
        legend_lines = [f"({i}) {name}" for i, name in enumerate(names, 1)]
        fig.text(
            0.72,
            0.5,
            "\n".join(legend_lines),
            fontsize=8,
            verticalalignment="center",
            fontfamily="monospace",
            bbox=dict(
                boxstyle="round,pad=0.5",
                facecolor="lightyellow",
                edgecolor="gray",
                alpha=0.9,
            ),
        )

        if path:
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print(f"Pareto plot saved to {path}")
        else:
            plt.show()
        plt.close(fig)


class BaseModelSelector(ABC):
    """Abstract base class for model selectors.

    Provide an agent class with ``__init__(self, models)`` and
    ``run(self, input_data)`` methods.  For each model combination the
    selector instantiates the class and calls ``run`` on every datapoint.
    """

    def __init__(
        self,
        agent: Any = None,
        models: Optional[ModelsConfig] = None,
        eval_fn: Optional[EvalFn] = None,
        dataset: Optional[Dataset] = None,
        model_prices: Optional[Dict[str, Dict[str, float]]] = None,
        tracker: Optional[LLMTracker] = None,
        lambda_cost: float = 0.0,
        lambda_latency: float = 0.0,
        max_search_cost_usd: Optional[float] = None,
        sharing: Optional[SharingOptions] = None,
    ) -> None:
        """
        Initialize the model selector.

        Args:
            agent: Agent class implementing ``__init__(self, models)`` and
                ``run(self, input_data)``.  The selector will call
                ``agent(combo_dict)`` to create an instance, then call
                ``instance.run(input_data)`` for each datapoint.
                No base class is required — duck typing only.
            models: Dict mapping node names to candidate model specs, e.g.
                ``{"planner": ["gpt-4o", "gpt-4o-mini"]}`` or prebuilt
                LLM instances.
            eval_fn: Function ``(expected, actual) -> bool | float``
                (higher is better).
            dataset: Sequence of ``(input_data, expected_answer)`` pairs.
            model_prices: Optional custom pricing overrides. Maps model names
                to dicts with ``'input_price'`` and ``'output_price'`` keys
                ($/MTok).
            tracker: Optional :class:`LLMTracker` instance. If not provided,
                one is created and started automatically.
            lambda_cost: Weight on normalized per-sample cost in the combined
                objective ``score - lambda_cost*norm_cost - lambda_latency*norm_latency``.
                Cost is normalized adaptively against the running min/max of all
                samples observed during this selector's lifetime. Default 0.0
                (pure accuracy, backwards compatible).
            lambda_latency: Weight on normalized per-sample latency in the
                combined objective. Default 0.0.
            max_search_cost_usd: Optional positive soft search-cost limit for
                adaptive selectors. The currently scheduled batch can overshoot.
        """
        if agent is None:
            raise TypeError("'agent' is required")
        if models is None or eval_fn is None or dataset is None:
            raise TypeError("'models', 'eval_fn', and 'dataset' are required")
        self._search_cost_limit = validate_search_limits(lambda_cost, lambda_latency, max_search_cost_usd)

        if sharing is not None and not isinstance(sharing, SharingOptions):
            raise TypeError("sharing must be SharingOptions or None")
        from ..submission_client import configured_team_url
        self._submission_run_id = None
        self._submission_url = configured_team_url()
        self._benchmark_name = dataset_display_name(dataset)
        self._configured_sharing = sharing
        self._sharing = sharing or SharingOptions()
        self._manual = {}
        self._measurements = {}
        self._unmetered = set()
        self._pending_text = {}
        self._pending_traces = {}
        self._failed_answers = []
        validate_dataset(dataset)
        validate_models(models)

        validate_model_prices(model_prices)
        self._custom_prices = {name: dict(rates) for name, rates in model_prices.items()} if model_prices else None

        self.agent = agent
        self.eval_fn = eval_fn
        self.dataset = dataset
        self._models = {role: candidates[:] for role, candidates in models.items()}
        self._node_names = list(models.keys())
        self.model_prices = model_prices
        self.lambda_cost = float(lambda_cost)
        self.lambda_latency = float(lambda_latency)

        # Running min/max for adaptive [0,1] normalization of cost/latency.
        self._cost_min: float = float("inf")
        self._cost_max: float = float("-inf")
        self._latency_min: float = float("inf")
        self._latency_max: float = float("-inf")

        # Detect whether agent.run() is async
        run_method = getattr(agent, "run", None)
        self._is_async_run = inspect.iscoroutinefunction(run_method)

        self._selection_record_offset = 0
        self._tracker = tracker
        self._stop_requested = Event()
        self._selection_lock = Lock()
        self._sync_workers = None
        self._external_stop_event = None
        self._headless_scores = None
        self._on_update = None
        self._latest_results = None

    # ------------------------------------------------------------------
    # Combo generation
    # ------------------------------------------------------------------

    @property
    def algorithm_label(self) -> str:
        return type(self).__name__.removesuffix("ModelSelector")

    def _generate_combos(self,) -> Generator[Dict[str, ModelCandidate], None, None]:
        """Yield all combinations as ``{node_name: model_candidate}`` dicts."""
        for combo_tuple in itertools.product(*self._models.values()):
            yield dict(zip(self._node_names, combo_tuple))

    def _all_combos(self) -> List[Dict[str, ModelCandidate]]:
        """Return all combinations as a list."""
        return list(self._generate_combos())

    _candidate_label = staticmethod(candidate_label)
    _configuration_fields = staticmethod(configuration_fields)

    @staticmethod
    def _combo_name(combo: Dict[str, ModelCandidate]) -> str:
        """Generate display name for a combination."""
        return " + ".join(
            f"{k}={BaseModelSelector._candidate_label(v)}" for k, v in combo.items()
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _make_agent(self, combo, *, checkpointed=False):
        # Constructors may consume options with pop(). Keep the selector's public
        # model identities intact while preserving opaque clients and adapters.
        if checkpointed:
            return self.agent(deepcopy(combo))
        return self.agent({
            role: spec.copy() if type(spec) is dict and stable_candidate_label(spec) is not None else spec
            for role, spec in combo.items()
        })

    def _invoke_agent(self, agent: Any, input_data: Any) -> Any:
        """Call agent.run(input_data)."""
        return agent.run(input_data)

    def _evaluate_combo(
        self,
        combo: Dict[str, ModelCandidate],
        evaluation_tasks: Dataset,
        label: str = "",
        dp_offset: int = 0,
    ) -> Tuple[List[float], List[float], List[str]]:
        """Build an agent for combo and evaluate it on tasks.

        Returns (scores, latencies, datapoint_ids).
        """
        agent = self._make_agent(combo)
        return self._evaluate_agent(agent, evaluation_tasks, label, dp_offset=dp_offset, combo=combo)

    @staticmethod
    def _selected_text(value, extractor):
        if extractor is not None:
            try:
                value = extractor(value)
            except Exception:
                return None
        return value if isinstance(value, str) else None

    def _records(self):
        records = self._tracker.get_records()
        if not self._manual:
            return records
        return [*records, *(call for calls in self._manual.copy().values() for call in calls)]

    def _cell_records(self, dp_id):
        records = proxy_calls(self._tracker, dp_id)
        if dp_id in self._manual:
            return [*records, *self._manual[dp_id]]
        return records

    def _usage_entry(self, record, role):
        """Keep known charges even if the evaluation failed before scoring."""
        amount = getattr(record, "cost_usd", None)
        unknown = self._charge_unknown(record)
        if record.cached or getattr(record, "request_not_sent", False):
            amount = 0.0
        elif not unknown and amount is None and record.prompt_tokens is not None:
            amount = token_charge(record.model, record.prompt_tokens, record.completion_tokens,
                                  getattr(record, "token_details", {}), self._custom_prices)
        return {"model": record.model, "role": role, "status_code": getattr(record, "status_code", 200),
                "charge_usd": float(amount) if amount is not None else None,
                "prompt_tokens": None if unknown else record.prompt_tokens,
                "completion_tokens": None if unknown else record.completion_tokens,
                "token_details": getattr(record, "token_details", {})}

    def _tracked_calls(self, dp_id, combo, *, paired):
        steps = []
        measurements = []
        attempts = []
        config = configuration_fields(combo)["combo"]
        for call in self._cell_records(dp_id):
            output = getattr(call, "output_text", None)
            if output is None:
                output = assistant_text(getattr(call, "response_body", None)) or None
            role = resolve_role(getattr(call, "agent_id", None), call.model, config)
            if paired:
                attempts.append(self._usage_entry(call, role))
            step = {"role": role, "model": call.model, "output": output}
            if isinstance(call, ModelCall):
                measurements.append(ModelCall.model_validate(call.model_dump()))
            elif http_success(getattr(call, "status_code", 200)) or getattr(call, "usage_measured", False):
                missing = getattr(call, "usage_unavailable", False)
                measurements.append(ModelCall(model=call.model, role=role, source="proxy", cached=call.cached,
                                              token_details=getattr(call, "token_details", {}),
                                              status_code=getattr(call, "status_code", 200),
                                              prompt_tokens=None if missing else call.prompt_tokens,
                                              completion_tokens=None if missing else call.completion_tokens,
                                              latency_seconds=getattr(call, "latency_seconds", None)))
            inputs = model_inputs(getattr(call, "request_body", None))
            if inputs:
                step["input"] = inputs
            steps.append(step)
        self._measurements[dp_id] = measurements
        return steps, attempts

    @contextmanager
    def _capture_workflow(self, dp_id, label, question, input_data, combo, index):
        shared_events = [] if self._sharing.questions_and_responses else None
        failure = None
        timed_out = False
        paired = any(isinstance(v, ModelHarnessPair) for v in combo.values())
        with capture_workflow_trace(self._trace_directory, shared_events) as write:
            write({"event": "evaluation_started", "data_id": dp_id, "configuration": label,
                   "question": self._local_trace_value(question, input_data)})
            try:
                yield write
            except BaseException as exc:
                timed_out = isinstance(exc, (subprocess.TimeoutExpired, TimeoutError, asyncio.TimeoutError))
                # A CLI exception can contain its command line, environment or raw configuration.
                message = self._failure_message(combo, exc)
                failure = {"event": "evaluation_failed", "error_type": type(exc).__name__, "message": message}
                http_status = getattr(exc, "status_code", None)
                if type(http_status) is int and 100 <= http_status <= 599:
                    failure["http_status"] = http_status
                write(failure)
                raise
            finally:
                calls, attempts = self._tracked_calls(dp_id, combo, paired=paired)
                # A user harness can time out after dispatch without leaving a
                # receipt. A missing ledger cannot establish a zero charge.
                if paired and (not calls or timed_out):
                    self._unmetered.add(dp_id)
                write({"event": "tracked_model_calls", "calls": calls})
                if paired:
                    write({"event": "usage_ledger", "attempts": attempts,
                           "known_charge_usd": math.fsum(a["charge_usd"] or 0 for a in attempts),
                           "charge_incomplete": dp_id in self._unmetered or any(
                               a["charge_usd"] is None for a in attempts)})
                if shared_events is not None:
                    if failure is None:
                        self._pending_traces[dp_id] = (calls, shared_events)
                    else:
                        answered = self._pending_text.pop(dp_id, None)
                        entry = {**configuration_fields(combo, "config"), "response": answered[1] if answered else None,
                                 "workflow_trace": [*shared_events, shared_failure_event(failure, answered is not None)]}
                        if calls:
                            entry["transcript"] = _role_transcript(calls, entry["config"], legacy_labels=False)
                        self._failed_answers.append((index, question or f"Dataset index {index}", entry))

    @staticmethod
    def _failure_message(combo, exc):
        if any(isinstance(value, ModelHarnessPair) for value in combo.values()):
            return f"{type(exc).__name__} [harness details withheld]"
        return str(exc)

    @staticmethod
    def _local_trace_value(selected, original):
        if selected is not None:
            return selected
        # SDK callers may use arbitrary Python objects for inputs and outputs.
        try:
            return json.loads(json.dumps(original, allow_nan=False))
        except (ValueError, TypeError, OverflowError):
            return str(original)

    def _score_with_trace(self, write, dp_id, question, expected, actual, latency, combo):
        # A runner can discover a changed version during its first call.
        # Keep its receipts but never score it under the old identity.
        for candidate in combo.values():
            _validate_bound_identity(candidate)
        answer = self._selected_text(actual, self._sharing.response_text)
        write({"event": "evaluation_answer", "response": self._local_trace_value(answer, actual)})
        if self._sharing.questions_and_responses:
            self._pending_text[dp_id] = (question, answer)
        score = float(self.eval_fn(expected, actual))
        # UCB uses NaN for unseen cells. An invalid score must follow the
        # failed-evaluation path before any policy can schedule it again.
        if not math.isfinite(score):
            raise ValueError("eval_fn score must be finite")
        write({"event": "evaluation_scored", "score": score, "latency_seconds": latency})
        observer = _initial_sample_observer.get()
        if observer is not None:
            observer()
        return score

    def _tracking_datapoint(self, label: str, number: int) -> str:
        # A caller may reuse its tracker across selections with the same model and questions.
        prefix = f"{label}::run_{self._selection_record_offset}" if self._selection_record_offset else label
        return f"{prefix}::dp_{number}"

    def _new_datapoint(self, label, number):
        dp_id = self._tracking_datapoint(label, number)
        if dp_id in self._measurements:
            # UCB can schedule the same cell again after a failed attempt.
            return self._tracking_datapoint(f"{label}::retry_{uuid4().hex}", number)
        return dp_id

    def _evaluate_agent(
        self,
        agent: Any,
        evaluation_tasks: Dataset,
        label: str = "",
        dp_offset: int = 0,
        *,
        combo: Dict[str, ModelCandidate],
        stop_before_cell: Optional[Callable[[], bool]] = None,
    ) -> Tuple[List[float], List[float], List[str]]:
        """Evaluate a pre-built agent against tasks.

        Returns (scores, latencies, datapoint_ids).
        """
        scores: List[float] = []
        latencies: List[float] = []
        datapoint_ids: List[str] = []
        total = len(evaluation_tasks)

        # iter() also accepts lazy datasets exposing only integer indexing.
        for i, (input_data, expected_answer) in enumerate(iter(evaluation_tasks), 1):
            if stop_before_cell is not None and stop_before_cell():
                break
            dp_id = self._new_datapoint(label, dp_offset + i)
            try:
                question = self._selected_text(input_data, self._sharing.question_text)
                with self._capture_workflow(dp_id, label, question, input_data, combo, dp_offset + i - 1) as write:
                    with evaluation_scope(self._tracker, dp_id, label, combo, self._manual,
                                          workers=self._sync_workers, unmetered=self._unmetered) as context:
                        start_time = time.monotonic()
                        actual_result = self._invoke_agent(agent, input_data)
                        if inspect.isawaitable(actual_result):
                            actual_result = asyncio.run(_await_answer(actual_result))
                        wall_clock = time.monotonic() - start_time
                        # Add back time saved by cache hits so latency
                        # reflects what a real (uncached) run would cost.
                        cached_latency = self._tracker.get_cached_latency(data_id=dp_id)
                        latency = wall_clock + cached_latency + context.cached_latency()
                    score = self._score_with_trace(write, dp_id, question, expected_answer, actual_result, latency, combo)
                scores.append(score)
                latencies.append(latency)
                datapoint_ids.append(dp_id)
            except Exception as e:
                logger.warning("[%s] sample %d/%d error: %s", label, i, total, self._failure_message(combo, e))

        return scores, latencies, datapoint_ids

    async def _evaluate_combo_async(
        self,
        combo: Dict[str, ModelCandidate],
        evaluation_tasks: Dataset,
        label: str = "",
        max_concurrent: int = 20,
        dp_offset: int = 0,
    ) -> Tuple[List[float], List[float], List[str]]:
        """Build an agent for combo and evaluate async.

        Returns (scores, latencies, datapoint_ids).
        """
        agent = self._make_agent(combo)
        return await self._evaluate_agent_async(
            agent, evaluation_tasks, label, max_concurrent, dp_offset=dp_offset, combo=combo
        )

    async def _evaluate_agent_async(
        self,
        agent: Any,
        evaluation_tasks: Dataset,
        label: str = "",
        max_concurrent: int = 20,
        dp_offset: int = 0,
        *,
        combo: Dict[str, ModelCandidate],
        stop_before_cell: Optional[Callable[[], bool]] = None,
    ) -> Tuple[List[float], List[float], List[str]]:
        """Evaluate a pre-built agent asynchronously.

        Returns (scores, latencies, datapoint_ids).
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        total = len(evaluation_tasks)
        results: List[Optional[dict]] = [None] * total

        is_async = inspect.iscoroutinefunction(agent.run)

        async def _eval_single(idx: int, input_data: Any, expected_answer: Any) -> None:
            dp_id = self._new_datapoint(label, dp_offset + idx + 1)
            async with semaphore:
                if stop_before_cell is not None and stop_before_cell():
                    return
                try:
                    question = self._selected_text(input_data, self._sharing.question_text)
                    with self._capture_workflow(dp_id, label, question, input_data, combo, dp_offset + idx) as write:
                        with evaluation_scope(self._tracker, dp_id, label, combo, self._manual,
                                              workers=self._sync_workers, unmetered=self._unmetered) as context:
                            start_time = time.monotonic()
                            if is_async:
                                actual_result = await self._invoke_agent(agent, input_data)
                            else:
                                actual_result = await context._run_sync(self._invoke_agent, agent, input_data)
                                if inspect.isawaitable(actual_result):
                                    actual_result = await actual_result
                            wall_clock = time.monotonic() - start_time
                            # Add back time saved by cache hits so latency
                            # reflects what a real (uncached) run would cost.
                            cached_latency = self._tracker.get_cached_latency(data_id=dp_id)
                            latency = wall_clock + cached_latency + context.cached_latency()
                        score = self._score_with_trace(write, dp_id, question, expected_answer, actual_result, latency, combo)
                    results[idx] = {"score": score, "latency": latency, "dp_id": dp_id}
                except Exception as e:
                    logger.warning(
                        "[%s] sample %d/%d error: %s", label, idx + 1, total, self._failure_message(combo, e)
                    )

        tasks = [
            _eval_single(i, inp, exp) for i, (inp, exp) in enumerate(iter(evaluation_tasks))
        ]
        await asyncio.gather(*tasks)

        scores: List[float] = []
        latencies: List[float] = []
        datapoint_ids: List[str] = []
        for r in results:
            if r is not None:
                scores.append(r["score"])
                latencies.append(r["latency"])
                datapoint_ids.append(r["dp_id"])

        return scores, latencies, datapoint_ids

    # ------------------------------------------------------------------
    # Token tracking via agentopt.proxy
    # ------------------------------------------------------------------

    @staticmethod
    def _observation_tokens(points):
        """Only scored cells contribute to a row. Search spend also includes failures."""
        inputs, outputs = {}, {}
        for point in points:
            for target, tokens in ((inputs, point.input_tokens), (outputs, point.output_tokens)):
                for model, count in tokens.items():
                    target[model] = target.get(model, 0) + count
        return inputs, outputs

    def _fetch_tokens_by_datapoint(
        self, datapoint_ids: List[str],
    ) -> Dict[str, Tuple[Dict[str, int], Dict[str, int]]]:
        """Return per-datapoint token usage as ``{dp_id: (input_tokens, output_tokens)}``."""
        result: Dict[str, Tuple[Dict[str, int], Dict[str, int]]] = {}
        for dp_id in datapoint_ids:
            if dp_id in self._manual:
                result[dp_id] = call_totals(self._measurements[dp_id], self._custom_prices)[:2]
                continue
            usage = self._tracker.get_usage(data_id=dp_id)
            result[dp_id] = self._split_tokens(usage)
        return result

    # ------------------------------------------------------------------
    # Combined objective (cost / latency weighted)
    # ------------------------------------------------------------------

    @property
    def _has_combined_objective(self) -> bool:
        """True when at least one of the cost/latency lambdas is nonzero."""
        return self.lambda_cost > 0.0 or self.lambda_latency > 0.0

    def _per_sample_costs(self, dp_ids: List[str]) -> List[Optional[float]]:
        """Look up per-datapoint cost from tracked tokens; ``None`` if unpriced."""
        if not dp_ids:
            return []
        by_dp = self._fetch_tokens_by_datapoint(dp_ids)
        return [self._datapoint_cost(dp_id, *by_dp[dp_id]) for dp_id in dp_ids]

    def _datapoint_cost(self, dp_id, inputs, outputs):
        calls = self._measurements.get(dp_id)
        if calls and (dp_id in self._manual or any(c.token_details for c in calls)):
            return call_totals(calls, self._custom_prices)[2]
        return compute_price(inputs, outputs, custom_prices=self._custom_prices) if inputs or outputs else None

    def _absorb_observations(
        self, latencies: List[float], costs: List[Optional[float]],
    ) -> None:
        """Update the running min/max with new samples."""
        if not self._has_combined_objective:
            return
        for lat in latencies:
            if lat is None or not math.isfinite(lat):
                continue
            if lat < self._latency_min:
                self._latency_min = lat
            if lat > self._latency_max:
                self._latency_max = lat
        for c in costs:
            if c is None or not math.isfinite(c):
                continue
            if c < self._cost_min:
                self._cost_min = c
            if c > self._cost_max:
                self._cost_max = c

    @staticmethod
    def _minmax_norm(value: Optional[float], lo: float, hi: float) -> float:
        """Min-max normalize to [0,1]; returns 0.0 if value/range is degenerate."""
        if value is None or not math.isfinite(value):
            return 0.0
        if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
            return 0.0
        return (value - lo) / (hi - lo)

    def _combined_objective(
        self, score: float, latency: float, cost: Optional[float],
    ) -> float:
        """Per-sample combined objective, computed against the current normalizer."""
        if not self._has_combined_objective:
            return score
        norm_lat = self._minmax_norm(latency, self._latency_min, self._latency_max)
        norm_cost = self._minmax_norm(cost, self._cost_min, self._cost_max)
        return (
            score
            - self.lambda_cost * norm_cost
            - self.lambda_latency * norm_lat
        )

    def _compute_objectives(
        self,
        scores: List[float],
        latencies: List[float],
        costs: List[Optional[float]],
    ) -> List[float]:
        """Vectorized per-sample combined objectives using current normalizer."""
        if not self._has_combined_objective:
            return list(scores)
        return [
            self._combined_objective(s, lat, c)
            for s, lat, c in zip(scores, latencies, costs)
        ]

    def _mean_objective(
        self,
        scores: List[float],
        latencies: List[float],
        costs: List[Optional[float]],
    ) -> Optional[float]:
        """Mean combined objective across samples, or ``None`` if no lambdas set."""
        if not self._has_combined_objective or not scores:
            return None
        objs = self._compute_objectives(scores, latencies, costs)
        return sum(objs) / len(objs)

    def _observe_combo(
        self,
        scores: List[float],
        latencies: List[float],
        dp_ids: List[str],
    ) -> List[Optional[float]]:
        """Fetch per-sample costs and absorb them into the running normalizer.

        Returns the per-sample costs aligned with ``scores`` / ``latencies``.
        Always returns a list (possibly all ``None`` if pricing is unavailable);
        selectors can cache it alongside scores/latencies for later objective
        recomputation when the normalizer changes.
        """
        costs = self._per_sample_costs(dp_ids)
        self._absorb_observations(latencies, costs)
        return costs

    def _recover_costs(self, result: ModelResult) -> List[Optional[float]]:
        """Reconstruct per-sample costs for a finalized result from its dp tokens."""
        return [
            dp.deployment_cost_usd if dp.calls or not (dp.input_tokens or dp.output_tokens) else compute_price(
                dp.input_tokens,
                dp.output_tokens,
                custom_prices=result._custom_prices,
            )
            for dp in result.datapoint_results
        ]

    def _finalize_combined_objectives(self, results: List[ModelResult]) -> None:
        """Recompute ``combined_objective`` on every result using all observed data.

        Selectors typically evaluate combos in arbitrary order. ``_build_combo_result``
        sets ``combined_objective`` against the normalizer at observation time;
        this pass rebuilds it against the **final** normalizer so that all
        results are ranked on a consistent scale.

        Idempotent and a no-op when no lambdas are configured.
        """
        if not self._has_combined_objective:
            return

        # Pass 1: absorb every result's samples so the normalizer reflects the
        # full set (cheap; observe_combo during search may have missed some
        # samples if a selector skipped it).
        cached: List[Tuple[ModelResult, List[float], List[float], List[Optional[float]]]] = []
        for r in results:
            if not r.datapoint_results:
                cached.append((r, [], [], []))
                continue
            scores = [dp.score for dp in r.datapoint_results]
            lats = [dp.latency_seconds for dp in r.datapoint_results]
            costs = self._recover_costs(r)
            self._absorb_observations(lats, costs)
            cached.append((r, scores, lats, costs))

        # Pass 2: recompute objectives against the now-final normalizer.
        for r, scores, lats, costs in cached:
            r.combined_objective = self._mean_objective(scores, lats, costs)

    # ------------------------------------------------------------------
    # Result helpers
    # ------------------------------------------------------------------

    def _make_result(self, *, combo: Optional[Dict[str, ModelCandidate]] = None, **kwargs: Any) -> ModelResult:
        """Create a :class:`ModelResult` with instance-level custom prices."""
        fields = configuration_fields(combo) if combo is not None else {}
        # Explicit null means a modern, model-only assignment. Legacy results
        # omitted this field and may still contain serialized pair labels.
        fields.setdefault("harnesses", None)
        result = ModelResult(**fields, **kwargs)
        result._custom_prices = self._custom_prices
        return result

    def _build_combo_result(
        self,
        combo_name: str,
        scores: List[float],
        latencies: List[float],
        dp_ids: List[str],
        costs: Optional[List[Optional[float]]] = None,
        attribute: str = "combination",
        is_best: bool = False,
        combo: Optional[Dict[str, ModelCandidate]] = None,
        *,
        datapoint_indices: Optional[List[int]] = None,
    ) -> ModelResult:
        """Build a :class:`ModelResult` and absorb the samples into the normalizer.

        Centralizes the boilerplate selectors share for end-of-search result
        construction. Computes accuracy, average latency, datapoint results,
        token totals, and (when ``lambda_cost``/``lambda_latency`` are set)
        the mean combined objective using the current running normalizer.

        ``costs`` may be passed if the selector already cached per-sample costs
        during search; otherwise they are looked up from the tracker.
        """
        accuracy, _ = self._compute_stats(scores)
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
        dp_results = (
            self._build_datapoint_results(scores, latencies, dp_ids, datapoint_indices=datapoint_indices)
            if dp_ids else []
        )
        input_tokens, output_tokens = self._observation_tokens(dp_results)
        if costs is None:
            costs = self._observe_combo(scores, latencies, dp_ids)
        else:
            self._absorb_observations(latencies, costs)
        combined = self._mean_objective(scores, latencies, costs)
        return self._make_result(
            combo=combo,
            model_name=combo_name,
            accuracy=accuracy,
            latency_seconds=avg_latency,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            attribute=attribute,
            is_best=is_best,
            datapoint_results=dp_results,
            combined_objective=combined,
        )

    def _build_datapoint_results(
        self, scores: List[float], latencies: List[float], datapoint_ids: List[str],
        *, datapoint_indices: Optional[List[int]] = None,
    ) -> List[DatapointResult]:
        """Build per-datapoint result objects with token attribution."""
        dp_tokens = self._fetch_tokens_by_datapoint(datapoint_ids)
        results: List[DatapointResult] = []
        for j, dp_id in enumerate(datapoint_ids):
            inp_tok, out_tok = dp_tokens.get(dp_id, ({}, {}))
            point = DatapointResult(
                datapoint_index=(int(dp_id.rsplit("::dp_", 1)[1]) - 1
                                 if datapoint_indices is None else datapoint_indices[j]),
                score=scores[j],
                latency_seconds=latencies[j],
                calls=self._measurements.get(dp_id, []),
                deployment_cost_usd=self._datapoint_cost(dp_id, inp_tok, out_tok),
                input_tokens=inp_tok,
                output_tokens=out_tok,
            )
            if self._sharing.questions_and_responses:
                pair = self._pending_text.get(dp_id)
                calls, events = self._pending_traces.get(dp_id, ([], []))
                if pair and pair[0] and (pair[1] is not None or events or calls):
                    point._shared_text = pair
                    point._transcript, point._workflow_trace = calls, events
            results.append(point)
        return results

    @staticmethod
    def _split_tokens(
        tokens: Dict[str, Tuple[int, int]],
    ) -> Tuple[Dict[str, int], Dict[str, int]]:
        """Split a per-model tokens dict into separate input/output dicts."""
        return (
            {k: v[0] for k, v in tokens.items()},
            {k: v[1] for k, v in tokens.items()},
        )

    @staticmethod
    def _find_best(results: List[ModelResult]) -> Optional[Tuple[str, float]]:
        """Find the best result.

        When any result has ``combined_objective`` set, picks the result with
        the highest combined objective (latency/cost tiebreakers within ties).
        Otherwise falls back to accuracy > latency > cost.
        """
        has_combined = any(r.combined_objective is not None for r in results)
        best = None
        best_primary = float("-inf")
        best_latency = float("inf")
        best_cost = float("inf")
        tol = 1e-9

        for r in results:
            if r.accuracy is None:
                continue
            primary = (
                r.combined_objective
                if has_combined and r.combined_objective is not None
                else r.accuracy
            )
            r_cost = r.price if r.price is not None else float("inf")
            if primary > best_primary + tol:
                best = r
                best_primary = primary
                best_latency = r.latency_seconds
                best_cost = r_cost
            elif (
                abs(primary - best_primary) <= tol
                and r.latency_seconds < best_latency - tol
            ):
                best = r
                best_primary = primary
                best_latency = r.latency_seconds
                best_cost = r_cost
            elif (
                abs(primary - best_primary) <= tol
                and abs(r.latency_seconds - best_latency) <= tol
                and r_cost < best_cost - tol
            ):
                best = r
                best_primary = primary
                best_latency = r.latency_seconds
                best_cost = r_cost

        return (best.model_name, best_primary) if best else None

    @staticmethod
    def _compute_stats(scores: List[float]) -> Tuple[float, float]:
        """Return (mean, sample_std) for a list of scores."""
        n = len(scores)
        if n == 0:
            return 0.0, 0.5
        mean = sum(scores) / n
        if n < 2:
            return mean, 0.5
        variance = sum((s - mean) ** 2 for s in scores) / (n - 1)
        return mean, math.sqrt(variance)

    @staticmethod
    def _compute_concurrency(max_concurrent: int, batch_size: int,) -> Tuple[int, int]:
        """Compute combo-level and datapoint-level concurrency limits.

        Splits ``max_concurrent`` into two tiers so the total number of
        in-flight API calls never exceeds the budget:

        * **Datapoint concurrency** (inner): how many datapoints within a
          single combo evaluate concurrently.  Set to
          ``min(max_concurrent, batch_size)`` — saturate the batch first.
        * **Combo concurrency** (outer): how many combos run in parallel.
          Set to ``max_concurrent // dp_concurrent`` — use remaining slots.

        The product ``n_combo * dp_concurrent <= max_concurrent`` always holds.

        Args:
            max_concurrent: Total concurrent API call budget across all
                combos and datapoints.
            batch_size: Number of datapoints to evaluate per combo in
                the current round.

        Returns:
            Tuple of ``(n_combo_parallel, dp_concurrent_per_combo)``.

        Examples:
            >>> BaseModelSelector._compute_concurrency(20, 5)
            (4, 5)   # 4 combos x 5 datapoints = 20 slots
            >>> BaseModelSelector._compute_concurrency(20, 100)
            (1, 20)  # batch is large, cap dp at 20, 1 combo at a time
            >>> BaseModelSelector._compute_concurrency(20, 1)
            (20, 1)  # 1 dp per combo, run 20 combos in parallel
        """
        if batch_size <= 0:
            return max(max_concurrent, 1), 1
        dp_concurrent = min(max(max_concurrent, 1), batch_size)
        n_combo = max(max_concurrent, 1) // dp_concurrent
        return n_combo, dp_concurrent

    @property
    def latest_results(self) -> Optional[SelectionResults]:
        """Independent snapshot of the latest update, or None before a run."""
        snapshot = self._latest_results
        return snapshot.model_copy(deep=True) if snapshot is not None else None

    def request_stop(self) -> None:
        """Stop cooperatively after the currently scheduled evaluation batch."""
        self._stop_requested.set()

    def _should_stop(self) -> bool:
        return self._stop_requested.is_set() or (
            self._external_stop_event is not None and self._external_stop_event.is_set()
        )

    def _selection_cost_so_far(self) -> Optional[float]:
        return self._cost_of_selection_records(self._records()[self._selection_record_offset:])

    @staticmethod
    def _charge_unknown(record) -> bool:
        return not record.cached and not getattr(record, "request_not_sent", False) and (
            getattr(record, "transport_charge_unknown", False) or getattr(record, "usage_unavailable", False)
        )

    def _live_unknown_charge_attempts(self) -> int:
        # Concurrent proxy sessions can move between active and archived
        # storage. Offsets into that combined view can miss late charges.
        self._unknown_charge_ids.update(self._unmetered)
        self._unknown_charge_ids.update(
            r.data_id for r in self._records()[self._selection_record_offset:] if self._charge_unknown(r)
        )
        return len(self._unknown_charge_ids)

    def _cost_of_selection_records(self, records) -> Optional[float]:
        # Use the same exact rates as checkpointed search. Rounding each
        # receipt to binary floats can make .01 + .06 fall below a .07 cap.
        inputs, outputs, explicit = Counter(), Counter(), Counter()
        details = defaultdict(Counter)
        for record in records:
            if record.cached or getattr(record, "request_not_sent", False):
                continue
            if getattr(record, "usage_unavailable", False):
                return None
            if getattr(record, "cost_usd", None) is not None:
                explicit[record.cost_usd] += 1
                continue
            inputs[record.model] += record.prompt_tokens
            outputs[record.model] += record.completion_tokens
            if getattr(record, "token_details", None):
                details[record.model].update(record.token_details)

        total = sum((Fraction(str(price)) * count for price, count in explicit.items()), Fraction())
        for model, tokens in inputs.items():
            charge = token_charge(model, tokens, outputs[model], details[model], self._custom_prices)
            if charge is None:
                return None
            total += charge
        return float(total)

    def _validate_budget_cost(self, cost: Optional[float]) -> None:
        if self._search_cost_limit is not None and (
            cost is None or not math.isfinite(cost) or cost < 0
        ):
            raise ValueError("Cannot enforce max_search_cost_usd without finite nonnegative prices; supply model_prices")

    def _search_budget_stop(self) -> Optional[str]:
        """Shared stopping guard for adaptive selectors with batch spending caps."""
        if self._should_stop():
            return "user_stopped"
        if self._search_cost_limit is not None:
            cost = self._selection_cost_so_far()
            self._validate_budget_cost(cost)
            if cost >= self._search_cost_limit:
                return "search_cost_budget"
        return None

    def _submission_matrix(self):
        # Gittins freezes its inputs when checkpointing. Use the axes that
        # were actually evaluated even if the caller later mutated its data.
        candidates = getattr(self, "_run_combos", None)
        dataset = getattr(self, "_run_dataset", self.dataset)
        return EvaluationMatrix(
            configurations=[
                MatrixConfiguration(
                    id=f"cfg-{i}",
                    **configuration_fields(combo, "roles"),
                )
                for i, combo in enumerate(candidates if candidates is not None else self._generate_combos(), 1)
            ],
            question_ids=[str(i) for i in range(len(dataset))],
            latency_metric="agent_runtime_with_cache_adjustment_seconds",
        )

    def failed_attempt_results(self):
        """Return a private failure-only snapshot if any attempts failed with text sharing enabled."""
        if not self._failed_answers:
            return None
        snapshot = SelectionResults(matrix=self._submission_matrix(), stop_reason="evaluation_failed")
        snapshot._share_text = True
        snapshot._run_id = self._submission_run_id
        snapshot._failed_answers = list(self._failed_answers)
        return snapshot

    def _queue_sdk_result(self, result, endpoint):
        from ..submission_client import submit_sdk_result
        try:
            submit_sdk_result(result, name=self._benchmark_name, endpoint=endpoint,
                              checkpoint=getattr(self, "checkpoint_path", None) is not None,
                              restored_only=0 < result.total_evaluations == getattr(self, "restored_cells", 0))
        except (OSError, ValueError, sqlite3.Error) as exc:
            logger.warning("Could not prepare submission: %s", exc)

    def _publish_update(self, result: SelectionResults, *, final: bool = False) -> SelectionResults:
        snapshot = result.model_copy(deep=True)
        snapshot.is_final = final
        if final:
            snapshot._run_id = self._submission_run_id
            snapshot._share_numbers = self._sharing.numerical_results
            snapshot._share_text = self._sharing.questions_and_responses
            snapshot.matrix = self._submission_matrix()
            snapshot._failed_answers = list(self._failed_answers)
        if not snapshot.stop_reason:
            snapshot.stop_reason = "completed" if final else "running"
        if final and self._should_stop():
            snapshot.stop_reason = "user_stopped"
        snapshot.total_evaluations = sum(len(r.datapoint_results) for r in snapshot.results)
        snapshot.selection_wall_time_seconds = time.monotonic() - self._selection_started
        snapshot.selection_cost = self._selection_cost_so_far()
        self._validate_budget_cost(snapshot.selection_cost)
        if self._search_cost_limit is not None:
            snapshot.search_cost_overshoot_usd = max(0.0, snapshot.selection_cost - self._search_cost_limit)
        self._latest_results = snapshot
        if self._headless_scores is not None and (best := snapshot.get_best()) is not None:
            from .score_history import ScoreCheckpoint
            for point in getattr(snapshot, "_history_prefix", ()):
                self._headless_scores[point.evaluations] = point
            self._headless_scores[snapshot.total_evaluations] = ScoreCheckpoint.from_snapshot(snapshot, best)
        if self._on_update is not None:
            # User code cannot mutate the stored snapshot or algorithm state.
            decision = self._on_update(snapshot.model_copy(deep=True))
            if not final and decision is False:
                self.request_stop()
        # Intermediate updates stay internal. The callback and latest_results
        # each receive a detached copy, as does the final select_best caller.
        return snapshot.model_copy(deep=True) if final else snapshot

    def _resolve_run_sharing(self):
        from ..sharing_preferences import choose_sharing
        from ..submission_client import https_endpoint

        endpoint = https_endpoint(self._submission_url) if self._submission_url else None
        choice = self._configured_sharing
        if choice is None:
            choice = choose_sharing(endpoint=endpoint, benchmark_name=self._benchmark_name) if endpoint else SharingOptions()
        return endpoint, choice

    def select_best(
        self, parallel: bool = False, max_concurrent: int = 20, *,
        on_update: Optional[Callable[[SelectionResults], Optional[bool]]] = None,
        stop_event: Optional[Event] = None, show_ui=None,
    ) -> SelectionResults:
        """Evaluate candidates and return a final result.

        ``on_update`` receives independent progress snapshots and a final
        snapshot. Returning False requests a stop. ``stop_event`` or
        :meth:`request_stop` can stop a run from another thread. A stop lets
        the current evaluation batch finish before returning; it does not
        cancel requests already scheduled. Read :attr:`latest_results` to
        inspect progress without a callback.
        """
        from ..visualization.live_pareto import local_desktop_available
        if show_ui is None:
            show_ui = local_desktop_available()
        if show_ui is not False:
            return self._run_window(show_ui, parallel, max_concurrent, on_update, stop_event)
        return self._select_with_tracking(parallel, max_concurrent, on_update, stop_event)

    def _run_window(self, show_ui, parallel, max_concurrent, on_update, stop_event, warm_start_max_concurrent=None):
        from threading import current_thread, main_thread
        from ..visualization import LiveParetoPlot
        if current_thread() is not main_thread():
            raise RuntimeError("The live UI must be opened on the main thread")
        # Resolve on the caller's terminal before creating an export directory or a worker.
        sharing = self._resolve_run_sharing()
        run_id = str(uuid4())
        export_dir = Path.home() / ".agentopt" / "runs" / run_id
        owns_view = show_ui is True
        if owns_view:
            mode = getattr(self, "objective_mode", "single")
            plot = LiveParetoPlot(output=export_dir / ("frontier.png" if mode == "multi" else "selection.png"),
                                  total_questions=len(self.dataset), objective_mode=mode,
                                  algorithm=self.algorithm_label,
                                  warm_total=len(self._all_combos()) * self.warm_size if hasattr(self, "warm_size") else None,
                                  stop_event=stop_event)
        elif isinstance(show_ui, LiveParetoPlot):
            plot = show_ui
            if stop_event is not None and stop_event is not plot.stop_event:
                raise ValueError("Use the same stop_event for the plot and selector")
        else:
            raise TypeError("show_ui must be a boolean or a LiveParetoPlot")
        try:
            external = _external_output.get()
            if external is None and not owns_view and plot.output is not None:
                external = plot.output.resolve().parent
            search = partial(self._select_with_tracking, run_sharing=sharing, run_id=run_id,
                             external_output=external, window=True)
            results = plot.run(self, parallel=parallel, max_concurrent=max_concurrent, on_update=on_update,
                               warm_start_max_concurrent=warm_start_max_concurrent, _search=search)
            if owns_view:
                output = export_dir / "results.json"
                plot.show_saved_results(output)
                plot.wait_for_close()
            return results
        finally:
            if owns_view:
                plot.plt.close(plot.figure)

    def _select_with_tracking(self, parallel, max_concurrent, on_update, stop_event, *, run_sharing=None, run_id=None,
                              external_output=None, window=False, **run_options):
        if not self._selection_lock.acquire(blocking=False):
            raise RuntimeError("This selector already has an active selection run")
        self._on_update = on_update
        self._external_stop_event = stop_event
        self._latest_results = None
        self._failed_answers.clear()
        tracker_start_attempted = False
        trace_dir = None
        try:
            # A fully restored checkpoint skips agent construction and execution.
            for candidate in itertools.chain.from_iterable(self._models.values()):
                _validate_bound_identity(candidate)
            endpoint, self._sharing = run_sharing or self._resolve_run_sharing()
            share_remotely = endpoint and (self._sharing.numerical_results or self._sharing.questions_and_responses)
            if share_remotely:
                from ..submission_outbox import resume_pending
                resume_pending()
            self._submission_run_id = run_id or str(uuid4())
            external = external_output or _external_output.get()
            run_dir = external or Path.home() / ".agentopt" / "runs" / self._submission_run_id
            mode = getattr(self, "objective_mode", "single")
            if not window and external is None and mode == "single":
                self._headless_scores = {}
            trace_dir = run_dir / "traces"
            if external is not None:
                # Custom output directories may be reused across runs.
                trace_dir = trace_dir / self._submission_run_id
            trace_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
            self._trace_directory = trace_dir
            self._selection_started = time.monotonic()
            if self._tracker is None:
                self._tracker = LLMTracker()
            tracker_start_attempted = True
            self._tracker.start()
            self._selection_record_offset = len(self._tracker.get_records())
            self._unknown_charge_ids = set()
            # The event loop waits for all default-executor threads at shutdown.
            # Own these workers so cancellation can leave a blocked call behind.
            self._sync_workers = ThreadPoolExecutor(thread_name_prefix="agentopt-evaluation")
            try:
                result = self._run_selection(parallel, max_concurrent, **run_options)
                # Read the ledger before stop() archives tracker sessions.
                final = self._publish_update(result, final=True)
            except Exception:
                # Without a journal even successful siblings in an interrupted
                # parallel batch may not have reached the last published snapshot.
                completed = getattr(self, "_completed_cells", ())
                if completed:
                    partial = {"stop_reason": "evaluation_failed", "matrix": self._submission_matrix().model_dump(),
                               "cells": [{"configuration_id": f"cfg-{arm + 1}", "charge": charge,
                                          "datapoint": dp.model_dump(mode="json")}
                                         for arm, (dp, _, charge) in completed]}
                    save_json(trace_dir.parent / f"partial-{self._submission_run_id}.json", partial)
                if share_remotely and self._failed_answers:
                    self._queue_sdk_result(self.failed_attempt_results(), endpoint)
                raise
            if share_remotely:
                self._queue_sdk_result(final, endpoint)
            if external is None:
                save_json(run_dir / "results.json", final.model_dump(mode="json"))
                if not window:
                    from ..visualization import LiveParetoPlot
                    chart = LiveParetoPlot(total_questions=len(final.matrix.question_ids), objective_mode=mode,
                                           algorithm=self.algorithm_label,
                                           output=run_dir / ("frontier.png" if mode == "multi" else "selection.png"),
                                           show_window=False)
                    try:
                        chart._score_history = list((self._headless_scores or {}).values())
                        chart.update(final)
                    finally:
                        chart.plt.close(chart.figure)
            print(f"Run folder: {run_dir}", flush=True)
            return final
        except BaseException:
            if trace_dir is not None and next(trace_dir.glob("*.jsonl"), None) is not None:
                print(f"Run folder: {run_dir}", file=sys.stderr, flush=True)
            raise
        finally:
            try:
                if self._sync_workers is not None:
                    self._sync_workers.shutdown(wait=False, cancel_futures=True)
                    self._sync_workers = None
                if tracker_start_attempted:
                    self._tracker.stop()
            finally:
                self._headless_scores = None
                self._on_update = None
                self._external_stop_event = None
                self._stop_requested.clear()
                self._manual.clear()
                self._measurements.clear()
                self._unmetered.clear()
                self._pending_text.clear()
                self._pending_traces.clear()
                self._selection_lock.release()

    @abstractmethod
    def _run_selection(
        self, parallel: bool = False, max_concurrent: int = 20,
    ) -> SelectionResults:
        """Subclass hook — implement the actual selection algorithm."""
        ...
