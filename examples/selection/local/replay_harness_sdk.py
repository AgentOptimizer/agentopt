"""Replay local model–harness attempts without contacting a model or submitting data.

Run from the repository root after installing the SDK:
    python examples/selection/local/replay_harness_sdk.py tests/fixtures/frontier_opencode.json

Also reads the FrontierHarness / HarnessTax experiment NPZ format. The score
and cost arrays share (configuration, attempt) axes. Each labels row contains
model ID, harness, version, config ID. Questions are unique attempt IDs.
Run this command in its own process. It temporarily replaces the SDK evaluation
timer so tied scores use recorded latency instead of local replay speed.
"""

import argparse
import json
import math
import random
import sys
from contextlib import contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from agentopt import ModelSelector, adapter_pair
from agentopt.model_selection import base
from agentopt.model_selection.gittins_statistics import raw_pareto_front_indices
from agentopt.workflow_trace import existing_output_directory


def load_panel(path):
    """Require common attempts and known USD for every candidate, including failures."""
    if path.suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not rows:
            raise ValueError("No FrontierHarness attempts")
        questions = list(rows[0]["attempts"])
        if any(row["attempts"].keys() != rows[0]["attempts"].keys() for row in rows):
            raise ValueError("All candidates must use the same attempt IDs")
        labels = []
        for row in rows:
            harness = row["config"]["harness"]
            if harness == "opencode-2.2.7":
                harness = "opencode"
            labels.append((row["model_id"], harness, row["harness_version"], ""))
        score = np.array([[r["attempts"][q][0] for q in questions] for r in rows], dtype=float)
        cost = np.array([[r["attempts"][q][1] for q in questions] for r in rows], dtype=float)
        latency = np.array([[r["attempts"][q][2] for q in questions] for r in rows], dtype=float)
    else:
        with np.load(path, allow_pickle=False) as data:
            if data["labels"].ndim != 2 or data["questions"].ndim != 1:
                raise ValueError("Expected one label row per candidate and a vector of attempt IDs")
            labels = [tuple(row) for row in data["labels"].tolist()]
            questions = data["questions"].tolist()
            score, cost = data["score"].astype(float), data["cost"].astype(float)
            latency = data["latency"].astype(float) if "latency" in data else None
    if (not score.size or score.shape != (len(labels), len(questions)) or score.shape != cost.shape
            or len(set(labels)) != len(labels) or len(set(questions)) != len(questions)
            or any(len(row) != 4 or not all(isinstance(x, str) for x in row) for row in labels)):
        raise ValueError("Expected aligned score/cost matrices with unique labels and attempt IDs")
    if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
        raise ValueError("Scores must be finite and in [0, 1]")
    if not np.isfinite(cost).all() or (cost < 0).any():
        raise ValueError("Every attempt must have a known nonnegative USD cost")
    if latency is not None and (latency.shape != score.shape or not np.isfinite(latency).all() or (latency < 0).any()):
        raise ValueError("Latency must be aligned, finite and nonnegative")
    return labels, score, cost, latency


class _OfflineTracker:
    """Archived charges are reported explicitly. Never install provider hooks."""

    seconds = 0.0

    def monotonic(self):
        return self.seconds

    def start(self):
        pass

    def stop(self):
        pass

    def track(self, data_id, combo_id):
        return nullcontext()

    def get_records(self):
        return []

    def get_usage(self, data_id=None, combo_id=None):
        return {}

    def get_cached_latency(self, data_id):
        return 0.0


class _History:
    def __init__(self, label, score, cost, latency, clock):
        _, self.harness, version, config = label
        self.harness_version = version or None
        self.harness_config_id = config or None
        self.score, self.cost = score, cost
        self.latency, self.clock = latency, clock

    async def run(self, model, question, context):
        i = int(question)
        context.report_usage("archive", model=model, cost_usd=float(self.cost[i]))
        if self.latency is not None:
            self.clock.seconds += float(self.latency[i])
        return float(self.score[i])


def _coverage(points, ids):
    """Affine hypervolume with reference cost 1.05 × worst arm mean."""
    reference = 1.05 * points[:, 1].max() or 1.0

    def area(rows):
        ordered = rows[np.argsort(rows[:, 0])]
        widths = np.diff(np.r_[0.0, ordered[:, 0]])
        heights = np.maximum.accumulate(1 - ordered[::-1, 1] / reference)[::-1]
        return float(widths @ heights)

    total = area(points)
    return min(1.0, area(points[ids]) / total) if total else None


@contextmanager
def _bayesian_seed(seed):
    # BO shuffles its initial pool with Python random and fits on CPU with Torch.
    import torch

    state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(seed)
            torch.default_generator.manual_seed(seed)
            yield
    finally:
        random.setstate(state)


def replay(path, method="gittins", mode=None, fraction=0.5, seed=0):
    if mode is None:
        mode = "single" if method in {"ucb", "bayesian"} else "multi"
    labels, score, cost, latency = load_panel(path)
    arms, questions = score.shape
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    limit = math.ceil(fraction * score.size)
    options = dict(seed=seed, observation_budget_fraction=fraction)
    if method == "gittins":
        batch = 4 if questions >= 40 else max(1, questions // 10)
        options.update(batch_size=batch, checkpoint_path=None)
    elif method == "bayesian":
        # BO rounds up to whole configurations and needs at least two if available.
        count = limit // questions
        if count < min(2, arms):
            raise ValueError("Insufficient budget for Bayesian initialization")
        options = dict(sample_fraction=(count - 0.5) / arms)

    tracker = _OfflineTracker()
    pairs = [adapter_pair(row[0], _History(row, score[i], cost[i], None if latency is None else latency[i], tracker))
             for i, row in enumerate(labels)]
    selector = ModelSelector(
        method=method, objective_mode=mode, models={"solver": pairs},
        dataset=[(str(i), None) for i in range(questions)], eval_fn=lambda _, answer: answer,
        tracker=tracker, upload=False, **options,
    )
    rng = _bayesian_seed(seed) if method == "bayesian" else nullcontext()
    # UCB and BO break score ties by latency before cost. Isolate the SDK's
    # evaluation clock so local lookup speed cannot determine the winner.
    with (rng, TemporaryDirectory() as tmp, existing_output_directory(tmp),
          patch.object(base, "time", tracker), redirect_stdout(sys.stderr)):
        # A sampled configuration reveals every attempt. Batch these reads
        # to avoid copying a full progress snapshot after each cell.
        result = selector.select_best(
            parallel=method == "random_configurations",
            max_concurrent={"ucb": 4, "random_configurations": 20}.get(method, 1),
            show_ui=False,
        )

    def index(row):
        return labels.index((row.combo["solver"], row.harnesses["solver"],
                             (row.harness_versions or {}).get("solver", ""),
                             (row.harness_config_ids or {}).get("solver", "")))

    observed = set()
    for row in result.results:
        i = index(row)
        for cell in row.datapoint_results:
            key = (i, cell.datapoint_index)
            if (key in observed or score[key] != cell.score or cell.deployment_cost_usd is None
                    or not math.isclose(cost[key], cell.deployment_cost_usd, abs_tol=1e-12)):
                raise RuntimeError(f"Replay mismatch at {key}")
            observed.add(key)
    spent = math.fsum(cost[key] for key in observed)
    if (len(observed) != result.total_evaluations or len(observed) > limit or result.selection_cost is None
            or not math.isclose(spent, result.selection_cost, abs_tol=1e-9)):
        raise RuntimeError("SDK evaluation count or cost disagrees with the archived observations")

    recommended = result.recommendations if hasattr(result, "recommendations") else [result.get_best()]
    if not recommended or any(row is None for row in recommended):
        raise ValueError("No recommendation at this budget")
    ids = [index(row) for row in recommended]
    truth = np.column_stack([score.mean(axis=1), cost.mean(axis=1)])
    frontier = raw_pareto_front_indices(truth) if mode == "multi" else np.flatnonzero(truth[:, 0] == truth[:, 0].max())
    full_usd = math.fsum(cost.flat)
    summary = {
        "method": method, "mode": mode, "seed": seed, "evaluation_limit": limit,
        "latency_source": "archive" if latency is not None else "unavailable",
        "evaluations": len(observed), "historical_usd": spent,
        "exhaustive_evaluations": score.size, "exhaustive_usd": full_usd,
        "saved_usd_fraction": 1 - spent / full_usd if full_usd else None,
        "saved_evaluation_fraction": 1 - len(observed) / score.size,
        "score_regret": float(truth[:, 0].max() - truth[ids, 0].max()),
        "hv_ratio": _coverage(truth, ids) if mode == "multi" else None,
        "exhaustive_labels": [labels[i] for i in frontier],
        "recommendations": [
            {"label": labels[i], "estimated_score": row.accuracy,
             "full_score": float(truth[i, 0]), "full_mean_usd": float(truth[i, 1])}
            for i, row in zip(ids, recommended)
        ],
    }
    if method == "bayesian":
        summary["configurations_after_initialization"] = max(0, len(observed) // questions - 4)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--method", default="gittins",
                        choices=["gittins", "random_questions", "random_configurations", "ucb", "bayesian"])
    parser.add_argument("--mode", choices=["single", "multi"])
    parser.add_argument("--fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    print(json.dumps(replay(**vars(parser.parse_args())), indent=2, allow_nan=False))
