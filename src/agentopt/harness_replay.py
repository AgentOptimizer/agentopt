"""Local ALE-CLI model × harness selection. Run with python -m agentopt.harness_replay."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
from threading import Event
from uuid import uuid4

from .harness import HARNESS_FIELDS, ModelHarnessPair
from .model_selection.base import DatapointResult, save_json
from .model_selection.gittins import GittinsModelSelector
from .visualization.live_pareto import LiveParetoPlot

# The released ALE-CLI matrices contain one final scored run per pair and task.
# Other releases need different missing-data, acquisition-cost and timing rules.
_FILES = ("metadata.json", "configs.json", "questions.json", "accuracy_matrix.csv",
          "cost_matrix_usd.csv", "latency_matrix_seconds.csv")
_SETTINGS = {"format": "ale-cli-replay-v1", "seed": 42, "batch_size": 4}


def _pair(value):
    """Decode explicit field sequences only. Pair objects are also strings."""
    if isinstance(value, ModelHarnessPair):
        return value
    if not isinstance(value, (list, tuple)) or len(value) not in (2, 4):
        raise ValueError("Expected a model and harness pair")
    return ModelHarnessPair(*value)


def _pair_coordinates(pairs):
    """Keep the v1 [model, harness] wire format for existing ALE checkpoints."""
    return [[p.model, p.harness] if p.harness_version is None and p.harness_config_id is None
            else [p.model, p.harness, p.harness_version, p.harness_config_id] for p in pairs]


def _history_pair(result):
    """Preserve the two-key history for existing data, including optional identity fields when present."""
    fields = {"model": result.combo["pair"], "harness": result.harnesses["pair"]}
    if result.harness_versions:
        fields["harness_version"] = result.harness_versions["pair"]
    if result.harness_config_ids:
        fields["harness_config_id"] = result.harness_config_ids["pair"]
    return fields


@dataclass(frozen=True)
class AleData:
    pairs: tuple[ModelHarnessPair, ...]
    tasks: tuple[str, ...]
    rows: dict[ModelHarnessPair, tuple[tuple[float, float, float], ...]]
    digest: str
    source: str

    def harnesses(self, model):
        return [p.harness for p in self.pairs if p.model == model]


def _label(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a non-empty ALE-CLI identifier")
    return value


def load_ale(directory: Path) -> AleData:
    files = {name: (directory / name).read_bytes() for name in _FILES}
    try:
        return _parse_ale(files)
    except (KeyError, TypeError, AttributeError, csv.Error) as exc:
        raise ValueError("Invalid ALE-CLI metadata, configuration or task schema") from exc


def _parse_ale(files):
    meta, configs, questions = (json.loads(files[name]) for name in _FILES[:3])
    if meta.get("benchmark") != "ALE-CLI":
        raise ValueError("Choose the ALE-CLI data directory")
    names = [_label(c["model_name"]) for c in configs]
    identities = (row["config"] for row in configs)
    pairs = tuple(ModelHarnessPair(c["model"], c["harness"], c.get("harness_version"),
                                   c.get("harness_config_id")) for c in identities)
    tasks = tuple(_label(q["task_id"]) for q in questions.values())
    if (not pairs or not tasks or len(set(names)) != len(names) or len(set(pairs)) != len(pairs)
            or len(set(tasks)) != len(tasks) or meta["shape"] != [len(pairs), len(tasks)]):
        raise ValueError("Duplicate or missing ALE-CLI configurations or tasks")

    def matrix(filename):
        reader = csv.reader(io.StringIO(files[filename].decode("utf-8-sig")))
        if next(reader, None) != ["model_name", *questions]:
            raise ValueError(f"Task columns do not match questions.json in {filename}")
        values = []
        for name in names:
            row = next(reader, [])
            if len(row) != len(tasks) + 1 or row[0] != name:
                raise ValueError(f"Expected one complete row for {name} in {filename}")
            numbers = []
            for task, raw in zip(tasks, row[1:]):
                value = float(raw) if raw.strip() else math.nan
                if not math.isfinite(value) or value < 0 or (filename == "accuracy_matrix.csv" and value > 1):
                    raise ValueError(f"Invalid or missing value in {filename}: {name}, {task}")
                numbers.append(value)
            values.append(numbers)
        if next(reader, None) is not None:
            raise ValueError(f"Unexpected extra row in {filename}")
        return values

    matrices = [matrix(filename) for filename in _FILES[3:]]
    rows = {pair: tuple(zip(*(matrix[i] for matrix in matrices))) for i, pair in enumerate(pairs)}
    digest = hashlib.sha256(b"\0".join(files.values())).hexdigest()
    return AleData(pairs, tasks, rows, digest, _label(meta["source"]))


def candidates(data, pairs):
    """Keep source order independent of the order in which the user clicks."""
    selected = set()
    for value in pairs:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            # CLI --pair has no version or profile. Never guess if multiple rows match.
            found = [p for p in data.pairs if (p.model, p.harness) == tuple(value)]
            if len(found) > 1:
                raise ValueError("Multiple measured variants match this pair. Use --pick to select one.")
            if found:
                selected.add(found[0])
                continue
        selected.add(_pair(value))
    if not selected or not selected.issubset(data.pairs):
        raise ValueError("Select at least one measured ALE-CLI model and harness pair")
    return tuple(pair for pair in data.pairs if pair in selected)


@dataclass(frozen=True)
class ReplayPlan:
    pairs: tuple[ModelHarnessPair, ...]
    coverage: int = 100
    prefix: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "pairs", tuple(map(_pair, self.pairs)))


def resume_plan(data, path):
    """A checkpoint contains coordinates, never user-provided scores or prices."""
    try:
        doc = json.loads(path.read_bytes())
        pairs = tuple(map(_pair, doc["pairs"]))
        measured = candidates(data, pairs)
        coverage = doc["coverage"]
        prefix = tuple(map(tuple, doc["order"]))
        if (doc["settings"] != _SETTINGS or doc["data_sha256"] != data.digest
                or pairs != measured or type(coverage) is not int or not 1 <= coverage <= 100
                or len(set(prefix)) != len(prefix) or len(prefix) > math.ceil(coverage / 100 * len(pairs) * len(data.tasks))
                or any(type(a) is not int or type(q) is not int or not 0 <= a < len(pairs)
                       or not 0 <= q < len(data.tasks) for a, q in prefix)):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid checkpoint or changed ALE-CLI data. Start a new replay.") from exc
    return ReplayPlan(measured, coverage, prefix)


class _OfflineLedger:
    """Gittins reads an initial call cursor. An offline run has no HTTP sessions."""

    @staticmethod
    def get_records():
        return ()


class _ReplaySelector(GittinsModelSelector):
    """Use the existing search policy and live callbacks without starting a provider or uploader."""

    def __init__(self, data, plan, folder, *, delay=0):
        self.data = data
        self.plan = plan
        self.folder = folder
        self.delay = delay
        self.order = []
        self.frames = []
        if type(plan.coverage) is not int or not 1 <= plan.coverage <= 100:
            raise ValueError("Coverage must be an integer percentage from 1 to 100")
        if candidates(data, plan.pairs) != plan.pairs:
            raise ValueError("Use the measured pairs in dataset order")
        # One categorical choice per measured pair. Never cross the two columns.
        super().__init__(models={"pair": list(plan.pairs)}, dataset=[(t, None) for t in data.tasks],
                         agent=dict, eval_fn=float, tracker=_OfflineLedger(), checkpoint_path=None,
                         objective_mode="multi", batch_size=_SETTINGS["batch_size"], seed=_SETTINGS["seed"],
                         observation_budget_fraction=plan.coverage / 100)

    async def _evaluate_cell(self, arm, question, agent, parallel):
        cell = (arm, question)
        i = len(self.order)
        if i < len(self.plan.prefix) and self.plan.prefix[i] != cell:
            raise ValueError("The search order changed. Start a new replay.")
        self.order.append(cell)
        score, cost, seconds = self.data.rows[self._run_combos[arm]["pair"]][question]
        point = DatapointResult(datapoint_index=question, score=score, latency_seconds=seconds,
                                deployment_cost_usd=cost)
        return point, cost, cost

    def _should_stop(self):
        # Reconstruct the saved prefix before acting on a new stop request.
        return len(self.order) >= len(self.plan.prefix) and super()._should_stop()

    def _publish_update(self, result, *, final=False):
        result.is_final = final
        result.selection_cost = self._selection_cost_so_far()
        count = len(self.order)
        if final and count < len(self.plan.prefix):
            raise ValueError("Search ended before the saved progress could be reconstructed")
        if (not final and result.stop_reason == "warming_up" and count % self.batch_size
                and count != len(self.plan.prefix)):
            return result
        new_count = not self.frames or self.frames[-1]["evaluated"] != count
        # Keep compact replay history readable by the original desktop client.
        self.frames.append({"evaluated": count, "historical_spend_usd": result.selection_cost,
                            "phase": result.stop_reason,
                            "recommended": [_history_pair(r) for r in result.recommendations]})
        if count < len(self.plan.prefix):
            return result
        # Save a full batch before presenting it. Restoring reads the immutable
        # source in deterministic order and suppresses historical animation.
        if new_count:
            save_json(self.folder / "checkpoint.json", {
                "settings": _SETTINGS, "data_sha256": self.data.digest, "pairs": _pair_coordinates(self.plan.pairs),
                "coverage": self.plan.coverage, "order": self.order,
            })
        if self._on_update is not None:
            if self._on_update(result.model_copy(deep=True)) is False and not final:
                self.request_stop()
            if not final and self.delay:
                self._external_stop_event.wait(self.delay)
        return result

    def search(self, *, on_update=None, stop_event=None, **_):
        # The normal SDK entry point also opens a tracker, traces and sharing
        # preferences. Only the serial selection loop is needed for a replay.
        self._on_update = on_update
        self._external_stop_event = stop_event or Event()
        result = self._run_selection(parallel=False)
        return self._publish_update(result, final=True)


def replay(data, plan, runs_dir, *, show_window=True, on_update=None):
    folder = runs_dir / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
    delay = min(.45, 2 / len(plan.pairs)) if show_window and plan.pairs else 0
    selector = _ReplaySelector(data, plan, folder, delay=delay)
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Offline ALE-CLI replay (no API calls or uploads): {folder}", flush=True)
    title = "ALE-CLI · Model × Harness · Offline replay"
    if plan.coverage < 100:
        title += f" · {plan.coverage}% cell limit"
    plot = LiveParetoPlot(total_questions=len(data.tasks), total_combinations=len(plan.pairs),
                          warm_total=selector.warm_size * len(plan.pairs), score_bounds=selector.score_bounds,
                          title=title,
                          algorithm="CC-Gittins", offline_replay=True, show_window=show_window,
                          output=folder / "frontier.png")
    try:
        if show_window:
            result = plot.run(selector, parallel=False, _search=selector.search, on_update=on_update)
        else:
            result = selector.search(on_update=on_update)
            plot.update(result)
        save_json(folder / "results.json", {
            "benchmark": "ALE-CLI", "mode": "offline", "source": data.source,
            "data_sha256": data.digest, "settings": _SETTINGS, "pairs": _pair_coordinates(plan.pairs),
            "task_ids": data.tasks, "coverage_limit_percent": plan.coverage,
            "restored_cells": len(plan.prefix), "total_evaluations": result.total_evaluations,
            "stop_reason": result.stop_reason, "historical_spend_usd": result.selection_cost,
            "new_api_spend_usd": 0, "cost_unit": "USD per task", "latency_scope": "agent_seconds",
            "recommendations": [r.model_dump(exclude_none=True) for r in result.recommendations],
            "results": [
                r.model_dump(exclude_none=True, include={
                    "combo": True, **dict.fromkeys(HARNESS_FIELDS, True),
                    "accuracy": True, "latency_seconds": True,
                    "datapoint_results": {"__all__": {"score", "datapoint_index",
                                                      "latency_seconds", "deployment_cost_usd"}},
                }) for r in result.results
            ],
            "updates": selector.frames,
        })
        if show_window:
            plot.show_saved_results(folder / "results.json")
            plot.wait_for_close()
        return folder
    finally:
        plot.plt.close(plot.figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay ALE-CLI locally with no model calls or uploads.")
    default_data = Path(__file__).resolve().parents[3] / "agentopt-research/data/finding_the_right_fit/ale_cli"
    parser.add_argument("--data-dir", type=Path, default=os.getenv("AGENTOPT_ALE_DIR", default_data),
                        help="Directory containing the ALE-CLI matrices and configs.json")
    parser.add_argument("--runs-dir", type=Path, default=Path.home() / ".agentopt/replays/ale-cli")
    parser.add_argument("--no-window", action="store_true", help="Run without the picker or live window")
    parser.add_argument("--coverage", type=int, choices=(10, 30, 50, 100),
                        help="Percent of configuration–task cells to evaluate (default 100, or the saved limit)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pick", action="store_true", help="Choose pairs and coverage in a setup window")
    mode.add_argument("--pair", nargs=2, metavar=("MODEL", "HARNESS"), action="append",
                      help="Start with these measured pairs (repeat for more)")
    mode.add_argument("--resume", type=Path, help="Continue from a replay checkpoint.json")
    args = parser.parse_args(argv)
    if args.pick and (args.no_window or args.coverage is not None):
        parser.error("--pick requires a desktop and sets coverage in the picker")
    if not args.data_dir.is_dir():
        parser.error(f"ALE-CLI data not found at {args.data_dir}. Pass --data-dir PATH.")
    try:
        data = load_ale(args.data_dir)
        if args.resume:
            saved = resume_plan(data, args.resume)
            if args.coverage and args.coverage < saved.coverage:
                parser.error("A resumed replay cannot lower the coverage limit")
            plan = ReplayPlan(saved.pairs, args.coverage or saved.coverage, saved.prefix)
        elif args.pick:
            from .visualization.harness_picker import choose_plan
            plan = choose_plan(data, args.runs_dir)
            if plan is None:
                return
        else:
            pairs = candidates(data, args.pair) if args.pair else data.pairs
            plan = ReplayPlan(pairs, args.coverage or 100)
        replay(data, plan, args.runs_dir, show_window=not args.no_window)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
