"""Compact, observation-time records for the single-objective quality chart."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RankScore:
    model_name: str
    mean: float
    samples: int
    sd: float | None

    # CC-Gittins' reporting scale (beta=1), independent of the ranking penalty.
    @property
    def lower(self):
        return None if self.sd is None else self.mean - self.sd

    @property
    def upper(self):
        return None if self.sd is None else self.mean + self.sd


@dataclass(frozen=True)
class ScoreCheckpoint:
    evaluations: int
    first: RankScore
    second: RankScore | None

    @classmethod
    def from_snapshot(cls, snapshot, best):
        candidates = getattr(snapshot, "recommendations", ())
        winner = next((c for c in candidates if c.model_name == best.model_name), best)
        second = getattr(snapshot, "_runner_up", None)
        if not hasattr(snapshot, "recommendations"):
            from .base import BaseModelSelector
            others = [r for r in snapshot.results if r.model_name != best.model_name]
            ranked = BaseModelSelector._find_best(others)
            if ranked is not None:
                second = next(r for r in others if r.model_name == ranked[0])

        def score(candidate):
            count = getattr(candidate, "observed_samples", None)
            if count is None:
                count = len(candidate.datapoint_results)
            sd = (getattr(candidate, "accuracy_std", None)
                  if getattr(snapshot, "estimates_full_dataset_score", False) else None)
            return RankScore(candidate.model_name, candidate.accuracy, count, sd)

        return cls(snapshot.total_evaluations, score(winner), score(second) if second is not None else None)
