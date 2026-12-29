"""Candidates for searching (model, harness) pairs.

A *harness* is the agent framework around a model (Claude Code, Codex CLI,
Gemini CLI, ...). To search over pairs with the existing selectors, each pair
is one candidate. A :class:`ModelHarnessPair` is a ``str`` of the form
``"<model> @ <harness>"``, so labels, checkpoints, JSON output and the search
itself work unchanged and every pair has a unique label. The agent can read
``pair.model`` and ``pair.harness`` (or call :func:`split_pair` on a label).

Prices and token counts come from the model actually called, never from the
harness name, so harness names never enter pricing.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Tuple

SEPARATOR = " @ "


class ModelHarnessPair(str):
    """One (model, harness) candidate, usable anywhere a model string is."""

    model: str
    harness: str

    def __new__(cls, model: str, harness: str) -> "ModelHarnessPair":
        for name, value in (("model", model), ("harness", harness)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
            if SEPARATOR.strip() in value:
                raise ValueError(f"{name} {value!r} must not contain '@'")
        pair = super().__new__(cls, f"{model}{SEPARATOR}{harness}")
        pair.model = model
        pair.harness = harness
        return pair

    def __reduce__(self):
        return (ModelHarnessPair, (self.model, self.harness))

    def __deepcopy__(self, memo):
        return ModelHarnessPair(self.model, self.harness)

    def __copy__(self):
        return ModelHarnessPair(self.model, self.harness)


def model_harness_pairs(compatible: Mapping[str, Iterable[str]]) -> List[ModelHarnessPair]:
    """Build only the valid pairs from ``{harness: [compatible models]}``.

    Pairs are returned in the mapping's order, harness by harness. A model
    listed twice under one harness is kept once. Raises ``ValueError`` if a
    harness has no models or the mapping is empty. A single model name may be
    given instead of a list: ``{"codex-cli": "gpt-4o"}``.
    """
    if not compatible:
        raise ValueError("compatible must map at least one harness to its models")
    pairs: List[ModelHarnessPair] = []
    seen = set()
    for harness, models in compatible.items():
        if isinstance(models, str):
            models = [models]  # a single model name, not a list of characters
        else:
            try:
                models = list(models)
            except TypeError:
                raise ValueError(f"models for harness {harness!r} must be a model name or a list of model names") from None
        if not models:
            raise ValueError(f"harness {harness!r} has no compatible models")
        for model in models:
            pair = ModelHarnessPair(model, harness)
            if str(pair) not in seen:
                seen.add(str(pair))
                pairs.append(pair)
    return pairs


def split_pair(label: str) -> Tuple[str, str]:
    """Split a ``"<model> @ <harness>"`` label (for example from results) into its parts."""
    model, separator, harness = str(label).partition(SEPARATOR)
    if not separator or not model or not harness:
        raise ValueError(f"{label!r} is not a '<model> @ <harness>' label")
    return model, harness


def model_of(label: str) -> str:
    """Return the model name of a candidate: the model part of a pair, or a plain model unchanged."""
    if isinstance(label, ModelHarnessPair):
        return label.model
    text = str(label)
    if SEPARATOR in text:
        return split_pair(text)[0]
    return text


def pair_fields(combo: Mapping[str, str]) -> Dict[str, Dict[str, Optional[str]]]:
    """Turn a result combination into separate model and harness fields.

    Returns ``{role: {"model": ..., "harness": ...}}`` for display or export.
    Roles that use a plain model (no harness) get ``"harness": None``, so
    workflows can mix plain models and model-harness pairs.
    """
    fields: Dict[str, Dict[str, Optional[str]]] = {}
    for role, label in combo.items():
        if isinstance(label, ModelHarnessPair) or SEPARATOR in str(label):
            model, harness = split_pair(label)
            fields[role] = {"model": model, "harness": harness}
        else:
            fields[role] = {"model": str(label), "harness": None}
    return fields
