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

from typing import Dict, Iterable, List, Mapping, Tuple

SEPARATOR = " @ "


class ModelHarnessPair(str):
    """One (model, harness) candidate, usable anywhere a model string is."""

    _identity_fields = ("model", "harness", "harness_version", "harness_config_id")
    __slots__ = (*_identity_fields, "_adapter")
    model: str
    harness: str
    harness_version: str | None
    harness_config_id: str | None

    def __new__(cls, model: str, harness: str, harness_version: str | None = None,
                harness_config_id: str | None = None) -> "ModelHarnessPair":
        from .submission_format import public_name, public_identifier

        fields = dict(model=model, harness=harness, harness_version=harness_version,
                      harness_config_id=harness_config_id)
        for name, value in fields.items():
            if value is None and name in ("harness_version", "harness_config_id"):
                continue
            if type(value) is not str or not value.strip() or not value.isprintable() or value.strip() != value:
                raise ValueError(f"{name} must be a nonempty, trimmed, printable string")
            if len(value) > 200:
                raise ValueError(f"{name} must be at most 200 characters")
            if "@" in value:
                raise ValueError(f"{name} must not contain '@'")
            if not public_name(value):
                raise ValueError(f"Use a public {name} identifier without credentials")
            if name in ("harness_version", "harness_config_id") and not public_identifier(value):
                raise ValueError(f"{name} must be a public identifier, not raw configuration")
        label = f"{model}{SEPARATOR}{harness}"
        if harness_version is not None:
            label += f" @ version={harness_version}"
        if harness_config_id is not None:
            label += f" @ config={harness_config_id}"
        pair = super().__new__(cls, label)
        # A live adapter is process-local. Only the four public fields travel
        # through labels, pickle, results and checkpoint fingerprints.
        object.__setattr__(pair, "_adapter", None)
        for name, value in fields.items():
            object.__setattr__(pair, name, value)
        return pair

    def __setattr__(self, name, value):
        raise AttributeError("ModelHarnessPair is immutable")

    def __delattr__(self, name):
        raise AttributeError("ModelHarnessPair is immutable")

    def __reduce__(self):
        return (ModelHarnessPair, (self.model, self.harness, self.harness_version, self.harness_config_id))

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    @classmethod
    def from_label(cls, label: str) -> "ModelHarnessPair":
        """Decode a saved pair string at a legacy display boundary only."""
        if not isinstance(label, str) or SEPARATOR not in label:
            raise ValueError("Expected a '<model> @ <harness>' label")
        model, harness, *suffixes = label.split(SEPARATOR)
        options = {}
        for part in suffixes:
            key, sep, value = part.partition("=")
            if not sep or key not in ("version", "config"):
                raise ValueError("Invalid pair label")
            options["harness_version" if key == "version" else "harness_config_id"] = value
        pair = cls(model, harness, **options)
        if pair != label:
            raise ValueError("Invalid pair label")
        return pair


def model_harness_pairs(compatible: Mapping[str, Iterable[str]]) -> List[ModelHarnessPair]:
    """Build only the valid pairs from ``{harness: [compatible models]}``.

    Pairs are returned in the mapping's order, harness by harness. A model
    listed twice under one harness is kept once. Raises ``ValueError`` if a
    harness has no models or the mapping is empty. A single model name may be
    given instead of a list: ``{"codex-cli": "gpt-4o"}``.
    """
    if not isinstance(compatible, Mapping) or not compatible:
        raise ValueError("compatible must map at least one harness to its models")
    pairs: List[ModelHarnessPair] = []
    seen = set()
    for harness, models in compatible.items():
        if isinstance(models, str):
            models = [models]
        elif isinstance(models, (bytes, bytearray, Mapping)) or not isinstance(models, Iterable):
            raise ValueError(f"models for harness {harness!r} must be a model name or a list of model names")
        else:
            models = list(models)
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
    pair = ModelHarnessPair.from_label(label)
    return pair.model, pair.harness


def model_of(label: str) -> str:
    """Get the provider model from a pair, a saved pair label or a plain name."""
    if isinstance(label, ModelHarnessPair):
        return label.model
    if SEPARATOR in label:
        return split_pair(label)[0]
    return label


def stable_candidate_label(candidate):
    """Read only a public scalar identity, never a nested configuration or client repr."""
    if isinstance(candidate, str) or type(candidate) in (int, float, bool):
        return str(candidate)
    for key in ("model", "model_name", "id", "name"):
        value = candidate.get(key) if isinstance(candidate, dict) else getattr(candidate, key, None)
        if isinstance(value, str) or type(value) in (int, float, bool):
            return str(value)
    return None


def candidate_label(candidate):
    label = stable_candidate_label(candidate)
    return label if label is not None else f"{type(candidate).__name__}@{id(candidate):x}"


def candidate_fields(candidate):
    """Only export allowlisted identity fields. Never inspect arbitrary configuration."""
    if isinstance(candidate, ModelHarnessPair):
        return {k: getattr(candidate, k) for k in ModelHarnessPair._identity_fields if getattr(candidate, k) is not None}
    return {"model": candidate_label(candidate)}


def pair_fields(combo: Mapping) -> Dict[str, Dict[str, str | None]]:
    """Expand mixed candidates and saved labels for display, with harness=None for plain models."""
    if not isinstance(combo, Mapping):
        raise ValueError("Expected a role-to-candidate mapping")
    validate_models({role: [value] for role, value in combo.items()})
    fields = {}
    for role, value in combo.items():
        if type(value) is str and SEPARATOR in value:
            value = ModelHarnessPair.from_label(value)
        fields[role] = {"harness": None, **candidate_fields(value)}
    return fields


HARNESS_FIELDS = ("harnesses", "harness_versions", "harness_config_ids")


def configuration_fields(combo, key="combo"):
    fields = {key: {}}
    for role, candidate in combo.items():
        identity = candidate_fields(candidate)
        fields[key][role] = identity.pop("model")
        for name, value in identity.items():
            plural = "harnesses" if name == "harness" else name + "s"
            fields.setdefault(plural, {})[role] = value
    return fields


def display_combo(result):
    """Render public labels from a structured recommendation or result."""
    combo = getattr(result, "combo", None)
    harnesses = getattr(result, "harnesses", None)
    if not combo or not harnesses:
        return combo
    versions = getattr(result, "harness_versions", None) or {}
    configs = getattr(result, "harness_config_ids", None) or {}
    return {
        role: str(ModelHarnessPair(model, harnesses[role], versions.get(role), configs.get(role)))
        if role in harnesses else model
        for role, model in combo.items()
    }


def validate_models(models):
    """Check the declared space without trying to infer provider compatibility."""
    if not isinstance(models, Mapping) or not models:
        raise ValueError("Every model node must have at least one candidate")
    labels = []
    for role, values in models.items():
        if not isinstance(role, str) or not role.strip() or not role.isprintable():
            raise ValueError("Expected a nonempty role name")
        if not isinstance(values, (tuple, list)) or not values:
            raise ValueError("Every model node must have at least one candidate in a list or tuple")
        seen = set()
        for value in values:
            label = candidate_label(value)
            if (value is None or not label.strip() or not label.isprintable()
                    or isinstance(value, (bytes, bytearray))
                    or (isinstance(value, (dict, list, tuple, set, frozenset)) and not value)):
                raise ValueError(f"Invalid model candidate for {role}")
            if label in seen:
                raise ValueError(f"Expected distinct combination labels, duplicate candidate for {role}")
            seen.add(label)
        labels.append(seen)
    # Only names containing a join delimiter could collide across role boundaries.
    if any(" + " in name for group in labels for name in group):
        from itertools import product
        names = set()
        for row in product(*labels):
            name = " + ".join(f"{k}={v}" for k, v in zip(models, row))
            if name in names:
                raise ValueError("Expected distinct combination labels across roles")
            names.add(name)
