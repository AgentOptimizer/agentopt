"""
Type definitions for agentopt.
"""

from collections.abc import Iterator, Mapping, Set
from pathlib import PureWindowsPath
from typing import Any, Callable, Dict, List, Protocol, Sequence, Tuple, Union


# Type aliases
EvalFn = Callable[[Any, Any], Union[bool, float]]
ModelCandidate = Any
AgentFn = Callable[[Dict[str, ModelCandidate]], Any]
ModelsConfig = Mapping[str, List[ModelCandidate] | Tuple[ModelCandidate, ...]]


class Dataset(Protocol):
    """A materialized or lazy collection of (input_data, expected_answer) pairs."""

    def __len__(self) -> int: ...
    def __getitem__(self, index: int, /) -> Sequence[Any]: ...


def dataset_display_name(dataset: Any) -> str:
    """Use an existing dataset label without inspecting individual examples."""
    for source, key in ((dataset, "name"), (dataset, "dataset_name"),
                        (getattr(dataset, "info", None), "dataset_name")):
        label = getattr(source, key, None)
        if isinstance(label, str) and label.strip():
            label = " ".join(label.split())
            path = PureWindowsPath(label)
            if path.anchor:
                label = path.stem
            if label and label.isprintable():
                return label[:200]
    return "Custom dataset"


def validate_dataset(dataset: Any) -> None:
    """Validate materialized rows before dispatch. Sample only the first row of lazy datasets."""
    try:
        size = len(dataset)
    except Exception:
        raise TypeError("dataset must support len() and integer indexing.") from None
    if size == 0:
        raise ValueError("dataset must not be empty.")
    materialized = getattr(type(dataset), "__getitem__", None) in (list.__getitem__, tuple.__getitem__)
    for index in range(size if materialized else 1):
        try:
            row = dataset[index]
        except Exception:
            raise TypeError(f"dataset must support integer indexing (dataset[{index}]).") from None
        if type(row) in (tuple, list) and len(row) == 2:
            continue
        # Unpacking a string or mapping silently scores characters or keys.
        # A one-shot iterator would be exhausted before the first evaluation.
        if not isinstance(row, (str, bytes, bytearray, Mapping, Set, Iterator)):
            try:
                _, _ = row
            except Exception:
                pass
            else:
                continue
        raise TypeError(f"dataset[{index}] must be a reusable (input_data, expected_answer) pair.")
