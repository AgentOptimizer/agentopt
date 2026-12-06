"""
Type definitions for agentopt.
"""

from pathlib import PureWindowsPath
from typing import Any, Callable, Dict, List, Sequence, Tuple, Union


# Type aliases
EvalFn = Callable[[str, Any], Union[bool, float]]
ModelCandidate = Any
AgentFn = Callable[[Dict[str, ModelCandidate]], Any]
ModelsConfig = Dict[str, List[ModelCandidate]]

# Dataset: any Sequence of (input_data, expected_answer) pairs.
# Accepts list, tuple, or any custom class with __getitem__ and __len__.
Dataset = Sequence[Tuple[Any, Any]]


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
    """Validate that *dataset* is usable for evaluation.

    Checks:
    1. Has ``__len__`` (so ``len(dataset)`` works).
    2. Has ``__getitem__`` (so indexing / iteration works).
    3. Is not empty.
    4. First element unpacks into exactly 2 values (input_data, expected_answer).

    Raises:
        TypeError: If the dataset is missing required capabilities.
        ValueError: If the dataset is empty or elements have wrong structure.
    """
    if not hasattr(dataset, "__len__"):
        raise TypeError(
            f"dataset must support len(), but got {type(dataset).__name__}. "
            "Provide a list, tuple, or any object with __len__ and __getitem__."
        )
    if not hasattr(dataset, "__getitem__"):
        raise TypeError(
            f"dataset must support indexing (dataset[i]), but got {type(dataset).__name__}. "
            "Provide a list, tuple, or any object with __len__ and __getitem__."
        )
    if len(dataset) == 0:
        raise ValueError("dataset must not be empty.")
    try:
        first = dataset[0]
    except (KeyError, IndexError, TypeError) as e:
        raise TypeError(
            f"dataset must support integer indexing (dataset[0]), "
            f"but got {type(dataset).__name__}. {e}"
        ) from None
    try:
        input_data, expected_answer = first
    except (TypeError, ValueError) as e:
        raise TypeError(
            f"Each dataset element must unpack into (input_data, expected_answer), "
            f"but the first element is {type(first).__name__}: {first!r}. {e}"
        ) from None
