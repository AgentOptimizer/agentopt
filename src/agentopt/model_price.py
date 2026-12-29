"""
Token pricing for LLM models.

Prices are loaded from ``model_price.json`` (per million tokens in USD).
The JSON file uses OpenRouter model naming: ``"provider/model-name"``.
"""

import json
import math
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Dict, Optional, Tuple


def _find_price_file() -> Optional[Path]:
    """Locate ``model_price.json``.

    Search order:
      1. Current working directory.
      2. Walk up from this module's file to find the project root.
    """
    name = "model_price.json"

    # 1. CWD
    cwd_path = Path.cwd() / name
    if cwd_path.is_file():
        return cwd_path

    # 2. Walk up from this file's directory.
    current = Path(__file__).resolve().parent
    for _ in range(10):
        candidate = current / name
        if candidate.is_file():
            return candidate
        parent = current.parent
        if parent == current:
            break
        current = parent

    return None


def _load_prices() -> Dict[str, Tuple[float, float]]:
    path = _find_price_file()
    if path is None:
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {k: (v["input_price"], v["output_price"]) for k, v in data.items()}


MODEL_PRICES: Dict[str, Tuple[float, float]] = _load_prices()


def _valid_rate(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_model_prices(prices):
    """Reject invalid model rates before a probe or evaluation can incur charges."""
    if prices is None:
        return
    if not isinstance(prices, Mapping):
        raise ValueError("model_prices must map models to rates")
    for model, rates in prices.items():
        if not isinstance(rates, Mapping) or not {"input_price", "output_price"} <= rates.keys():
            raise ValueError(f"model_prices requires input_price and output_price for {model!r}")
        for key in ("input_price", "output_price", "cache_read_price", "cache_write_price",
                    "cache_write_5m_price", "cache_write_1h_price", "reasoning_price"):
            if key in rates:
                value = rates[key]
                if not _valid_rate(value):
                    raise ValueError(f"Invalid {key} for {model!r}. Expected a finite nonnegative price.")


def get_model_price(
    model_name: str, custom_prices: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Optional[Tuple[float, float]]:
    """Look up (input_$/MTok, output_$/MTok) for a model.

    Checks *custom_prices* first (if provided), then the built-in table.
    Returns ``None`` if the model is not found.
    """
    if custom_prices and model_name in custom_prices:
        rates = custom_prices[model_name]
        if isinstance(rates, Mapping):
            return rates["input_price"], rates["output_price"]
        return rates
    if model_name in MODEL_PRICES:
        return MODEL_PRICES[model_name]
    # Fallback: bare name → suffix match (e.g. "gpt-4o" matches "openai/gpt-4o")
    suffix = "/" + model_name
    for key in MODEL_PRICES:
        if key.endswith(suffix):
            return MODEL_PRICES[key]
    return None


def token_charge(model, inputs, outputs, details, prices):
    """Price disjoint buckets in USD. Keep decimal rates exact for budget checks."""
    rates = get_model_price(model, prices)
    if rates is None:
        return None
    custom = (prices or {}).get(model)
    overrides = custom if isinstance(custom, Mapping) else {}
    if any(type(n) is not int or n < 0 for n in (inputs, outputs, *details.values())):
        raise ValueError("Token counts must be nonnegative integers")

    def rate(key, default):
        value = overrides.get(key, default)
        if isinstance(value, Fraction) and value >= 0:
            return value
        if not _valid_rate(value):
            raise ValueError(f"Invalid {key} for {model!r}")
        return Fraction(str(value))

    inp = rate("input_price", rates[0])
    out = rate("output_price", rates[1])
    read = details.get("cache_read", 0)
    write = details.get("cache_write", 0)
    short = details.get("cache_write_5m", 0)
    long = details.get("cache_write_1h", 0)
    reasoning = details.get("reasoning", 0)
    if read + write > inputs or short + long > write or reasoning > outputs:
        raise ValueError("Token breakdown exceeds the reported totals")
    write_rate = rate("cache_write_price", inp)
    return ((inputs - read - write) * inp + read * rate("cache_read_price", inp)
            + (write - short - long) * write_rate
            + short * rate("cache_write_5m_price", write_rate)
            + long * rate("cache_write_1h_price", write_rate)
            + (outputs - reasoning) * out + reasoning * rate("reasoning_price", out)) / 1_000_000


def compute_price(
    input_tokens: Dict[str, int],
    output_tokens: Dict[str, int],
    custom_prices: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Optional[float]:
    """Compute total cost in USD from per-model token dicts.

    Returns ``None`` if any model involved has unknown pricing.
    """
    total = 0.0
    all_models = set(input_tokens) | set(output_tokens)
    for model in all_models:
        price = get_model_price(model, custom_prices=custom_prices)
        if price is None:
            return None
        inp_price_per_mtok, out_price_per_mtok = price
        inp = input_tokens.get(model, 0)
        out = output_tokens.get(model, 0)
        total += inp * inp_price_per_mtok / 1_000_000
        total += out * out_price_per_mtok / 1_000_000
    return total
