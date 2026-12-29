"""(model, harness) candidates: labels, validity, pricing and search, with fake agents."""

import contextvars
import copy
import json
import pickle
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from agentopt import ModelHarnessPair, ModelSelector, model_harness_pairs, pair_fields, split_pair

COMPATIBLE = {
    "claude-code": ["claude-small", "claude-big"],
    "codex-cli": ["gpt-small", "gpt-big"],
}
ACCURACY = {("claude-small", "claude-code"): 0.6, ("claude-big", "claude-code"): 0.9,
            ("gpt-small", "codex-cli"): 0.7, ("gpt-big", "codex-cli"): 0.8}
TOKENS = {"claude-small": 1000, "claude-big": 6000, "gpt-small": 1500, "gpt-big": 5000}


class RecordingTracker:
    def __init__(self):
        self.records = []
        self.active = contextvars.ContextVar("pair_test_session")

    def start(self): pass
    def stop(self): pass

    @contextmanager
    def track(self, data_id, combo_id):
        token = self.active.set((data_id, combo_id))
        try:
            yield SimpleNamespace()
        finally:
            self.active.reset(token)

    def record(self, model, input_tokens):
        data_id, combo_id = self.active.get()
        self.records.append(SimpleNamespace(model=model, prompt_tokens=input_tokens, completion_tokens=0,
                                            data_id=data_id, combo_id=combo_id, cached=False))

    def get_records(self): return list(self.records)

    def get_usage(self, data_id=None, combo_id=None):
        usage = {}
        for r in self.records:
            if (data_id is None or r.data_id == data_id) and (combo_id is None or r.combo_id == combo_id):
                usage[r.model] = usage.get(r.model, 0) + r.prompt_tokens
        return {model: (count, 0) for model, count in usage.items()}

    def get_cached_latency(self, data_id): return 0.0


def test_pairs_are_valid_unique_strings_with_parts():
    pairs = model_harness_pairs(COMPATIBLE)
    assert [str(p) for p in pairs] == ["claude-small @ claude-code", "claude-big @ claude-code",
                                        "gpt-small @ codex-cli", "gpt-big @ codex-cli"]
    assert len(set(pairs)) == 4
    assert all(isinstance(p, str) for p in pairs)
    first = pairs[0]
    assert (first.model, first.harness) == ("claude-small", "claude-code")
    # Only compatible pairs exist: a Claude model never appears under Codex CLI.
    assert not any(p.model.startswith("claude") and p.harness == "codex-cli" for p in pairs)
    assert split_pair(str(first)) == ("claude-small", "claude-code")


def test_pairs_survive_copy_pickle_and_json():
    pair = ModelHarnessPair("gpt-big", "codex-cli")
    for clone in (copy.copy(pair), copy.deepcopy(pair), pickle.loads(pickle.dumps(pair))):
        assert clone == pair and (clone.model, clone.harness) == ("gpt-big", "codex-cli")
    assert json.loads(json.dumps({"x": pair})) == {"x": "gpt-big @ codex-cli"}


def test_pair_validation_and_duplicates():
    assert [str(p) for p in model_harness_pairs({"h": ["m", "m"]})] == ["m @ h"]
    with pytest.raises(ValueError, match="at least one harness"):
        model_harness_pairs({})
    with pytest.raises(ValueError, match="no compatible models"):
        model_harness_pairs({"h": []})
    with pytest.raises(ValueError, match="'@'"):
        ModelHarnessPair("a@b", "h")
    with pytest.raises(ValueError, match="nonempty"):
        ModelHarnessPair("m", " ")
    with pytest.raises(ValueError, match="label"):
        split_pair("just-a-model")


def test_pair_fields_split_a_result_combination():
    combo = {"solver": "claude-big @ claude-code", "critic": "gpt-small @ codex-cli"}
    assert pair_fields(combo) == {"solver": {"model": "claude-big", "harness": "claude-code"},
                                  "critic": {"model": "gpt-small", "harness": "codex-cli"}}


@pytest.mark.parametrize("method", ["random", "gittins"])
def test_selector_searches_pairs_and_prices_by_model_only(method):
    tracker = RecordingTracker()
    seen = []

    class Agent:
        def __init__(self, models):
            self.pair = models["solver"]

        def run(self, question):
            seen.append(self.pair)
            # Tokens are attributed to the model that was called, as the real proxy does.
            tracker.record(self.pair.model, TOKENS[self.pair.model])
            return ACCURACY[(self.pair.model, self.pair.harness)]

    kwargs = {"objective_mode": "multi", "batch_size": 2, "grid_size": 33, "checkpoint_path": None} \
        if method == "gittins" else {}
    selector = ModelSelector(agent=Agent, models={"solver": model_harness_pairs(COMPATIBLE)},
                             eval_fn=lambda expected, actual: actual,
                             dataset=[(i, None) for i in range(4)], method=method, tracker=tracker,
                             model_prices={m: {"input_price": 1, "output_price": 0} for m in TOKENS},
                             upload=False, **kwargs)
    results = selector.select_best()
    # The agent received real pair objects, never a bare string.
    assert seen and all(isinstance(p, ModelHarnessPair) for p in seen)
    assert {(p.model, p.harness) for p in seen} <= set(ACCURACY)
    labels = {r.model_name for r in results}
    assert labels == {f"solver={p}" for p in model_harness_pairs(COMPATIBLE)}
    # Tracked usage names models only, so pricing never sees a harness name.
    assert {r.model for r in tracker.records} <= set(TOKENS)
    assert all("@" not in r.model for r in tracker.records)
    for result in results:
        if result.price is not None:
            assert result.price >= 0


def test_single_model_string_is_one_model_not_characters():
    assert [str(p) for p in model_harness_pairs({"codex-cli": "gpt-4o"})] == ["gpt-4o @ codex-cli"]
    assert [str(p) for p in model_harness_pairs({"codex-cli": "gpt-4o", "claude-code": ["c1", "c2"]})] == [
        "gpt-4o @ codex-cli", "c1 @ claude-code", "c2 @ claude-code"]
    with pytest.raises(ValueError, match="model name or a list"):
        model_harness_pairs({"codex-cli": 5})


class PairAgent:
    def __init__(self, models):
        self.pair = models["solver"]

    def run(self, question):
        TRACKER.record(self.pair.model, TOKENS[self.pair.model])
        return ACCURACY[(self.pair.model, self.pair.harness)]


TRACKER = RecordingTracker()


def _checkpointed_selector(tracker, **checkpoint):
    global TRACKER
    TRACKER = tracker
    return ModelSelector(agent=PairAgent, models={"solver": model_harness_pairs(COMPATIBLE)},
                         eval_fn=lambda expected, actual: actual,
                         dataset=[(i, None) for i in range(4)], method="gittins", tracker=tracker,
                         model_prices={m: {"input_price": 1, "output_price": 0} for m in TOKENS},
                         upload=False, objective_mode="multi", batch_size=2, grid_size=33, **checkpoint)


def test_pairs_checkpoint_and_resume_without_repeating_cells(tmp_path):
    path = tmp_path / "pairs.sqlite3"
    options = dict(checkpoint_path=path, checkpoint_id="pairs-v1")
    first_tracker = RecordingTracker()
    first = _checkpointed_selector(first_tracker, **options).select_best(parallel=False)
    assert path.exists() and first_tracker.records

    resumed_tracker = RecordingTracker()
    resumed = _checkpointed_selector(resumed_tracker, **options)
    replay = resumed.select_best(parallel=False)
    assert resumed.restored_cells == first.total_evaluations
    assert not resumed_tracker.records  # every cell came from the checkpoint
    assert replay.recommendations == first.recommendations


def test_pairs_use_automatic_checkpointing(tmp_path, monkeypatch, recwarn):
    monkeypatch.chdir(tmp_path)
    selector = _checkpointed_selector(RecordingTracker())
    assert selector.checkpoint_path is not None
    assert not [w for w in recwarn if "checkpoint" in str(w.message).lower()]
    selector.select_best(parallel=False)
    resumed_tracker = RecordingTracker()
    resumed = _checkpointed_selector(resumed_tracker)
    resumed.select_best(parallel=False)
    assert resumed.restored_cells > 0 and not resumed_tracker.records


def test_mixed_plain_models_and_pairs_are_supported():
    combo = {"planner": "gpt-4o", "solver": ModelHarnessPair("claude-big", "claude-code")}
    assert pair_fields(combo) == {"planner": {"model": "gpt-4o", "harness": None},
                                  "solver": {"model": "claude-big", "harness": "claude-code"}}


def test_export_config_lists_models_only(tmp_path):
    from agentopt.model_selection.base import ModelResult, SelectionResults
    combo = {"planner": "gpt-4o", "solver": ModelHarnessPair("claude-big", "claude-code")}
    best = ModelResult(model_name="planner=gpt-4o + solver=claude-big @ claude-code", accuracy=1.0,
                       latency_seconds=1.0, input_tokens={}, output_tokens={}, is_best=True,
                       datapoint_results=[], combo=combo, attribute="accuracy")
    out = tmp_path / "config.yaml"
    SelectionResults(results=[best]).export_config(str(out))
    text = out.read_text()
    model_lines = [l for l in text.splitlines() if l.strip().startswith(("- model_name", "model:"))]
    assert not any("@" in l for l in model_lines)
    assert "- model_name: claude-big" in text and "model: anthropic/claude-big" in text


def test_role_is_inferred_from_the_model_when_config_holds_a_pair():
    from agentopt.model_selection.base import _role_transcript
    config = {"planner": "gpt-4o", "solver": ModelHarnessPair("claude-big", "claude-code")}
    steps = _role_transcript([{"role": None, "model": "claude-big"}, {"role": None, "model": "gpt-4o"},
                              {"role": "planner", "model": "gpt-4o"}], config)
    assert [s["role"] for s in steps] == ["solver", "planner", "planner"]
