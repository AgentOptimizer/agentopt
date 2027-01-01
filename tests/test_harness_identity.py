import copy
import json
import pickle

import pytest

from agentopt import ModelHarnessPair as Pair, ModelSelector, current_evaluation, model_harness_pairs, pair_fields
from agentopt.harness import validate_models
from agentopt.model_selection.base import _role_transcript
from agentopt.model_selection.checkpoint import fingerprint
from tests.test_harness_pairs import RecordingTracker


def test_version_identity():
    pairs = [Pair("m", "h"), Pair("m", "h", "1"), Pair("m", "h", "2"),
             Pair("m", "h", "2", "fast"), Pair("m", "h", harness_config_id="fast")]
    assert len(set(pairs)) == len(pairs)
    assert len({fingerprint(x) for x in [*pairs, str(pairs[0])]}) == 6
    for p in pairs:
        assert Pair.from_label(json.loads(json.dumps(p))) == p
        for clone in (copy.deepcopy(p), copy.copy(p), pickle.loads(pickle.dumps(p))):
            assert pair_fields({"x": clone}) == pair_fields({"x": str(p)})
        with pytest.raises(AttributeError):
            p.model = "other"
    assert pair_fields({"a": "plain", "b": str(pairs[3])}) == {
        "a": {"model": "plain", "harness": None},
        "b": {"model": "m", "harness": "h", "harness_version": "2", "harness_config_id": "fast"},
    }


@pytest.mark.parametrize("bad", [b"model", bytearray(b"model"), {"model": "secret"}])
def test_compatibility_map_rejects_binary_and_nested_mappings(bad):
    with pytest.raises(ValueError, match="model name"):
        model_harness_pairs({"runner": bad})


def test_versioned_transcript_only_infers_a_unique_role():
    config = {"a": Pair("m", "h", "1"), "b": str(Pair("m", "h", "2")), "c": str(Pair("n", "h", "1", "fast"))}
    calls = [{"role": None, "model": "m"}, {"role": "a", "model": "m"}, {"role": None, "model": "n"}]
    assert [step["role"] for step in _role_transcript(calls, config)] == [None, "a", "c"]


@pytest.mark.parametrize("bad", [{}, {"x": []}, {"x": "m"}, {"x": [None]}, {"": ["m"]},
                                  {"x": [" ", "m"]}, {"x": [Pair("m", "h"), "m @ h"]},
                                  {"x": ["a", "a + y=b"], "y": ["b + y=c", "c"]}])
def test_invalid_space(bad):
    with pytest.raises(ValueError):
        validate_models(bad)


@pytest.mark.parametrize("method,mode,latency", [("random", "single", False), ("gittins", "single", False),
                                                ("gittins", "multi", False), ("gittins", "multi", True)])
def test_mixed_roles(method, mode, latency, tmp_path):
    tracker = RecordingTracker()
    pair = Pair("openai/gpt-4o", "h", "1", "small")
    other = Pair("tool", "runner")
    obj = {"model": "plain", "secret": "never-save-this"}

    class Agent:
        def __init__(self, combo):
            self.combo = combo

        def run(self, question):
            assert self.combo["b"] is other
            tracker.record("worker", 5)
            if latency and self.combo["a"] is pair:
                # The more accurate option is deliberately slower on the third axis.
                current_evaluation().report_usage("delay", model="worker", cost_usd=0,
                                                  latency_seconds=10, cached=True, unproxied=True)
            return float(self.combo["a"] is pair)

    options = {} if method == "random" else dict(checkpoint_path=None, report_latency=latency, grid_size=33)
    result = ModelSelector(agent=Agent, method=method, objective_mode=mode, tracker=tracker, upload=False,
                           dataset=[(1, None), (2, None)], eval_fn=lambda _, x: x,
                           model_prices={"worker": {"input_price": 1, "output_price": 0}},
                           models={"a": [obj, pair], "b": [other], "c": ["plain"]}, **options).select_best(show_ui=False)
    assert "never-save-this" not in result.model_dump_json()
    restored = type(result).model_validate_json(result.model_dump_json())
    # Pareto points follow candidate order. A faster, less accurate arm can
    # legitimately come first when latency is one of the objectives.
    assert len(restored.recommendations) == (2 if latency else 1)
    winner = max(restored.recommendations, key=lambda r: r.accuracy)
    assert winner.accuracy == 1
    if latency:
        faster = min(restored.recommendations, key=lambda r: r.latency_seconds)
        assert faster.accuracy == 0 and faster.combo["a"] == "plain"
        assert faster.latency_seconds < winner.latency_seconds
    assert winner.combo == {"a": pair.model, "b": other.model, "c": "plain"}
    assert winner.harnesses == {"a": "h", "b": "runner"}
    assert winner.harness_versions == {"a": "1"}
    assert restored.matrix.configurations[1].harness_config_ids == {"a": "small"}
    if mode == "single":
        restored.export_config(tmp_path / "best.yaml")
        yaml = (tmp_path / "best.yaml").read_text()
        assert "model: openai/gpt-4o" in yaml and f"#   a: {pair}" in yaml
        assert all("@" not in line for line in yaml.splitlines() if not line.startswith("#"))


@pytest.mark.parametrize("identifier", ["", " ", None, 3, {"private": True}, '{"password":"secret"}',
                                        "sk-" + "x" * 30])
def test_only_public_identifier_strings(identifier):
    with pytest.raises(ValueError):
        Pair("model", "runner", "1", identifier) if identifier is not None else Pair("model", None)


@pytest.mark.parametrize("mixed", [False, True])
def test_structured_roles_do_not_reparse_plain_model_ids(tmp_path, mixed):
    from agentopt import SharingOptions
    from agentopt.workflow_trace import existing_output_directory

    models = {"plain": ["local @ latest"]}
    if mixed:
        models["bound"] = [Pair("local", "runner")]

    class Agent:
        def __init__(self, combo):
            self.combo = combo

        def run(self, question):
            current_evaluation().report_usage("plain", model=self.combo["plain"], cost_usd=.01)
            if mixed:
                current_evaluation().report_usage("bound", model=self.combo["bound"].model, cost_usd=.02)
            return "ok"

    with existing_output_directory(tmp_path):
        result = ModelSelector(
            agent=Agent, models=models, eval_fn=lambda expected, actual: expected == actual,
            dataset=[("q", "ok")], tracker=RecordingTracker(), sharing=SharingOptions(True, True),
            checkpoint_path=None, upload=False,
        ).select_best(show_ui=False)
    calls = result.get_best().datapoint_results[0].calls
    assert [c.role for c in calls] == list(models)
    packet = result.build_submission(name="alias")
    transcript = packet["questions_and_responses"][0]["responses"][0]["transcript"]
    assert [s["role"] for s in transcript] == list(models)
    for snapshot in (result, type(result).model_validate_json(result.model_dump_json())):
        snapshot.export_config(tmp_path / "saved.yaml")
        assert 'model_name: "local @ latest"' in (tmp_path / "saved.yaml").read_text()
