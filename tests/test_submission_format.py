"""The submission format: examples validate, and each rule rejects what it should."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("validate_submission", ROOT / "scripts" / "validate_submission.py")
vs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vs)

EXAMPLES = ROOT / "examples" / "submission"
FULL = json.loads((EXAMPLES / "submission.example.json").read_text())
NUMBERS_ONLY = json.loads((EXAMPLES / "submission.numbers-only.example.json").read_text())
RESULTS = json.loads((EXAMPLES / "results.example.json").read_text())


def problems(doc):
    return " | ".join(vs.validate(doc))


def test_examples_are_valid():
    assert vs.validate(FULL) == []
    assert vs.validate(NUMBERS_ONLY) == []


@pytest.mark.parametrize("mode,observed", [("full", 20_000), ("adaptive", 5_488)])
def test_hotpotqa_matrix_roundtrip(mode, observed):
    source = json.loads((ROOT / "examples" / "selection" / f"hotpotqa-upload-{mode}.json").read_text())
    doc = json.loads(json.dumps(vs.build_replay(source), allow_nan=False))
    assert vs.validate(doc) == []
    matrix = doc["matrix"]
    assert matrix["configurations"] == source["benchmark"]["configuration_axis"]
    assert matrix["question_ids"] == source["benchmark"]["question_axis"]
    assert matrix["latency_metric"] == "cumulative_llm_server_seconds"
    assert doc["run"]["evaluated_cells"] == observed
    ids = {tuple(sorted(c["roles"].items())): c["id"] for c in matrix["configurations"]}
    restored = {}
    for row in doc["numerical_results"]:
        config = ids[tuple(sorted(row["config"].items()))]
        for point in row["datapoints"]:
            key = config, matrix["question_ids"][point["index"]]
            assert key not in restored
            restored[key] = (point["score"], point["latency_seconds"], point["deployment_cost_usd"],
                             point["total_input_tokens"], point["total_output_tokens"])
    expected = {(c["configuration_id"], c["question_id"]):
                (c["score"], c["latency_seconds"], c["deployment_cost_usd"], c["input_tokens"], c["output_tokens"])
                for c in source["observations"]}
    assert len(restored) == observed
    assert restored == expected


def test_unobserved_row_and_unknown_cost():
    results = copy.deepcopy(RESULTS)
    configs = [vs._combo_from_label(row["model_name"]) for row in results["results"]]
    results["matrix"] = {
        "configurations": [{"id": str(i), "roles": c} for i, c in enumerate(configs)],
        "question_ids": ["q-b", "q-a", "q-c"], "latency_metric": "agent_runtime_with_cache_adjustment_seconds",
    }
    results["results"].pop()
    results["total_evaluations"] = 9
    doc = vs.build(results, name="QA", num_questions=3)
    assert vs.validate(doc) == []
    assert doc["run"]["results_kind"] == "estimate"
    assert doc["run"]["total_configurations"] == 4
    assert doc["numerical_results"][0]["datapoints"][0]["deployment_cost_usd"] is None
    assert len(doc["matrix"]["configurations"]) == 4
    assert len(doc["numerical_results"]) == 3
    doc["matrix"]["question_ids"][1] = "q-b"
    assert "distinct ID" in problems(doc)


def test_examples_match_the_json_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "schemas" / "submission.schema.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    assert list(validator.iter_errors(FULL)) == []
    assert list(validator.iter_errors(NUMBERS_ONLY)) == []


def test_schema_and_validator_agree_on_consent():
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(json.loads((ROOT / "schemas" / "submission.schema.json").read_text()))
    bad = copy.deepcopy(NUMBERS_ONLY)
    bad["questions_and_responses"] = FULL["questions_and_responses"]
    assert list(validator.iter_errors(bad)) and vs.validate(bad)


def test_build_from_real_results_json():
    doc = vs.build(RESULTS, name="Example QA benchmark", num_questions=3)
    assert vs.validate(doc) == []
    assert doc["run"]["results_kind"] == "full"
    assert doc["consent"] == {"numerical_results": True, "questions_and_responses": False}
    assert "questions_and_responses" not in doc
    assert {r["label"] for r in doc["numerical_results"]} == {r["model_name"] for r in RESULTS["results"]}


def test_declining_numbers_keeps_text_separate():
    doc = vs.build(RESULTS, name="x", num_questions=3, share_numbers=False, text_records=FULL["questions_and_responses"])
    assert vs.validate(doc) == []
    assert "numerical_results" not in doc and doc["consent"]["questions_and_responses"] is True


def test_partial_run_is_an_estimate():
    partial = copy.deepcopy(RESULTS)
    for result in partial["results"][2:]:
        result["datapoint_results"] = result["datapoint_results"][:1]
        result["accuracy"] = result["datapoint_results"][0]["score"]
    partial["total_evaluations"] = 8
    doc = vs.build(partial, name="x", num_questions=3)
    assert doc["run"]["results_kind"] == "estimate"
    assert vs.validate(doc) == []


@pytest.mark.parametrize("mutate,expected", [
    (lambda d: d["consent"].update(questions_and_responses=False), "present although consent"),
    (lambda d: d.pop("questions_and_responses"), "section is required"),
    (lambda d: d["run"].update(results_kind="estimate"), "every cell was evaluated"),
    (lambda d: d["run"].update(evaluated_cells=11), "'full' requires"),
    (lambda d: d["numerical_results"][1].update(config=d["numerical_results"][0]["config"]), "duplicate configuration"),
    (lambda d: d["numerical_results"][0]["config"].update(reviewer="gpt-4o"), "not listed in benchmark.roles"),
    (lambda d: d["numerical_results"][0].update(accuracy=0.123), "does not match the mean"),
    (lambda d: d["numerical_results"][0].update(latency_seconds=-1), "latency_seconds"),
    (lambda d: d["numerical_results"][0].update(is_best=True), "at most one"),
    (lambda d: d["questions_and_responses"][0].update(question="key sk-abcdefghijklmnopqrstuvwxyz123456"), "credential"),
    (lambda d: d["questions_and_responses"][1].update(datapoint_index=0), "duplicate datapoint_index"),
    (lambda d: d.update(schema_version="2.0"), "schema_version"),
    (lambda d: d.update(submission_id="not-a-uuid"), "submission_id"),
    (lambda d: d.update(extra="x"), "unexpected field"),
    (lambda d: d["benchmark"].update(num_questions=0), "num_questions"),
])
def test_rejects(mutate, expected):
    doc = copy.deepcopy(FULL)
    mutate(doc)
    assert expected in problems(doc)


@pytest.mark.parametrize("details", [
    {"headers": {"Authorization": "Bearer private-value"}},
    {"headers": {"X-API-Key": "private-value"}},
    {"error": "Authorization: Bearer private-value"},
    {"log": "hf_" + "a" * 34},
    {"log": "github_pat_" + "a" * 82},
    {"secret": "ASIA" + "X" * 16},
])
def test_private_payload_rejects_credentials_without_echoing_values(details):
    doc = copy.deepcopy(FULL)
    answer = doc["questions_and_responses"][0]["responses"][0]
    answer["workflow_trace"] = [{"event": "retry", **details}]
    errors = problems(doc)
    assert "credential" in errors and "private-value" not in errors


def test_rejects_unpaired_surrogate_before_upload():
    doc = copy.deepcopy(FULL)
    doc["questions_and_responses"][0]["question"] = "\ud800"
    assert "valid UTF-8" in problems(doc)


def test_cli_roundtrip(tmp_path, capsys):
    out = tmp_path / "s.json"
    assert vs.main(["build", str(EXAMPLES / "results.example.json"), "--name", "x", "--num-questions", "3", "--out", str(out)]) == 0
    assert vs.main(["validate", str(out)]) == 0
    broken = json.loads(out.read_text())
    broken["consent"]["numerical_results"] = False
    out.write_text(json.dumps(broken))
    assert vs.main(["validate", str(out)]) == 1


def test_text_only_omits_metrics_and_validators_reject_leaked_metrics():
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(json.loads((ROOT / "schemas" / "submission.schema.json").read_text()))
    doc = vs.build(RESULTS, name="QA", num_questions=3, share_numbers=False,
                   text_records=FULL["questions_and_responses"])
    assert vs.validate(doc) == [] and validator.is_valid(doc)
    for field in ["selection_cost_usd", "selection_wall_time_seconds", "score"]:
        invalid = copy.deepcopy(doc)
        target = invalid["questions_and_responses"][0]["responses"][0] if field == "score" else invalid["run"]
        target[field] = 0
        assert vs.validate(invalid) and not validator.is_valid(invalid)
