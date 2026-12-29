"""Offline private archive credential checks shared by client and receiver."""
import json
from pathlib import Path

import pytest

from agentopt.submission_api import _initialize, _receive
from agentopt.submission_format import validate


@pytest.fixture
def envelope():
    path = Path(__file__).parents[1] / "examples" / "submission" / "submission.example.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("headers", [
    {"api-key": "synthetic-value"},
    ["api-key: synthetic-value"],
    {"X-Goog-Api-Key": "synthetic-value"},
    {"X-Auth-Token": "synthetic-value"},
    {"Cookie": "session=synthetic-value"},
    {"Set-Cookie": ["[REDACTED]", "session=synthetic-value"]},
    {"X-Amz-Security-Token": "synthetic-value"},
    {"Proxy-Authorization": "Basic synthetic-value"},
    [["Content-Type", "application/json"], ["Authorization", "Bearer synthetic-value"]],
    [{"name": "Authorization", "value": "Bearer synthetic-value"}],
    [{"key": "Authorization", "value": "Bearer synthetic-value"}],
    [{"Cookie": "session=synthetic-value"}],
    "Authorization: Bearer [REDACTED]\r\nAuthorization: Bearer synthetic-value",
])
def test_private_trace_rejects_provider_credentials(headers, envelope, tmp_path):
    answer = envelope["questions_and_responses"][0]["responses"][0]
    answer["workflow_trace"] = [{"event": "request", "request_headers": headers}]
    errors = validate(envelope)
    assert errors and "synthetic-value" not in str(errors)
    database = tmp_path / "local.db"
    _initialize(database)
    status, reply = _receive(database, json.dumps(envelope).encode())
    assert status == 422 and "synthetic-value" not in json.dumps(reply)


@pytest.mark.parametrize("key", ["apiKey", "refresh_token", "accessToken", "client_secret", "api_key"])
def test_transcript_input_rejects_credential_aliases(envelope, key):
    answer = envelope["questions_and_responses"][0]["responses"][0]
    answer["transcript"] = [{"role": "solver", "model": "sample", "input": {key: "synthetic-value"},
                             "output": "OK"}]
    assert validate(envelope)


def test_redactions_counts_and_non_header_text_are_allowed(envelope):
    answer = envelope["questions_and_responses"][0]["responses"][0]
    answer["workflow_trace"] = [{
        "event": "example", "token": "word", "cache_read": 3, "prompt_tokens": 7,
        "output": {"cookie": "biscuit", "key": "answer", "token": "token"},
        "request_headers": ["Authorization: Bearer [REDACTED]", "Proxy-Authorization: Basic ***"],
        "headers": {"Content-Type": "application/json", "User-Agent": "sample",
                    "Authorization": "Bearer [REDACTED]", "api-key": "***",
                    "Set-Cookie": ["<redacted>"], "x-auth-token": None},
    }]
    answer["transcript"] = [{"role": "solver", "model": "api-key", "output": "Translate Cookie"}]
    assert validate(envelope) == []


def test_header_like_role_names_are_not_credentials(envelope):
    # The same identifier may name a role in both the numerical and text sections.
    document = json.loads(json.dumps(envelope).replace('"solver"', '"authorization"'))
    assert validate(document) == []
