"""Local Ollama adapter contracts without running a model."""

import json

import httpx
import pytest

pytest.importorskip("langgraph")

from examples.selection.macsql.run_local import LocalOllamaModel


def test_reference_roles_and_usage():
    requests = []

    def respond(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "local-test",
                                                        "details": {"format": "gguf"}}]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={})
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"done": True, "done_reason": "stop",
                                         "message": {"content": "```sql\\nSELECT 1\\n```"},
                                         "prompt_eval_count": 31, "eval_count": 7})

    with httpx.Client(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(respond)) as client:
        model = LocalOllamaModel(client, "local-test", num_threads=8, cpu_only=True)
        for role in ("selector", "decomposer", "refiner"):
            reply = model(role=role, model="local-test", messages=[], max_output_tokens=1000)
            assert (reply.input_tokens, reply.output_tokens) == (31, 7)
            assert not reply.simulated
        with pytest.raises(ValueError, match="validated local model"):
            model(role="decomposer", model="another", messages=[], max_output_tokens=1000)

    assert requests[0]["format"] == "json"
    assert all("format" not in request for request in requests[1:])
    for request in requests:
        assert request["options"] == {"num_ctx": 8192, "num_predict": 1000,
                                      "temperature": 0, "seed": 123, "num_thread": 8, "num_gpu": 0}
        assert request["think"] is False and request["stream"] is False


def test_local_adapter_rejects_external_server_before_request():
    def unexpected(request):
        raise AssertionError("No request should be sent")

    with httpx.Client(base_url="https://example.invalid", transport=httpx.MockTransport(unexpected)) as client:
        with pytest.raises(ValueError, match="loopback"):
            LocalOllamaModel(client, "local-test")


def test_local_adapter_rejects_cloud_model():
    with httpx.Client(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"models": [{"name": "test:cloud",
                                                             "details": {"format": "gguf"}}]})
    )) as client:
        with pytest.raises(ValueError, match="local GGUF"):
            LocalOllamaModel(client, "test:cloud")
