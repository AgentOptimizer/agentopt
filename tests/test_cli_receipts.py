"""Opt-in real CLI runs against a loopback provider with unique receipts."""
import asyncio
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import socket
import ssl
import subprocess
import threading

import pytest

from agentopt import LLMTracker, ModelSelector, SharingOptions, adapter_pair
from agentopt import submission_outbox
from agentopt.submission_api import _initialize, _receive
from agentopt.submission_explorer import read_explorer_runs
from agentopt.submission_format import validate
from tests.test_harness_metering import child_env


PROVIDER_HOST = "provider.agentopt.test"


def anthropic_events(model, n, read_file):
    usage = {"input_tokens": 100+n, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 15,
             "cache_creation": {"ephemeral_5m_input_tokens": 10, "ephemeral_1h_input_tokens": 5},
             "output_tokens": 0}
    yield {"type": "message_start", "message": {"id": f"msg_{n}", "type": "message", "role": "assistant",
           "model": model, "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}}
    if read_file:
        block = {"type": "tool_use", "id": f"toolu_read_{n}", "name": "Read", "input": {}}
        delta = {"type": "input_json_delta", "partial_json": json.dumps({"file_path": str(read_file)})}
    else:
        block, delta = {"type": "text", "text": ""}, {"type": "text_delta", "text": "OK"}
    yield {"type": "content_block_start", "index": 0, "content_block": block}
    yield {"type": "content_block_delta", "index": 0, "delta": delta}
    yield {"type": "content_block_stop", "index": 0}
    yield {"type": "message_delta", "delta": {"stop_reason": "tool_use" if read_file else "end_turn", "stop_sequence": None},
           "usage": {"output_tokens": 10+n}}
    yield {"type": "message_stop"}


def local_tls(directory, monkeypatch):
    # Trust a single temporary upstream only inside the test proxy. The CLI
    # still needs AgentOpt's regular proxy environment and CA injection.
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from agentopt.proxy import mitm_runner

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.now(timezone.utc)
    san = x509.SubjectAlternativeName([x509.DNSName(PROVIDER_HOST), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))])
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(hours=1)).add_extension(san, critical=False)
            .sign(key, hashes.SHA256()))
    pem = directory / "provider.pem"
    private = directory / "provider.key"
    pem.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    private.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pem, private)
    private.unlink()
    monkeypatch.setattr(mitm_runner, "Options", partial(mitm_runner.Options, ssl_verify_upstream_trusted_ca=str(pem)))
    return context


def cli_command(tool, executable, tmp_path, url):
    env = child_env(tmp_path)
    env.update(APPDATA=str(tmp_path), LOCALAPPDATA=str(tmp_path), XDG_DATA_HOME=str(tmp_path / "data"),
               XDG_CONFIG_HOME=str(tmp_path / "config"), XDG_CACHE_HOME=str(tmp_path / "cache"),
               XDG_STATE_HOME=str(tmp_path / "state"), CI="true")
    if tool == "CLAUDE":
        name = "claude-sonnet-4-6"
        env.update(CLAUDE_CONFIG_DIR=str(tmp_path / "claude"), CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
                   DISABLE_AUTOUPDATER="1", ANTHROPIC_BASE_URL=url, ANTHROPIC_API_KEY="local-only")
        cmd = [executable, "--bare", "--no-session-persistence", "--tools", "Read", "--allowedTools", "Read", "--model", name,
               "--output-format", "text", "-p"]
    else:
        name = "fixture-model"
        config = {"enabled_providers": ["fixture"], "provider": {"fixture": {
            "npm": "@ai-sdk/openai-compatible", "name": "Local",
            "options": {"baseURL": url + "/v1", "apiKey": "local-only"},
            "models": {name: {"name": "Test"}}}},
            "model": "fixture/" + name, "small_model": "fixture/" + name, "autoupdate": False,
            "share": "disabled", "permission": {"*": "deny", "read": "allow"}}
        env.update(OPENCODE_CONFIG_CONTENT=json.dumps(config), OPENCODE_DISABLE_MODELS_FETCH="1",
                   OPENCODE_DISABLE_AUTOUPDATE="1", OPENCODE_DISABLE_DEFAULT_PLUGINS="1",
                   OPENCODE_DISABLE_PROJECT_CONFIG="1", OPENCODE_DISABLE_LSP_DOWNLOAD="1")
        cmd = [executable, "run", "--model", "fixture/" + name]

    return name, cmd, env


@pytest.fixture
def arrival_gate(request):
    return (threading.Barrier(request.param), set()) if hasattr(request, "param") else None


@pytest.fixture(params=["http", "https"])
def receipts(tmp_path, request, monkeypatch, arrival_gate):
    ledger, packets, readbacks = [], [], []
    samples = [tmp_path / "first.txt", tmp_path / "second.txt"]
    for index, sample in enumerate(samples):
        sample.write_text(f"LOCAL_TOOL_RESULT_{index}_1928", encoding="utf8")
    database = tmp_path / "receiver.db"
    _initialize(database)
    lock = threading.Lock()
    issued = 0
    waiting = arrival_gate[1] if arrival_gate else set()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal issued
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            path = self.path.split("?")[0]
            if path == "/v1/submissions":
                status, reply = _receive(database, json.dumps(body).encode())
                packets.append(body)
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())
                return
            if path not in ("/v1/chat/completions", "/v1/messages"):
                self.send_error(404)
                return
            model = body["model"]
            anthropic = path == "/v1/messages"
            messages = json.dumps(body.get("messages", []))
            tools = [t.get("function", t).get("name", "").lower() for t in body.get("tools", [])]
            # Only ask for a read when the CLI advertises it. Never request a shell.
            read_file = None
            with lock:
                wait = (arrival_gate is not None and body.get("stream") and "parallel-" in messages
                        and model not in waiting)
                if wait:
                    waiting.add(model)
                if issued and f"LOCAL_TOOL_RESULT_{issued-1}_1928" in messages:
                    readbacks.append(issued)
                if ("Answer OK" in messages and "read" in tools and body.get("stream")
                        and issued < len(samples) and (not issued or issued in readbacks)):
                    read_file = samples[issued]
                    issued += 1
                n = len(ledger) + 1
                details = ({"cache_read": 50, "cache_write": 15, "cache_write_5m": 10, "cache_write_1h": 5}
                           if anthropic else {"cache_read": 25, "reasoning": 3})
                ledger.append((model, (165 if anthropic else 100)+n, 10+n, tuple(sorted(details.items()))))
            if wait:
                arrival_gate[0].wait(timeout=45)
            if anthropic:
                events = list(anthropic_events(model, n, read_file))
                answer = events[0]["message"]
                if body.get("stream"):
                    wire = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
                else:
                    answer.update(content=[{"type": "text", "text": "OK"}], stop_reason="end_turn")
                    answer["usage"]["output_tokens"] = 10+n
                    wire = json.dumps(answer)
            else:
                usage = {"prompt_tokens": 100+n, "completion_tokens": 10+n, "total_tokens": 110+2*n,
                         "prompt_tokens_details": {"cached_tokens": 25},
                         "completion_tokens_details": {"reasoning_tokens": 3}}
                header = {"id": f"chatcmpl-{n}", "created": 1711111111, "model": model}
                message = {"role": "assistant", "content": "OK"}
                if body.get("stream"):
                    if read_file:
                        # OpenCode v1 declares filePath, v2 declares path.
                        schema = next(t["function"] for t in body["tools"]
                                      if t.get("function", {}).get("name", "").lower() == "read")
                        props = schema.get("parameters", {}).get("properties", {})
                        argument = "path" if "path" in props else "filePath"
                        message = {"role": "assistant", "tool_calls": [{
                            "index": 0, "type": "function", "id": f"toolu_read_{n}",
                            "function": {"name": "read", "arguments": json.dumps({argument: str(read_file)})},
                        }]}
                    frames = [{"choices": [{"index": 0, "delta": message, "finish_reason": None}]},
                              {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if read_file else "stop"}]}]
                    if body.get("stream_options", {}).get("include_usage"):
                        frames.append({"choices": [], "usage": usage})
                    wire = "".join("data: " + json.dumps({**header, "object": "chat.completion.chunk", **f})
                                   + "\n\n" for f in frames) + "data: [DONE]\n\n"
                else:
                    wire = json.dumps({**header, "object": "chat.completion", "usage": usage,
                                       "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if body.get("stream") else "application/json")
            self.send_header("Content-Length", str(len(wire.encode())))
            self.end_headers()
            self.wfile.write(wire.encode())

    with ExitStack() as stack:
        def start(context=None):
            server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
            if context:
                server.socket = context.wrap_socket(server.socket, server_side=True)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            stack.callback(thread.join, timeout=5)
            stack.callback(server.shutdown)
            return server.server_port

        port = start()
        scheme = request.param
        provider = start(local_tls(tmp_path, monkeypatch)) if scheme == "https" else port
        # Some CLIs always bypass proxies for loopback IPs. The test hostname
        # resolves only in our Python proxy. Both servers stay on loopback.
        resolve = socket.getaddrinfo

        def local_provider(host, *args, **kwargs):
            if host in (PROVIDER_HOST, PROVIDER_HOST.encode()):
                host = "127.0.0.1"
            return resolve(host, *args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", local_provider)
        yield f"{scheme}://{PROVIDER_HOST}:{provider}", ledger, packets, database, port, readbacks


@pytest.mark.parametrize("tool", ["CLAUDE", "OPENCODE"])
@pytest.mark.parametrize("literal", [False, True], ids=["hostname", "loopback"])
def test_real_cli_receipts(tool, tmp_path, receipts, monkeypatch, literal):
    executable = os.getenv("AGENTOPT_TEST_" + tool)
    if not executable:
        pytest.skip(f"Set AGENTOPT_TEST_{tool} to the real CLI executable")
    url, ledger, packets, database, port, readbacks = receipts
    if literal:
        url = url.replace(PROVIDER_HOST, "127.0.0.1")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # Keep the SDK authorization, local file and outbox path. Only redirect
    # delivery to loopback and drain synchronously for deterministic assertions.
    enqueue = submission_outbox.enqueue_submission
    endpoint = "https://team.invalid/v1/submissions"

    def deliver(doc, *, endpoint, **kwargs):
        assert endpoint == "https://team.invalid/v1/submissions"
        return enqueue(doc, port=port, **kwargs)

    monkeypatch.setattr(submission_outbox, "enqueue_submission", deliver)
    monkeypatch.setattr(submission_outbox, "_launch", submission_outbox.drain)
    name, cmd, env = cli_command(tool, executable, tmp_path, url)
    receipts_by_question = {}

    class LocalCLI:
        harness = tool.lower()

        def run(self, model, question):
            assert model == name
            start = len(ledger)
            proc = subprocess.run([*cmd, question], env=env, cwd=tmp_path, capture_output=True,
                                  encoding="utf8", errors="replace", timeout=60, stdin=subprocess.DEVNULL)
            assert proc.returncode == 0, proc.stderr[:500]
            receipts_by_question[question] = ledger[start:]
            return proc.stdout.strip()

    tracker = LLMTracker(cache=False)
    tracker.register_provider(name="fixture", base_url=url, path_patterns=("/v1/messages", "/v1/chat/completions"))
    rates = {"input_price": 1, "output_price": 2, "cache_read_price": 0.1,
             "cache_write_price": 1.5, "cache_write_5m_price": 1.25,
             "cache_write_1h_price": 2.5, "reasoning_price": 4}
    selector = ModelSelector(models={"solver": [adapter_pair(name, LocalCLI())]},
                             dataset=[("Say OK", "OK"), ("Answer OK", "OK")], eval_fn=lambda a, b: a == b,
                             tracker=tracker, model_prices={name: rates},
                             checkpoint_path=None, upload=True, submission_url=endpoint,
                             sharing=SharingOptions(True, False))
    result = selector.select_best(show_ui=False, parallel=False)
    calls = [c for p in result.get_best().datapoint_results for c in p.calls]
    print(f"{tool}: {len(ledger)} provider requests, {len(calls)} tracked calls")
    assert set(readbacks) == {1, 2} and len(ledger) >= 4 and result.get_best().accuracy == 1
    assert Counter((c.model, c.prompt_tokens, c.completion_tokens, tuple(sorted(c.token_details.items())))
                   for c in calls) == Counter(ledger)
    assert all(c.role == "solver" and c.source == "proxy" for c in calls)
    # Compute an independent invoice instead of reusing token_charge().
    if tool == "CLAUDE":
        charge = sum(i - 65 + 50 * 0.1 + 10 * 1.25 + 5 * 2.5 + 2 * o for _, i, o, _ in ledger)
    else:
        charge = sum(i - 25 + 25 * 0.1 + 2 * (o - 3) + 4 * 3 for _, i, o, _ in ledger)
    assert result.selection_cost == pytest.approx(charge / 1e6)

    packet, = packets
    local, = (tmp_path / ".agentopt" / "submissions").glob("*.json")
    assert packet == json.loads(local.read_bytes())
    assert not validate(packet) and packet["schema_version"] == "1.3"
    assert "questions_and_responses" not in packet and "local-only" not in json.dumps(packet)
    assert "LOCAL_TOOL_RESULT_" not in json.dumps(packet)
    assert "Say OK" not in json.dumps(packet) and "Answer OK" not in json.dumps(packet)
    row, = packet["numerical_results"]
    assert len(row["datapoints"]) == 2
    questions = ["Say OK", "Answer OK"]
    for point in row["datapoints"]:
        actual = next(p for p in result.get_best().datapoint_results if p.datapoint_index == point["index"])
        observed = receipts_by_question[questions[point["index"]]]
        assert observed and Counter((c.model, c.prompt_tokens, c.completion_tokens,
                                     tuple(sorted(c.token_details.items()))) for c in actual.calls) == Counter(observed)
        assert point["input_tokens"] == {name: sum(i for _, i, _, _ in observed)}
        assert point["output_tokens"] == {name: sum(o for _, _, o, _ in observed)}
        expected = Counter()
        for _, _, _, details in observed:
            expected.update(dict(details))
        assert point["token_details"] == {name: dict(expected)}
    public, = read_explorer_runs(database, public=True)
    assert public["evaluated_cells"] == 2 and "token_details" not in json.dumps(public)


@pytest.mark.parametrize("receipts", ["https"], indirect=True)
@pytest.mark.parametrize("arrival_gate", [2], indirect=True)
@pytest.mark.parametrize("literal", [False, True], ids=["hostname", "loopback"])
def test_parallel_cli_attribution(tmp_path, receipts, arrival_gate, monkeypatch, literal):
    tools = ("CLAUDE", "OPENCODE")
    if not all(os.getenv("AGENTOPT_TEST_" + tool) for tool in tools):
        pytest.skip("Set AGENTOPT_TEST_CLAUDE and AGENTOPT_TEST_OPENCODE to run both CLIs together")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    url, ledger, *_ = receipts
    if literal:
        url = url.replace(PROVIDER_HOST, "127.0.0.1")
    tracker = LLMTracker(cache=False)
    tracker.register_provider(name="fixture", base_url=url,
                              path_patterns=("/v1/messages", "/v1/chat/completions"))
    roles = {}

    async def launch(tool):
        directory = tmp_path / tool
        directory.mkdir()
        model, cmd, env = cli_command(tool, os.environ["AGENTOPT_TEST_" + tool], directory, url)
        roles[model] = tool
        with tracker.track(data_id="concurrent", combo_id="pair", agent_id=tool):
            result = await asyncio.to_thread(
                subprocess.run, [*cmd, "Say OK parallel-" + tool], cwd=directory, env=env,
                text=True, encoding="utf8", errors="replace", capture_output=True,
                timeout=90, stdin=subprocess.DEVNULL,
            )
            assert result.returncode == 0 and result.stdout.strip() == "OK", result.stderr[:500]

    async def run():
        await asyncio.gather(*(launch(tool) for tool in tools))

    with tracker:
        asyncio.run(run())
        records = tracker.get_records(data_id="concurrent")

    assert not arrival_gate[0].broken and arrival_gate[1] == set(roles)
    assert {record.agent_id for record in records} == set(tools)
    assert all(roles[record.model] == record.agent_id for record in records)
    assert Counter((r.model, r.prompt_tokens, r.completion_tokens, tuple(sorted(r.token_details.items())))
                   for r in records) == Counter(ledger)
