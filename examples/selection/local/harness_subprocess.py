"""Use a role-specific session for an external Python CLI and loopback provider."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import sys
from threading import Thread

from agentopt import LLMTracker, ModelHarnessPair, current_evaluation
from harness_basic import search


class Provider(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        message = request["messages"][0]["content"]
        body = json.dumps({"model": request["model"], "choices": [{"message": {"content": message}}],
                           "usage": {"prompt_tokens": 10, "completion_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


CHILD = """
import httpx, sys
url, model, harness, question = sys.argv[1:]
message = question.upper() if harness == "uppercase" else question
response = httpx.post(url, json={"model": model, "messages": [{"role": "user", "content": message}]}, timeout=10)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
"""


class Agent:
    def __init__(self, models):
        self.pair = models["solver"]

    def run(self, question):
        with current_evaluation().role("solver") as ctx:
            env = {k: os.environ[k] for k in ("SYSTEMROOT", "TEMP", "TMP", "PATH") if k in os.environ}
            env.update(ctx.session_env())
            env["HTTP_PROXY"] = env["HTTPS_PROXY"]  # Only the loopback mock uses HTTP.
            proc = subprocess.run([sys.executable, "-c", CHILD, url, self.pair.model, self.pair.harness, question],
                                  env=env, timeout=20, check=True, capture_output=True, text=True)
            return proc.stdout.strip()


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            result = search(Agent, {"solver": [ModelHarnessPair("small", "echo"),
                                               ModelHarnessPair("small", "uppercase")]},
                            tracker=LLMTracker(cache=False, cache_dir=None))
            assert all(dp.calls[0].role == "solver" for row in result for dp in row.datapoint_results)
        finally:
            server.shutdown()
