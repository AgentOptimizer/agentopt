"""Opt-in local workerd integration. The mock Hub stays on loopback."""
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from uuid import uuid4

import httpx
import pytest

from agentopt.submission_format import build_replay


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not os.getenv("AGENTOPT_TEST_WRANGLER"), reason="Set path to local Wrangler to exercise workerd")
def test_cloudflare_private_archive_and_public_feed(tmp_path, monkeypatch):
    objects = {}
    writes = []
    private = True
    drop_receipt = True

    class Hub(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/api/buckets/"):
                assert self.headers["Authorization"] == "Bearer local-test"
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"private": private}).encode())
                return
            if self.path.startswith("/signed/"):
                assert self.headers.get("Authorization") is None
                self.send_response(200)
                self.end_headers()
                self.wfile.write(objects[self.path.removeprefix("/signed")])
                return
            assert self.headers["Authorization"].startswith("AWS4-HMAC-SHA256 ")
            if self.path in objects:
                self.send_response(302)
                self.send_header("Location", "https://fixture.hf.co/signed" + self.path)
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def do_PUT(self):
            nonlocal drop_receipt
            body = self.rfile.read(int(self.headers["Content-Length"]))
            from hashlib import sha256
            assert sha256(body).hexdigest() == self.headers["x-amz-content-sha256"]
            writes.append(self.path)
            objects[self.path] = body
            self.send_response(503 if drop_receipt else 200)
            drop_receipt = False
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Hub) as hub, socket.socket() as reservation:
        threading.Thread(target=hub.serve_forever, daemon=True).start()
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
        template = ROOT / "deploy/cloudflare"
        stage = tmp_path / ".worker-src"
        subprocess.run([sys.executable, str(template / "prepare.py"), str(stage)], check=True)
        # Replace network transport only. Production privacy, signing, and object
        # paths still execute in workerd; all calls go to the local fake Hub.
        p = stage / "archive.py"
        p.write_text(p.read_text().replace("from workers import fetch", f"""
from workers import fetch as _fetch
from urllib.parse import urlsplit
async def fetch(url, **kwargs):
    return await _fetch("http://127.0.0.1:{hub.server_port}" + urlsplit(url).path, **kwargs)
"""))
        entry = stage / "entry.py"
        entry.write_text(entry.read_text().replace('print("Submission service failure:", type(exc).__name__)',
                                                   'import traceback; traceback.print_exc()'))
        config = (template / "wrangler.jsonc").read_text().replace('"build": {"command": "python prepare.py"},', '')
        (tmp_path / "wrangler.jsonc").write_text(config)
        (tmp_path / ".dev.vars").write_text(
            "HF_BUCKET=team/test\nHF_TOKEN=local-test\nHF_S3_ACCESS_KEY_ID=test\nHF_S3_SECRET_ACCESS_KEY=local-test\n")
        env = dict(os.environ, WRANGLER_SEND_METRICS="false", CI="1")
        cli = [os.environ["AGENTOPT_TEST_WRANGLER"]]
        reservation.close()
        with TemporaryDirectory(prefix="ao-cf-") as state, (tmp_path / "workerd.log").open("w") as log:
            worker = subprocess.Popen([*cli, "dev", "--local", "--persist-to", state, "--ip", "127.0.0.1", "--port", str(port)],
                                      cwd=tmp_path, env=env, stdout=log, stderr=log)
            try:
                with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=25, trust_env=False) as client:
                    for _ in range(180):
                        try:
                            ready = client.get("/v1/explorer/runs")
                            assert ready.status_code == 200, "See workerd.log for the failed response"
                            break
                        except httpx.RequestError:
                            pass
                        if worker.poll() is not None:
                            pytest.fail("Worker exited before serving")
                        time.sleep(.5)
                    else:
                        pytest.fail("Worker failed to start")
                    replay = json.loads((ROOT / "examples/selection/hotpotqa-upload-adaptive.json").read_bytes())
                    partial = build_replay(dict(replay, observations=replay["observations"][:5]))
                    partial["submission_id"] = str(uuid4())
                    doc = build_replay(replay)
                    for value in (partial, doc):
                        value["run_id"] = replay["run_id"]
                        value["consent"]["notice_version"] = "team-explorer-v1"
                    path = "/v1/submissions"
                    assert client.post(path, json=doc).status_code == 503
                    assert client.get("/v1/explorer/runs").json() == {"benchmarks": []}
                    assert client.post(path, json=doc).status_code == 201
                    assert client.post(path, json=doc).status_code == 200
                    assert client.post(path, json=partial).status_code == 201
                    conflict = copy.deepcopy(doc)
                    conflict["benchmark"]["name"] = "changed"
                    assert client.post(path, json=conflict).status_code == 409
                    public = client.get("/v1/explorer/runs").json()["benchmarks"]
                    assert [(run["submission_id"], run["evaluated_cells"]) for run in public] == [
                        (doc["submission_id"], len(replay["observations"]))]
                    assert public[0]["frontier"] and len(objects) == len(writes) == 2
                    doc["submission_id"] = str(uuid4())
                    del doc["consent"]["notice_version"]
                    private = False
                    assert client.post(path, json=doc).status_code == 503
                    assert len(objects) == 2
                    private = True
                    assert client.post(path, json=doc).status_code == 201
                    assert client.get("/v1/explorer/runs").json()["benchmarks"] == public
                    # Exercise the real detached client with the complete 20,000-cell replay.
                    from agentopt import submission_outbox
                    from contextlib import closing
                    import sqlite3
                    monkeypatch.setattr(Path, "home", lambda: tmp_path)
                    full = build_replay(json.loads((ROOT / "examples/selection/hotpotqa-upload-full.json").read_bytes()))
                    full["consent"]["notice_version"] = "team-explorer-v1"
                    drop_receipt = True
                    submission_outbox.enqueue_submission(full, port=port)
                    with closing(sqlite3.connect(submission_outbox._database())) as db:
                        for _ in range(180):
                            if db.execute("SELECT COUNT(*) FROM pending").fetchone() == (0,):
                                break
                            time.sleep(.25)
                        else:
                            pytest.fail("Complete run remains pending")
                    by_id = {r["submission_id"]: r for r in client.get("/v1/explorer/runs").json()["benchmarks"]}
                    assert by_id[full["submission_id"]]["evaluated_cells"] == 20000
                    assert by_id[full["submission_id"]]["frontier"]
                    assert len(objects) == len(writes) == 4
            finally:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(worker.pid), "/T", "/F"], capture_output=True)
                else:
                    worker.terminate()
                worker.wait(timeout=15)
                hub.shutdown()
