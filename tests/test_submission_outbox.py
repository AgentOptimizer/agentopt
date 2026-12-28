"""Run the installed interpreter and detached uploader against loopback only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import socket
import sqlite3
import subprocess
import sys
import time

import pytest

from agentopt.submission_api import _initialize, _receive
from agentopt import submission_outbox
from agentopt.submission_client import SubmissionUploadError


def _until(fn, timeout=40):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if fn():
            return
        time.sleep(.1)
    pytest.fail(f"Timed out waiting for {fn}")


def _simulate_user(directory, port, restart=False):
    from tests.test_benchmark_runner import runner
    from tests.test_submission_sharing import local_selector
    from unittest.mock import patch

    # Record the PID so the test can also simulate a complete machine shutdown.
    launch = submission_outbox._launch
    (directory / "terminal.pid").write_text(str(os.getpid()))
    def record_launch(path):
        process = launch(path)
        (directory / "worker.pid").write_text(str(process.pid))
        return process

    sample = directory / "sample.jsonl"
    sample.write_text('{"input":"local question","expected":"answer"}\n')
    args = ["--dataset", str(sample), "--output", str(directory / "results.json"),
            "--models", "local", "--no-live-plot", "--method", "random", "--no-checkpoint",
            "--confirm-sharing", "--share-numerical-results", "--no-share-text", "--submission-port", str(port)]

    def offline_selector(**options):
        if restart:
            # Close the new authorized run after pending delivery starts, before evaluating new cells.
            raise SystemExit(0)
        # Use the real selector, local fake agent/tracker, and real CLI post-run handling.
        return local_selector(options["sharing"], upload=False)[0]

    with patch.object(submission_outbox, "_launch", record_launch), patch("agentopt.ModelSelector", offline_selector):
        result = runner.main(args)
    (directory / "returned").write_text(str(result.total_evaluations))
    time.sleep(120)  # Parent is deliberately terminated by the test.


def test_rejection_preserves_original_snapshot_without_retry(tmp_path, monkeypatch):
    from agentopt.submission_format import build_replay
    root = Path(__file__).resolve().parents[1]
    doc = build_replay(json.loads((root / "examples/selection/hotpotqa-upload-example.json").read_bytes()))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(submission_outbox, "_launch", lambda path: None)
    submission_outbox.enqueue_submission(doc, port=8765)
    submission_outbox.enqueue_submission(doc, port=8765)
    with pytest.raises(ValueError, match="Conflicting queued content"):
        submission_outbox.enqueue_submission(dict(doc, created_at="2030-01-01T00:00:00Z"), port=8765)
    attempts = []
    def reject(payload, **kwargs):
        attempts.append(payload)
        raise SubmissionUploadError("HTTP 409", retryable=False)
    monkeypatch.setattr(submission_outbox, "upload_submission", reject)
    database = submission_outbox._database()
    submission_outbox.drain(database)
    submission_outbox.drain(database)
    assert attempts == [doc]
    assert submission_outbox.delivery_status(doc["submission_id"]) == ("rejected", None)
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("SELECT rejection FROM pending").fetchall() == [("HTTP 409",)]


@pytest.mark.parametrize("stop_worker", [False, True], ids=["terminal-closed", "restart-next-run"])
def test_detached_upload_survives_network_outage(tmp_path, stop_worker):
    database = tmp_path / "server.sqlite"
    _initialize(database)
    outbox = tmp_path / ".agentopt/outbox/pending.sqlite3"
    statuses = []

    class LocalReceiver(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if not statuses:
                status, reply = 503, {"error": "receiver starting"}
            else:
                status, reply = _receive(database, raw)
            statuses.append(status)
            if status == 201:
                return  # Stored, but the socket closes before the receipt arrives.
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    # Bind but do not listen: connection attempts initially fail.
    receiver = ThreadingHTTPServer(("127.0.0.1", 0), LocalReceiver, bind_and_activate=False)
    receiver.server_bind()
    port = receiver.server_port
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, USERPROFILE=str(tmp_path), HOME=str(tmp_path), MPLBACKEND="Agg",
               AGENTOPT_SUBMISSION_URL="", PYTHONPATH=os.pathsep.join([str(root / "src"), str(root)]))
    command = [sys.executable, str(Path(__file__).resolve()), str(tmp_path)]
    def retried_offline():
        with closing(sqlite3.connect(outbox)) as db:
            return db.execute("SELECT attempts FROM pending").fetchone()[0] > 0
    def delivered():
        with closing(sqlite3.connect(outbox)) as db:
            return db.execute("SELECT count(*) FROM pending").fetchone() == (0,)

    with receiver, (tmp_path / "cli.log").open("w") as log:
        parent = subprocess.Popen([*command, str(port)], cwd=tmp_path, env=env, stdout=log, stderr=log)
        worker_pid = None
        try:
            _until(lambda: (tmp_path / "returned").is_file() or parent.poll() is not None)
            assert (tmp_path / "returned").read_text() == "6", (tmp_path / "cli.log").read_text()
            assert json.loads((tmp_path / "results.json").read_text())["is_final"]
            worker_pid = int((tmp_path / "worker.pid").read_text())
            # On Windows a venv launcher may have spawned a second interpreter.
            # Terminate the actual evaluation process, leaving its detached worker alone.
            os.kill(int((tmp_path / "terminal.pid").read_text()), signal.SIGTERM)
            parent.wait(timeout=10)
            _until(retried_offline)
            if stop_worker:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(worker_pid), "/T", "/F"], check=True, capture_output=True)
                else:
                    os.kill(worker_pid, signal.SIGTERM)
                worker_pid = None
                (tmp_path / "returned").unlink()
                subprocess.run([*command, str(port), "restart"], cwd=tmp_path, env=env, stdout=log, stderr=log, check=True, timeout=40)
                worker_pid = int((tmp_path / "worker.pid").read_text())
            receiver.server_activate()
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(receiver.serve_forever)
                try:
                    _until(delivered, timeout=75)
                finally:
                    receiver.shutdown()
            assert statuses == [503, 201, 200]
            with closing(sqlite3.connect(database)) as db:
                assert db.execute("SELECT count(*) FROM submissions").fetchone() == (1,)
            worker_pid = None  # Worker exits automatically when the queue is empty.
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait()
            if worker_pid is not None:
                try:
                    os.kill(worker_pid, signal.SIGTERM)
                except OSError:
                    pass


def test_checkpoint_export_is_reserved_once_and_preserves_a_legacy_receipt(tmp_path, monkeypatch):
    from uuid import uuid4
    from agentopt.submission_format import build_replay

    root = Path(__file__).resolve().parents[1]
    old = build_replay(json.loads((root / "examples/selection/hotpotqa-upload-example.json").read_bytes()))
    old["run_id"] = str(uuid4())
    old_file = tmp_path / "old.json"
    old_file.write_text(json.dumps(old))
    restored = dict(old, submission_id=str(uuid4()), run={**old["run"], "selection_wall_time_seconds": 0.1})
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(submission_outbox, "_launch", lambda path: None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        def submit(_):
            return submission_outbox.enqueue_submission(restored, port=8765, checkpoint=True,
                                                        previous_files=[old_file])
        assert sorted(pool.map(submit, range(2))) == [False, True]
    sent = []
    monkeypatch.setattr(submission_outbox, "upload_submission", lambda doc, **kw: sent.append(doc))
    submission_outbox.drain(submission_outbox._database())
    assert sent == [old]
    exports = []
    assert not submission_outbox.enqueue_submission(restored, port=8765, checkpoint=True, save_local=exports.append)
    assert exports == [old]
    # Changing receiver is a new delivery, even for the same checkpoint.
    assert submission_outbox.enqueue_submission(restored, port=8766, checkpoint=True)
    submission_outbox.drain(submission_outbox._database())
    assert sent == [old, restored]


def test_checkpoint_reservation_rolls_back_on_export_failure(tmp_path, monkeypatch):
    from uuid import uuid4
    from agentopt.submission_format import build_replay

    root = Path(__file__).resolve().parents[1]
    doc = build_replay(json.loads((root / "examples/selection/hotpotqa-upload-example.json").read_bytes()))
    doc["run_id"] = str(uuid4())
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(submission_outbox, "_launch", lambda path: None)
    def fail(_):
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        submission_outbox.enqueue_submission(doc, port=8765, checkpoint=True, save_local=fail)
    assert submission_outbox.enqueue_submission(doc, port=8765, checkpoint=True)


@pytest.mark.parametrize("numbers,text", [(True, False), (False, True), (True, True), (False, False)])
def test_sdk_delivery_link_and_receipt(tmp_path, monkeypatch, numbers, text, capsys):
    from agentopt import SharingOptions
    import httpx
    from agentopt.submission_explorer import read_explorer_runs
    from agentopt.cli import main
    from agentopt.submission_client import TEAM_SUBMISSION_URL, explorer_url
    from tests.test_submission_sharing import local_selector

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("AGENTOPT_SUBMISSION_URL", TEAM_SUBMISSION_URL)
    monkeypatch.setattr(submission_outbox, "_launch", lambda path: None)
    database = tmp_path / "team.sqlite3"
    _initialize(database)
    sent = []

    def local_team(url, **kwargs):
        assert url == TEAM_SUBMISSION_URL
        doc = kwargs["json"]
        sent.append(doc)
        code, receipt = _receive(database, json.dumps(doc).encode())
        return httpx.Response(code, json=receipt)

    monkeypatch.setattr(httpx, "post", local_team)
    selector, _ = local_selector(SharingOptions(numbers, text))
    result = selector.select_best(show_ui=False)
    sid = result.submission_id
    assert "submission_id" not in result.model_dump()
    assert submission_outbox.delivery_status("absent") == ("unknown", None)
    if not (numbers or text):
        assert sid is result.explorer_url is None
        assert not submission_outbox._database().exists()
        return
    assert sid and submission_outbox.delivery_status(sid) == ("queued", None)
    link = f"https://agentoptimizer.github.io/agentopt/benchmark-results/frontiers/#run-{sid}" if numbers else None
    assert result.explorer_url == link
    with pytest.raises(SystemExit) as status:
        main(["upload-status", sid])
    assert status.value.code == 1
    submission_outbox.drain(submission_outbox._database())
    assert len(sent) == 1 and sent[0]["submission_id"] == sid
    assert explorer_url(sent[0], "https://example.org/custom") is None
    assert submission_outbox.delivery_status(sid) == ("stored", link)
    public = read_explorer_runs(database, public=True)
    assert [row["id"] for row in public] == (["run-" + sid] if numbers else [])
    assert "Question " not in json.dumps(public)
    main(["upload-status", sid, "--wait"])
    output = capsys.readouterr().out
    assert "Upload status: stored" in output
    assert ("#run-" in output) == numbers


if __name__ == "__main__":
    _simulate_user(Path(sys.argv[1]), int(sys.argv[2]), restart="restart" in sys.argv[3:])
