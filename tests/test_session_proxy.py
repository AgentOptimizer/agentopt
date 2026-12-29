"""The public SDK helper must expose the same session as automatic child routing."""
import base64
from pathlib import Path

import httpx

from agentopt import LLMTracker, get_current_session_proxy
from agentopt.proxy import _backend
from agentopt.proxy._remote_backend import RemoteBackend


def test_session_proxy_local_matches_child_environment(monkeypatch):
    monkeypatch.setenv("AGENTOPT_GATEWAY_URL", "")
    assert get_current_session_proxy() is None
    with LLMTracker(cache=False) as tracker, tracker.track() as session:
        proxy = get_current_session_proxy()
        assert proxy.env_dict() == tracker.get_session_env(session)
        assert proxy.url == f"http://127.0.0.1:{proxy.port}"
        assert proxy.ca_pem == _backend._MITMPROXY_CA_CERT.read_text(encoding="ascii").strip()
    assert get_current_session_proxy() is None


def test_session_proxy_uses_gateway_host_and_ca_without_a_local_proxy(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(_backend, "_MITMPROXY_CA_CERT", tmp_path / "missing-local-ca.pem")
    certificate = b"-----BEGIN CERTIFICATE-----\nTEST GATEWAY\n-----END CERTIFICATE-----\n"
    ports = iter([31001, 31002])

    def control(request):
        assert request.url.host == "127.0.0.2"
        prefix = f"/trackers/{backend._tracker_id}"
        if request.url.path == prefix + "/lease":
            return httpx.Response(200, headers={"X-AgentOpt-Lease": "local-test"})
        if request.method == "POST" and request.url.path == prefix + "/sessions":
            port = next(ports)
            return httpx.Response(200, json={
                "session_id": f"session-{port}", "proxy_port": port,
                "ca_pem_b64": base64.b64encode(certificate).decode("ascii"),
            })
        assert request.url.path == prefix + "/health" or request.method == "DELETE"
        return httpx.Response(200, json={})

    backend = RemoteBackend("http://127.0.0.2:9000")
    backend._http.close()
    backend._http = httpx.Client(transport=httpx.MockTransport(control))
    try:
        backend.start()
        with backend.track() as first:
            outer = get_current_session_proxy()
            assert outer.url == "http://127.0.0.2:31001"
            assert outer.ca_pem == certificate.decode("ascii").strip()
            assert Path(outer.ca_bundle_path).read_bytes().endswith(certificate)
            env = outer.env_dict()
            assert env == backend.get_session_env(first)
            assert env["HTTP_PROXY"] == env["https_proxy"] == outer.url
            assert env["NODE_USE_ENV_PROXY"] == "1"
            with backend.track() as second:
                inner = get_current_session_proxy()
                assert inner.url == "http://127.0.0.2:31002"
                assert inner.env_dict() == backend.get_session_env(second)
            assert get_current_session_proxy() == outer
        assert get_current_session_proxy() is None
    finally:
        backend.close()


def test_concurrent_first_launch_creates_one_ca_and_can_repair_public_export(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from mitmproxy.certs import CertStore
    from mitmproxy.options import Options
    from agentopt.proxy.mitm_runner import _initialize_ca

    opts = Options(confdir=str(tmp_path))
    first_launch = Barrier(2, timeout=15)
    generated = []
    original = CertStore.create_store

    def create(*args, **kwargs):
        generated.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(CertStore, "create_store", staticmethod(create))

    def initialize(_):
        first_launch.wait()
        _initialize_ca(opts)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(initialize, range(2)))
    public = tmp_path / "mitmproxy-ca-cert.pem"
    original_cert = public.read_bytes()
    assert original_cert.startswith(b"-----BEGIN CERTIFICATE-----")
    assert b"PRIVATE KEY" not in original_cert
    for interrupted in (None, b""):
        public.unlink()
        if interrupted is not None:
            public.write_bytes(interrupted)
        _initialize_ca(opts)
        assert public.read_bytes() == original_cert
    assert generated == [True]
