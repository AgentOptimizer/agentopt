"""mitmproxy addon — translates intercepted flows into ``CallRecord``s.

One addon instance per session.  The owning ``SessionMaster`` holds it and
binds it to a single ``SessionInfo``, so every flow this addon sees is
already attributed.

Hook responsibilities:

* ``tls_clienthello`` — let traffic to non-LLM hosts pass through encrypted
  without TLS termination.  Mirrors the current
  ``ProxyServer._connect_passthrough`` decision but at the ClientHello SNI
  layer instead of CONNECT-line parsing.
* ``request`` — JSON-decode the body, look up a cache entry, short-circuit
  with ``flow.response`` on hit so mitmproxy skips the upstream call.
* ``response`` — extract token usage from the response body, build a
  ``CallRecord``, and cache successful 200s.

The fast in-memory work in these hooks (cache dict lookup, JSON parse,
list append) all happens under existing locks in ``ResponseCache`` and
``SessionManager``, so blocking the addon's event loop briefly is safe.
"""

from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING, Any, Dict, Optional

from mitmproxy import http, tls
from mitmproxy.proxy.mode_specs import ReverseMode

from ._loopback import LoopbackRoutes
from .cache import CacheEntry, ResponseCache, _make_cache_key
from .providers import ProviderRegistry
from .recording import Recorder
from .session import SessionInfo
from .usage import (
    decode_json_body,
    ensure_openai_include_usage,
    is_streaming_request,
)

if TYPE_CHECKING:
    from agentopt.routing.base import Router

logger = logging.getLogger(__name__)


# Headers we strip from cached responses before re-emitting them.
# Transfer-Encoding/Content-Encoding don't survive a cache round-trip
# (the cached bytes are already decoded), and Content-Length is set by
# mitmproxy from the body length we hand it.
_RESPONSE_HEADERS_STRIP = frozenset({"transfer-encoding", "content-encoding"})

# Stash key for our request-start timestamp on flow.metadata.  Populated
# in `request`, read in `response` to compute upstream latency.
_T0_KEY = "agentopt.t0"


class AgentoptAddon:
    """Per-session mitmproxy addon."""

    def __init__(
        self,
        session: SessionInfo,
        registry: ProviderRegistry,
        recorder: Recorder,
        cache: Optional[ResponseCache] = None,
        router: Optional["Router"] = None,
    ) -> None:
        self._session = session
        self._registry = registry
        self.routes = LoopbackRoutes()
        self._recorder = recorder
        self._cache = cache
        self._router = router

    # ------------------------------------------------------------------
    # TLS — passthrough non-LLM hosts
    # ------------------------------------------------------------------

    def tls_clienthello(self, data: tls.ClientHelloData) -> None:
        """Skip TLS termination for hosts we don't intercept.

        The client's outbound HTTPS to (say) GitHub or PyPI shouldn't be
        decrypted just because the subprocess routes through our proxy.
        Setting ``ignore_connection`` makes mitmproxy tunnel the rest of
        the bytes encrypted, exactly like the old
        ``ProxyServer._connect_passthrough``.
        """
        # A direct TLS connection to a session reverse listener already has a
        # fixed upstream. The outer CONNECT, if any, must remain a tunnel.
        if self.routes.ports and isinstance(data.context.client.proxy_mode, ReverseMode):
            return
        address = data.context.server.address
        if address and address[0] == "127.0.0.1" and address[1] in self.routes.ports:
            data.ignore_connection = True
            return
        sni = data.client_hello.sni
        if not sni:
            # IP literals normally have no SNI. Only use the original CONNECT
            # address for an explicitly registered TLS endpoint, never a
            # resolved peer IP shared with unrelated services.
            if not self._registry.registered_tls_ip(data.context.server.address):
                data.ignore_connection = True
            return
        if not self._registry.should_intercept(sni):
            data.ignore_connection = True

    # ------------------------------------------------------------------
    # Request — cache lookup and short-circuit
    # ------------------------------------------------------------------

    def request(self, flow: http.HTTPFlow) -> None:
        # Do not meter, rewrite or cache unrelated child HTTP traffic.
        if flow.request.method != "POST":
            return
        # Clients which honor HTTP_PROXY may go through both listeners.
        # Meter and cache only at the inner one, under the original URL.
        if flow.request.host == "127.0.0.1" and flow.request.port in self.routes.ports:
            return
        path = flow.request.path.partition("?")[0].rstrip("/")
        if not self._registry.detect(path):
            # CONNECT also covers provider-specific model paths that do not
            # participate in automatic target resolution (Bedrock and Azure).
            if flow.request.scheme != "https" or not path.endswith((
                "/invoke", "/invoke-with-response-stream", "/converse", "/converse-stream",
                "/responses", "/completions", "/messages", "/fim/completions",
            )):
                return
        json_body = decode_json_body(flow.request.content)
        flow.metadata[_T0_KEY] = time.perf_counter()

        # Routing: run the active router *before* the cache lookup so the
        # cache key reflects the model that will actually be sent upstream.
        body_mutated = self._maybe_route(flow, json_body)

        # OpenAI-compatible streaming: force `stream_options.include_usage`
        # so the SSE response carries a usage frame. Some subprocess agents
        # (OpenHarness's `oh` does this whenever any tool is attached, as a
        # Kimi/Moonshot compat hack) strip it from the request, which
        # otherwise leaves the proxy unable to count tokens.
        if ensure_openai_include_usage(json_body, flow.request.pretty_url):
            body_mutated = True

        if body_mutated:
            flow.request.content = json.dumps(json_body, separators=(",", ":")).encode(
                "utf-8"
            )

        # Only POSTs with JSON bodies are LLM calls worth caching.
        if self._cache is None or flow.request.method != "POST" or not json_body:
            return

        cache_key = _make_cache_key(
            json_body, flow.request.pretty_url, flow.request.headers, self._session.cache_scope,
        )
        if cache_key is None:
            return
        flow.metadata["agentopt.cache_key"] = cache_key
        entry = self._cache.get(cache_key)
        if entry is None:
            return

        # Cache hit — synthesize a response and let mitmproxy short-circuit.
        flow.response = http.Response.make(
            200, entry.response_bytes, _safe_response_headers(entry.response_headers),
        )

        # Mark the flow as a cache hit. mitmproxy still invokes `response`
        # for synthesized responses, and that hook does the actual
        # recording using this metadata and the cached latency.
        flow.metadata["agentopt.cached"] = True
        flow.metadata["agentopt.cached_latency"] = entry.latency_seconds

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def _maybe_route(self, flow: http.HTTPFlow, json_body: Dict[str, Any]) -> bool:
        """Run the active router (if any).  Returns True iff body mutated."""
        if self._router is None or not json_body:
            return False
        from agentopt.routing.base import apply_router

        return apply_router(self._router, json_body, flow.request.path, self._session,)

    # ------------------------------------------------------------------
    # Response — record + cache
    # ------------------------------------------------------------------

    def responseheaders(self, flow: http.HTTPFlow) -> None:
        """Keep the bytes seen before a provider response disconnects.

        mitmproxy normally populates response.content only at end-of-message.
        Tee JSON and SSE so the error hook can still recover final receipts.
        """
        if (_T0_KEY not in flow.metadata or flow.metadata.get("agentopt.cached")
                or flow.response is None or flow.response.stream):
            return
        headers = flow.response.headers
        try:
            fixed_length = None if "transfer-encoding" in headers else int(headers["content-length"])
        except (KeyError, ValueError):
            fixed_length = None
        if fixed_length == 0:
            return  # Let mitmproxy run the response hook before sending headers.
        received = bytearray()
        flow.metadata["agentopt.streamed"] = received

        def capture(chunk: bytes) -> bytes:
            received.extend(chunk)
            # A client can return as soon as Content-Length bytes arrive,
            # before the proxy schedules its normal end-of-message hook.
            # Count wire bytes (before decompression) and settle exactly once.
            if chunk and len(received) == fixed_length and not flow.metadata.get("agentopt.accounted"):
                self._record_response(flow)
            return chunk

        flow.response.stream = capture

    @staticmethod
    def _response_bytes(flow: http.HTTPFlow) -> Optional[bytes]:
        if flow.response is None:
            return None
        received = flow.metadata.pop("agentopt.streamed", None)
        if received:
            flow.response.raw_content = bytes(received)
            received.clear()
        try:
            return flow.response.content
        except ValueError:
            # Incomplete compressed frames are not a valid receipt.
            return None

    def response(self, flow: http.HTTPFlow) -> None:
        if not flow.metadata.get("agentopt.accounted"):
            self._record_response(flow)

    def _record_response(self, flow: http.HTTPFlow) -> None:
        if _T0_KEY not in flow.metadata or flow.response is None:
            return  # shouldn't happen, but be defensive

        json_body = decode_json_body(flow.request.content)
        request_url = flow.request.pretty_url
        is_streaming = is_streaming_request(json_body, request_url)

        cached = bool(flow.metadata.get("agentopt.cached"))
        if cached:
            latency = float(flow.metadata.get("agentopt.cached_latency", 0.0))
        else:
            t0 = flow.metadata.get(_T0_KEY)
            latency = (time.perf_counter() - t0) if t0 is not None else 0.0

        status = flow.response.status_code
        body_bytes = self._response_bytes(flow) or b""
        flow.metadata["agentopt.accounted"] = True
        cacheable = self._recorder.record(
            self._session,
            json_body,
            body_bytes,
            request_url,
            latency,
            cached=cached,
            is_streaming=is_streaming,
            status_code=status,
        )

        # Cache successful 200s on the miss path.
        cache_key = flow.metadata.get("agentopt.cache_key")
        if not cached and status == 200 and cacheable and self._cache is not None and cache_key is not None:
            self._cache.put(
                cache_key,
                CacheEntry(
                    response_bytes=body_bytes,
                    response_headers=dict(flow.response.headers),
                    latency_seconds=latency,
                ),
            )

    # ------------------------------------------------------------------
    # Errors — record connection failures
    # ------------------------------------------------------------------

    def error(self, flow: http.HTTPFlow) -> None:
        """Upstream couldn't be reached / errored mid-flight.

        mitmproxy fires this in place of `response` when the server side
        fails before producing a complete HTTP response.  We still want
        the failed attempt in the ledger.
        """
        if _T0_KEY not in flow.metadata or flow.metadata.get("agentopt.accounted"):
            return
        json_body = decode_json_body(flow.request.content)
        request_url = flow.request.pretty_url
        t0 = flow.metadata.get(_T0_KEY)
        latency = (time.perf_counter() - t0) if t0 is not None else 0.0
        err = flow.error.msg if flow.error else "upstream error"
        flow.metadata["agentopt.accounted"] = True

        self._recorder.record(
            self._session,
            json_body,
            self._response_bytes(flow),
            request_url,
            latency,
            cached=False,
            is_streaming=is_streaming_request(json_body, request_url),
            status_code=0,
            error=err,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_response_headers(headers: Dict[str, str]) -> Dict[str, str]:
    """Strip headers that don't survive cache-replay."""
    return {
        k: v for k, v in headers.items() if k.lower() not in _RESPONSE_HEADERS_STRIP
    }
