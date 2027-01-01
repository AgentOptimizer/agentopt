"""In-process httpx + subprocess interception — record LLM calls directly.

The active tracking session lives in a ``ContextVar`` set by
``LLMTracker.track()``.  Two patches consult it:

* ``httpx.Client.send`` / ``AsyncClient.send`` — in-process Python
  agents.  When httpx is about to send a POST whose URL matches a known
  LLM endpoint, the patched ``send`` hands the request off to the
  session's :class:`CallHandler`.
* ``subprocess.Popen.__init__`` — subprocess / CLI agents.  When a
  subprocess is spawned inside an active ``track()`` scope, the patched
  init injects ``HTTPS_PROXY`` + the merged CA bundle path into the
  child's env so its LLM calls route through this session's mitmproxy
  port.  The child inherits exactly enough to be tracked; the user's
  ``run()`` method stays free of any agentopt imports.

Two handlers ship with the proxy:

* :class:`LocalHandler` — the original in-process behaviour (cache
  lookup, forward to upstream, record).  Used by :class:`LocalBackend`.
* :class:`RemoteHandler` (see :mod:`._remote_backend`) — forwards the
  request through a long-lived daemon's per-session proxy port; the
  daemon performs cache and recording.  Used by ``RemoteBackend``.

Both the httpx and subprocess install/uninstall helpers are refcounted
so coexisting ``LLMTracker`` instances don't tear down each other's
patches.
"""

from __future__ import annotations

import abc
import asyncio
import base64
from functools import wraps
import json
import os
import subprocess
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, FrozenSet, Optional

import aiohttp
import httpx

try:
    import httpx2
except ModuleNotFoundError as exc:
    if exc.name != "httpx2":
        raise
    httpx2 = None


from ._aiohttp import AiohttpObserver
from .cache import CacheEntry, ResponseCache, _make_cache_key
from .providers import matches_llm_path
from .recording import Recorder
from .session import SessionInfo
from .usage import decode_json_body, ensure_openai_include_usage, is_streaming_request

if TYPE_CHECKING:
    from agentopt.routing.base import Router


# ---------------------------------------------------------------------------
# Path-pattern detection
# ---------------------------------------------------------------------------


def http_transport(message):
    """Return the HTTP library that owns the request or response."""
    if httpx2 is not None and isinstance(message, (httpx2.Request, httpx2.Response)):
        return httpx2
    return httpx


def _is_llm_request(request: httpx.Request, patterns: FrozenSet[str]) -> bool:
    """True if *request* targets an LLM endpoint listed in *patterns* via POST."""
    if request.method != "POST":
        return False
    path = request.url.raw_path.decode("ascii", errors="ignore")
    return matches_llm_path(path, patterns)


# ---------------------------------------------------------------------------
# Body / response helpers (shared by all handlers)
# ---------------------------------------------------------------------------


def _make_cached_response(request: httpx.Request, entry: CacheEntry, *, stream: bool = False) -> httpx.Response:
    """Build an ``httpx.Response`` from a cache entry, attached to *request*."""
    transport = http_transport(request)
    headers = {
        k: v
        for k, v in entry.response_headers.items()
        if k.lower() not in ("transfer-encoding", "content-encoding", "content-length")
    }
    headers["content-length"] = str(len(entry.response_bytes))
    if stream:
        return transport.Response(200, headers=headers, stream=transport.ByteStream(entry.response_bytes), request=request)
    return transport.Response(
        status_code=200, headers=headers, content=entry.response_bytes, request=request,
    )


def _partial_body(response, chunks):
    """Decode any receipt delivered before cancellation or a transport error."""
    if not chunks:
        return None
    try:
        return _decode_wire(response, b"".join(chunks))
    except Exception:
        # A truncated compressed frame must not mask the transport error.
        return None


def _decode_wire(response: httpx.Response, wire: bytes) -> bytes:
    if "content-encoding" in response.headers:
        return http_transport(response).Response(response.status_code, headers=response.headers, content=wire).content
    return wire


# ---------------------------------------------------------------------------
# CallHandler — the work the patched send dispatches to.
# ---------------------------------------------------------------------------


class CallHandler(abc.ABC):
    """Per-session strategy for handling an intercepted LLM HTTP call."""

    @abc.abstractmethod
    def handle_sync(
        self,
        client: httpx.Client,
        request: httpx.Request,
        *,
        stream: bool,
        **kwargs: Any,
    ) -> httpx.Response:
        """Synchronously process *request*; return the response to the caller."""

    @abc.abstractmethod
    async def handle_async(
        self,
        client: httpx.AsyncClient,
        request: httpx.Request,
        *,
        stream: bool,
        **kwargs: Any,
    ) -> httpx.Response:
        """Asynchronously process *request*; return the response."""


class LocalHandler(CallHandler):
    """In-process handler: route, cache lookup, forward to upstream, record.

    This is the body of the original ``_patched_sync_send`` /
    ``_patched_async_send`` extracted into a class so a remote-mode
    handler can plug into the same seam.

    When a router is attached, it runs **before** the cache lookup so
    cache keys reflect the model that will actually be sent upstream,
    not the model the client originally requested.
    """

    def __init__(
        self,
        session: SessionInfo,
        recorder: Recorder,
        cache: Optional[ResponseCache],
        router: Optional["Router"] = None,
    ) -> None:
        self._session = session
        self._recorder = recorder
        self._cache = cache
        self._router = router
        self.aiohttp = AiohttpObserver(session, recorder)

    def _cache_key(self, client, request, json_body, kwargs):
        if self._cache is None or not json_body:
            return None
        # HTTPX applies client/auth= middleware inside send(), after this
        # lookup. Never reuse a pre-authentication response for such a call.
        default = http_transport(request).USE_CLIENT_DEFAULT
        auth = kwargs.get("auth", default)
        if (client.auth if auth is default else auth) is not None or client.event_hooks.get("request"):
            return None
        headers = request.headers
        if (request.url.username or request.url.password) and "authorization" not in headers:
            # HTTPX adds Basic auth from URL credentials inside send().
            # Predict that change for the key without mutating the request.
            headers = http_transport(request).Headers(headers)
            credentials = f"{request.url.username}:{request.url.password}".encode()
            headers["Authorization"] = "Basic " + base64.b64encode(credentials).decode("ascii")
        return _make_cache_key(json_body, str(request.url), headers, self._session.cache_scope)

    # -- sync ---------------------------------------------------------

    def handle_sync(
        self,
        client: httpx.Client,
        request: httpx.Request,
        *,
        stream: bool,
        **kwargs: Any,
    ) -> httpx.Response:
        json_body = decode_json_body(request.read())
        request = self._maybe_route(request, json_body)

        # Cache lookup (post-routing — key reflects the actual model)
        cache_key = self._cache_key(client, request, json_body, kwargs)
        if cache_key is not None:
            entry = self._cache.get(cache_key)
            if entry is not None:
                resp = _make_cached_response(request, entry, stream=stream)
                self._record(
                    request, resp, None, entry.latency_seconds, cached=True, body_bytes=entry.response_bytes,
                )
                return resp

        transport = http_transport(request)
        # Collect JSON as well as SSE. A complete receipt can arrive before
        # a timeout or cancellation while HTTPX is still waiting for EOF.
        t0 = time.perf_counter()
        body = None
        chunks = []
        response = None
        try:
            response = forward_sync(client, request, stream=True, **kwargs)
            if not response.is_stream_consumed:
                try:
                    chunks.extend(response.stream)
                finally:
                    response.stream.close()
                wire = b"".join(chunks)
                response.stream = transport.ByteStream(wire)
                body = _decode_wire(response, wire) if stream else response.read()
        except Exception as exc:
            latency = time.perf_counter() - t0
            partial = _partial_body(response, chunks)
            not_sent = isinstance(exc, (transport.ConnectError, transport.ConnectTimeout, transport.PoolTimeout))
            self._record(request, None, str(exc) or type(exc).__name__, latency, cached=False,
                         body_bytes=partial, request_not_sent=not_sent)
            raise
        latency = time.perf_counter() - t0
        self._record(request, response, None, latency, cached=False, body_bytes=body, cache_key=cache_key)
        return response

    # -- async --------------------------------------------------------

    async def handle_async(
        self,
        client: httpx.AsyncClient,
        request: httpx.Request,
        *,
        stream: bool,
        **kwargs: Any,
    ) -> httpx.Response:
        json_body = decode_json_body(await request.aread())
        request = self._maybe_route(request, json_body)

        cache_key = self._cache_key(client, request, json_body, kwargs)
        if cache_key is not None:
            entry = self._cache.get(cache_key)
            if entry is not None:
                resp = _make_cached_response(request, entry, stream=stream)
                self._record(
                    request, resp, None, entry.latency_seconds, cached=True, body_bytes=entry.response_bytes,
                )
                return resp

        transport = http_transport(request)
        # Collect JSON as well as SSE. A complete receipt can arrive before
        # a timeout or cancellation while HTTPX is still waiting for EOF.
        t0 = time.perf_counter()
        body = None
        chunks = []
        response = None
        try:
            response = await forward_async(
                client, request, stream=True, **kwargs,
            )
            if not response.is_stream_consumed:
                try:
                    async for chunk in response.stream:
                        chunks.append(chunk)
                finally:
                    await response.stream.aclose()
                wire = b"".join(chunks)
                response.stream = transport.ByteStream(wire)
                body = _decode_wire(response, wire) if stream else await response.aread()
        except (Exception, asyncio.CancelledError) as exc:
            latency = time.perf_counter() - t0
            partial = _partial_body(response, chunks)
            not_sent = isinstance(exc, (transport.ConnectError, transport.ConnectTimeout, transport.PoolTimeout))
            self._record(request, None, str(exc) or type(exc).__name__, latency, cached=False,
                         body_bytes=partial, request_not_sent=not_sent)
            raise
        latency = time.perf_counter() - t0
        self._record(request, response, None, latency, cached=False, body_bytes=body, cache_key=cache_key)
        return response

    # -- routing ------------------------------------------------------

    def _maybe_route(
        self, request: httpx.Request, json_body: Dict[str, Any],
    ) -> httpx.Request:
        """Apply the active router; return a fresh ``Request`` if it mutated.

        Returns the original *request* unchanged when there's nothing to
        do.  When the router rewrites the body, we build a new
        ``httpx.Request`` so its ``.stream`` (what the transport actually
        iterates over the wire) and ``Content-Length`` stay coherent —
        mutating ``request._content`` alone leaves a stale stream and
        ``h11`` rejects the mismatch.
        """
        if not json_body:
            return request
        mutated = ensure_openai_include_usage(json_body, str(request.url))
        if self._router is not None:
            from agentopt.routing.base import apply_router

            mutated = apply_router(
                self._router,
                json_body,
                request.url.raw_path.decode("ascii", errors="ignore"),
                self._session,
            ) or mutated
        if not mutated:
            return request

        new_bytes = json.dumps(json_body, separators=(",", ":")).encode("utf-8")
        transport = http_transport(request)
        new_headers = transport.Headers(request.headers)
        # Let httpx recompute Content-Length from the new body.
        new_headers.pop("content-length", None)
        new_headers.pop("transfer-encoding", None)
        return transport.Request(
            method=request.method,
            url=request.url,
            headers=new_headers,
            content=new_bytes,
            extensions=dict(request.extensions),
        )

    # -- recording (shared by sync + async) --------------------------

    def _record(
        self,
        request: httpx.Request,
        response: Optional[httpx.Response],
        error: Optional[str],
        latency: float,
        *,
        cached: bool,
        body_bytes: Optional[bytes] = None,
        request_not_sent: bool = False,
        cache_key: Optional[str] = None,
    ) -> None:
        """Convert a completed (or failed) httpx exchange into a CallRecord."""
        json_body = decode_json_body(request.content)
        request_url = str(request.url)
        is_streaming = is_streaming_request(json_body, request_url)

        if response is None:
            self._recorder.record(
                self._session,
                json_body,
                body_bytes,
                request_url,
                latency,
                cached=False,
                is_streaming=is_streaming,
                status_code=0,
                request_not_sent=request_not_sent,
                error=error or "upstream error",
            )
            return

        status = response.status_code
        if body_bytes is None:
            body_bytes = response.content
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

        # A redirect can pick up another origin's cookies. A custom transport
        # can also add credentials after lookup. Never publish either response
        # under the original, potentially anonymous, request key.
        if not cached and status == 200 and cacheable and cache_key is not None:
            if response.history or cache_key != _make_cache_key(
                json_body, request_url, request.headers, self._session.cache_scope,
            ):
                return
            self._cache.put(
                cache_key,
                CacheEntry(
                    response_bytes=body_bytes,
                    response_headers=dict(response.headers),
                    latency_seconds=latency,
                ),
            )


# ---------------------------------------------------------------------------
# Active-session context — populated by ``LLMTracker.track()``.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActiveSession:
    """Per-track() bundle: what the patched ``send`` needs to dispatch a call.

    ``path_patterns`` is a snapshot of the owning backend's
    :class:`ProviderRegistry` patterns at ``track()`` entry — consulting
    it (rather than a process-global set) keeps registrations on one
    tracker from leaking into other tracker instances.

    ``handler`` is the per-session strategy (cache+forward+record locally,
    or forward through a daemon).  See :class:`CallHandler`.

    ``proxy_host`` and ``ca_bundle_path`` carry the subprocess-routing
    bits.  ``LocalBackend`` leaves them ``None`` (the subprocess patch
    falls back to ``127.0.0.1`` + ``_ensure_ca_bundle()`` from the local
    mitmproxy install).  ``RemoteBackend`` sets them so children of a
    daemon-mode session route to the daemon's host with its CA bundle.
    """

    session: SessionInfo
    port: int  # session's proxy port (local SessionMaster or daemon-allocated)
    path_patterns: FrozenSet[str]
    handler: CallHandler
    proxy_host: Optional[str] = None
    ca_bundle_path: Optional[str] = None
    local_listener: Optional[Callable[[str], int]] = None


_active_session_var: ContextVar[Optional[ActiveSession]] = ContextVar(
    "agentopt_active_session", default=None,
)


# ---------------------------------------------------------------------------
# Install / uninstall
# ---------------------------------------------------------------------------

# The patches are process-wide. Separate tracker instances can start or stop
# on different threads, so their per-backend lifecycle locks are insufficient.
_patch_lock = threading.RLock()


def _serialized_patch(fn):
    @wraps(fn)
    def locked():
        with _patch_lock:
            return fn()
    return locked


_original_aiohttp_request = None
_original_sync_send: dict = {}
_original_async_send: dict = {}
_installed = False
# Refcount so multiple coexisting ``LLMTracker`` instances don't tear
# down each other's httpx patch.  Only the first install actually
# patches; only the matching last uninstall actually restores.
_install_refcount = 0


@_serialized_patch
def install_redirect() -> None:
    """Install HTTPX interception and the local aiohttp response observer.

    Idempotent across multiple callers — uses a refcount so each
    ``install_redirect`` is paired with one ``uninstall_redirect``;
    the patch is restored only when the count drops back to zero.
    """
    global _installed
    global _install_refcount
    _install_refcount += 1
    if _installed:
        return

    global _original_aiohttp_request
    original = _original_aiohttp_request = aiohttp.ClientSession._request

    @wraps(original)
    async def _patched_request(self, method, str_or_url, **kwargs):
        active = _active_session_var.get()
        if active is None or not isinstance(active.handler, LocalHandler):
            return await original(self, method, str_or_url, **kwargs)
        return await active.handler.aiohttp.request(original, self, method, str_or_url, kwargs, active)

    aiohttp.ClientSession._request = _patched_request

    def _patched_sync_send(
        self: Any, request: httpx.Request, *, stream: bool = False, **kwargs: Any,
    ) -> httpx.Response:
        active = _active_session_var.get()
        if active is None or not _is_llm_request(request, active.path_patterns):
            return forward_sync(self, request, stream=stream, **kwargs)
        return active.handler.handle_sync(self, request, stream=stream, **kwargs)

    async def _patched_async_send(
        self: Any, request: httpx.Request, *, stream: bool = False, **kwargs: Any,
    ) -> httpx.Response:
        active = _active_session_var.get()
        if active is None or not _is_llm_request(request, active.path_patterns):
            return await forward_async(self, request, stream=stream, **kwargs)
        return await active.handler.handle_async(self, request, stream=stream, **kwargs)

    transports = (httpx,) if httpx2 is None else (httpx, httpx2)
    for transport in transports:
        _original_sync_send[transport] = transport.Client.send
        _original_async_send[transport] = transport.AsyncClient.send
        transport.Client.send = _patched_sync_send
        transport.AsyncClient.send = _patched_async_send
    _installed = True


def forward_sync(
    client: httpx.Client,
    request: httpx.Request,
    *,
    stream: bool = False,
    **kwargs: Any,
) -> httpx.Response:
    """Forward a request via the saved-original ``httpx.Client.send``.

    Lets a handler in a *different* module (e.g. ``RemoteHandler``)
    bypass the patch without importing the private module global at
    import time (the value is ``None`` until :func:`install_redirect`
    runs).
    """
    transport = http_transport(request)
    # A caller may hold a bound patched method across the last uninstall.
    with _patch_lock:
        send = _original_sync_send.get(transport, transport.Client.send)
    return send(client, request, stream=stream, **kwargs)


async def forward_async(
    client: httpx.AsyncClient,
    request: httpx.Request,
    *,
    stream: bool = False,
    **kwargs: Any,
) -> httpx.Response:
    """Async counterpart of :func:`forward_sync`."""
    transport = http_transport(request)
    with _patch_lock:
        send = _original_async_send.get(transport, transport.AsyncClient.send)
    return await send(client, request, stream=stream, **kwargs)


@_serialized_patch
def uninstall_redirect() -> None:
    """Restore the original ``httpx`` send methods.

    Decrements the refcount; only the matching last call actually
    restores the original HTTPX and aiohttp methods. Earlier calls are no-ops
    so coexisting ``LLMTracker`` instances don't tear down each
    other's patch on exit.
    """
    global _installed
    global _install_refcount
    if _install_refcount > 0:
        _install_refcount -= 1
    if _install_refcount > 0 or not _installed:
        return

    global _original_aiohttp_request
    aiohttp.ClientSession._request = _original_aiohttp_request
    _original_aiohttp_request = None
    for transport, original in _original_sync_send.items():
        transport.Client.send = original
        transport.AsyncClient.send = _original_async_send[transport]
    _original_sync_send.clear()
    _original_async_send.clear()
    _installed = False


# ---------------------------------------------------------------------------
# Subprocess interception — inject HTTPS_PROXY + CA bundle into spawned
# children so subprocess agents are tracked without per-agent boilerplate.
# ---------------------------------------------------------------------------

_original_popen_init: Optional[Callable] = None
_subprocess_installed = False
_subprocess_install_refcount = 0


def child_environment(proxy: str, bundle: str) -> Dict[str, str]:
    """One environment for automatic, explicit and gateway-backed children."""
    return {
        "HTTPS_PROXY": proxy, "HTTP_PROXY": proxy,
        "https_proxy": proxy, "http_proxy": proxy,
        "SSL_CERT_FILE": bundle, "REQUESTS_CA_BUNDLE": bundle,
        "NODE_EXTRA_CA_CERTS": bundle, "NODE_USE_ENV_PROXY": "1",
    }


def _session_env_for(active: "ActiveSession") -> Dict[str, str]:
    """Env vars routing a child process through *active*'s proxy port.

    Local mode: host is ``127.0.0.1`` and the CA bundle is the merged
    mitmproxy + certifi file under ``~/.mitmproxy``.  Remote mode: host
    and bundle are carried on the ``ActiveSession`` by ``RemoteBackend``.

    The ``_ensure_ca_bundle`` import is lazy so callers that never spawn
    a subprocess inside a ``track()`` scope never touch the filesystem.
    """
    if active.ca_bundle_path is not None:
        bundle = active.ca_bundle_path
    else:
        from ._backend import _ensure_ca_bundle

        bundle = _ensure_ca_bundle()
    host = active.proxy_host or "127.0.0.1"
    return child_environment(f"http://{host}:{active.port}", bundle)


@_serialized_patch
def install_subprocess_redirect() -> None:
    """Monkey-patch ``subprocess.Popen.__init__`` to inject session env.

    While an ``ActiveSession`` is set in the calling context, every new
    ``Popen`` (and therefore every ``subprocess.run`` / ``check_output`` /
    ``call`` / ``check_call``, which all go through ``Popen``) gets the
    session's ``HTTPS_PROXY`` + CA bundle keys merged into its env.

    Merge policy — *explicit beats implicit*:

    * ``env=None`` (the default — inherit ``os.environ``): build
      ``{**os.environ, **session_env}``.  The session wins over any
      ``HTTPS_PROXY`` the parent shell happened to set, because the
      user said nothing about env in this call.
    * ``env=<dict>`` (caller wrote an explicit env): build
      ``{**session_env, **user_env}``.  ``user_env`` wins on conflicts
      — a key the user *explicitly* set in this very call (e.g.
      ``HTTPS_PROXY`` pointed at a custom upstream for a test) must
      not be silently overridden.  The common case (``env={"PATH":
      ...}`` for non-LLM reasons) still gets tracking because the
      caller didn't write the session keys, so session_env fills them.

    Idempotent and refcounted, identical to :func:`install_redirect`.
    """
    global _original_popen_init, _subprocess_installed
    global _subprocess_install_refcount
    _subprocess_install_refcount += 1
    if _subprocess_installed:
        return

    original = _original_popen_init = subprocess.Popen.__init__

    def _patched_popen_init(self: Any, *args: Any, **kwargs: Any) -> None:
        active = _active_session_var.get()
        if active is not None:
            session_env = _session_env_for(active)
            # Popen also accepts env as its eleventh positional argument.
            user_env = args[10] if len(args) > 10 else kwargs.get("env")
            if user_env is None:
                env = {**os.environ, **session_env}
            else:
                # Preserve explicit overrides, including lowercase proxy aliases.
                env = dict(user_env)
                for name, value in session_env.items():
                    if name.endswith("_PROXY") and name.lower() in user_env:
                        value = user_env[name.lower()]
                    elif name.endswith("_proxy") and name.upper() in user_env:
                        value = user_env[name.upper()]
                    env.setdefault(name, value)
            if active.local_listener is not None:
                from ._loopback import route_child

                # Never redirect credentials through a caller-specified proxy.
                if all(env.get(k) == session_env[k] for k in
                       ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")):
                    route_child(env, active.local_listener)
            if len(args) > 10:
                args = (*args[:10], env, *args[11:])
            else:
                kwargs["env"] = env
        return original(self, *args, **kwargs)

    subprocess.Popen.__init__ = _patched_popen_init  # type: ignore[assignment]
    _subprocess_installed = True


@_serialized_patch
def uninstall_subprocess_redirect() -> None:
    """Restore the original ``subprocess.Popen.__init__``.

    Refcounted; the patch is removed only when the count drops to zero.
    """
    global _original_popen_init, _subprocess_installed
    global _subprocess_install_refcount
    if _subprocess_install_refcount > 0:
        _subprocess_install_refcount -= 1
    if _subprocess_install_refcount > 0 or not _subprocess_installed:
        return

    if _original_popen_init is not None:
        subprocess.Popen.__init__ = _original_popen_init  # type: ignore[assignment]

    _original_popen_init = None
    _subprocess_installed = False
