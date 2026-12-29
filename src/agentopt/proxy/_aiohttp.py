"""Observe local aiohttp provider responses without rerouting the request.

Google GenAI uses this transport for async calls when aiohttp is installed.
Keep user-controlled TLS, authentication, timeouts and connection pooling intact.
"""
from __future__ import annotations

import json
import os
import threading
import time
from urllib.parse import urljoin, urlsplit
from urllib.request import proxy_bypass_environment

import aiohttp

from .providers import matches_llm_path
from .usage import decode_json_body, is_streaming_request


class _ObservedContent:
    """Forward the reader API and copy only chunks the consumer actually reads."""

    def __init__(self, reader, consume):
        self._reader = reader
        self._observer = consume

    def _consume(self, chunk, error, done=False):
        observer = self._observer
        if done or error is not None:
            self._observer = None
        if observer is not None:
            observer(chunk, error, done)

    def __getattr__(self, name):
        method = getattr(self._reader, name)
        if name not in ("readany", "readchunk", "readexactly", "readline", "readuntil"):
            return method

        async def read(*args, **kwargs):
            try:
                chunk = await method(*args, **kwargs)
            except BaseException as exc:
                self._consume(getattr(exc, "partial", None) or b"", exc)
                raise
            return self._seen(chunk)

        return read

    def _seen(self, chunk):
        self._consume(chunk[0] if isinstance(chunk, tuple) else chunk, None, self._reader.at_eof())
        return chunk

    async def read(self, n=-1):
        if n < 0:
            # A single read() can fail after receiving a complete receipt.
            # Observe each block on the way to EOF so those bytes survive.
            return b"".join([block async for block in self.iter_any()])
        try:
            chunk = await self._reader.read(n)
        except BaseException as exc:
            self._consume(b"", exc)
            raise
        return self._seen(chunk)

    def read_nowait(self, *args, **kwargs):
        return self._seen(self._reader.read_nowait(*args, **kwargs))

    async def _iterate(self, iterator):
        try:
            async for chunk in iterator:
                yield self._seen(chunk)
        except GeneratorExit:
            # Callers may switch iterators without closing the response.
            raise
        except BaseException as exc:
            self._consume(b"", exc)
            raise
        self._consume(b"", None, True)

    def __aiter__(self):
        return self._iterate(self._reader)

    def iter_any(self):
        return self._iterate(self._reader.iter_any())

    def iter_chunks(self):
        return self._iterate(self._reader.iter_chunks())

    def iter_chunked(self, n):
        return self._iterate(self._reader.iter_chunked(n))

    def set_exception(self, exc, *args, **kwargs):
        # ClientResponse.release/close aborts an unfinished stream this way.
        self._consume(b"", exc)
        return self._reader.set_exception(exc, *args, **kwargs)


def _body(options):
    data = options.get("data")
    if options.get("json") is not None:
        try:
            data = json.dumps(options["json"])
        except (TypeError, ValueError, RecursionError):
            return {}
    if isinstance(data, str):
        data = data.encode("utf-8", errors="replace")
    return decode_json_body(data) if isinstance(data, (bytes, bytearray)) else {}


class AiohttpObserver:
    """Per-session passive observer. Never replay, consume ahead, or alter headers."""

    def __init__(self, session, recorder):
        self._session = session
        self._recorder = recorder
        self._lock = threading.RLock()
        self._pending = set()
        self._closed = False

    def close(self):
        with self._lock:
            self._closed = True
            for consume in list(self._pending):
                consume(b"", RuntimeError("response not consumed before session exit"))

    async def request(self, send, client, method, url, options, active):
        # A request explicitly proxied by its owner may already be recorded
        # by the session MITM. Keep custom proxy chains entirely untouched.
        if method.upper() != "POST" or options.get("proxy") or getattr(client, "_default_proxy", None):
            return await send(client, method, url, **options)
        base = getattr(client, "_base_url", None)
        target = urljoin(str(base), str(url)) if base else str(url)
        parsed = urlsplit(target)
        if not matches_llm_path(parsed.path, active.path_patterns):
            return await send(client, method, url, **options)
        if client.trust_env:
            key = parsed.scheme + "_proxy"
            proxy = os.environ.get(key) or os.environ.get(key.upper())
            if (proxy and proxy.rstrip("/").endswith(f":{active.port}")
                    and not proxy_bypass_environment(parsed.hostname or "")):
                return await send(client, method, url, **options)

        data = _body(options)
        payload = bytearray()
        start = time.monotonic()
        status = 0

        def consume(chunk, error, done=False):
            with self._lock:
                if consume not in self._pending:
                    return
                payload.extend(chunk)
                if error is None and not done:
                    return
                self._pending.remove(consume)
                code = status if error is None else getattr(error, "status", 0)
                self._recorder.record(
                    self._session, data, bytes(payload), target, time.monotonic() - start,
                    cached=False, is_streaming=is_streaming_request(data, target), status_code=code,
                    request_not_sent=isinstance(error, (aiohttp.ClientConnectorError, aiohttp.InvalidURL)),
                    error=type(error).__name__ if error is not None else None,
                )
                payload.clear()

        with self._lock:
            observe = not self._closed
            if observe:
                self._pending.add(consume)
        if not observe:
            return await send(client, method, url, **options)
        try:
            response = await send(client, method, url, **options)
        except BaseException as exc:
            consume(b"", exc)
            raise
        status = response.status
        if response._body is not None or response.content.at_eof():
            consume(response._body or b"", None, True)
        else:
            response.content = _ObservedContent(response.content, consume)
        return response
