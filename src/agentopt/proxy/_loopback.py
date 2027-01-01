"""Route known child model URLs directly to this session's reverse listeners."""

from __future__ import annotations

import asyncio
import json
from typing import Callable
from urllib.parse import urlsplit

from mitmproxy.proxy.mode_servers import ServerInstance

# Only model configuration, never arbitrary *_URL, arguments, files or DNS.
_BASE_KEYS = ("OPENAI_BASE_URL", "OPENAI_API_BASE", "ANTHROPIC_BASE_URL")
_HOSTS = ("127.0.0.1", "localhost", "::1")


def local_origin(value: str) -> str | None:
    """Canonical authority only. Never pass credentials, paths or queries to the daemon."""
    if (not isinstance(value, str) or not value.startswith(("http://", "https://"))
            or any(c in value for c in ("\r", "\n", "\t", "\\"))):
        return None
    try:
        url = urlsplit(value)
        if url.hostname not in _HOSTS or url.username is not None or url.port == 0:
            return None
        host = "[::1]" if url.hostname == "::1" else url.hostname
        authority = f"{host}:{url.port}" if url.port else host
        origin = f"{url.scheme}://{authority}"
        if url.netloc.lower() == authority and value[:len(origin)].lower() == origin:
            return origin
        return None
    except ValueError:
        return None


def route_child(env: dict, listener: Callable[[str], int]) -> None:
    """Change only the child's copy. Forward the original API path verbatim."""
    def rewrite(mapping, key):
        value = mapping.get(key)
        origin = local_origin(value)
        if not origin:
            return False
        port = listener(origin)
        mapping[key] = f"{urlsplit(value).scheme}://127.0.0.1:{port}" + value[len(origin):]
        return True

    for key in _BASE_KEYS:
        rewrite(env, key)
    raw = env.get("OPENCODE_CONFIG_CONTENT")
    if not isinstance(raw, str) or not raw:
        return
    try:
        config = json.loads(raw)
    except (ValueError, RecursionError):
        return
    providers = config.get("provider") if isinstance(config, dict) else None
    if isinstance(providers, dict):
        changed = False
        for provider in providers.values():
            options = provider.get("options") if isinstance(provider, dict) else None
            if isinstance(options, dict):
                changed |= rewrite(options, "baseURL")
        if changed:
            env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config, separators=(",", ":"))


class LoopbackRoutes:
    """Lazy per-origin listeners, all owned by the session master's event loop."""

    def __init__(self):
        self._servers = {}
        self._lock = asyncio.Lock()
        self.ports: set[int] = set()

    async def open(self, origin, manager):
        if not origin or local_origin(origin) != origin:
            raise ValueError("Expected a local HTTP(S) model origin")
        async with self._lock:
            url = urlsplit(origin)
            if url.hostname == "127.0.0.1" and url.port in self.ports:
                return url.port
            if origin not in self._servers:
                server = ServerInstance.make(f"reverse:{origin}@127.0.0.1:0", manager)
                await server.start()
                if server.listen_addrs[0][1] == url.port:
                    await server.stop()
                    raise RuntimeError("Local model port is not listening")
                self._servers[origin] = server
                self.ports.add(server.listen_addrs[0][1])
            return self._servers[origin].listen_addrs[0][1]

    async def close(self):
        for server in self._servers.values():
            await server.stop()
        self._servers.clear()
        self.ports.clear()
