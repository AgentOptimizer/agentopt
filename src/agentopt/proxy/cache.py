"""API-level response cache for LLM calls.

Caches responses keyed by a hash of the request body (model + messages +
other parameters). On a cache hit the original response bytes are returned
directly, skipping the network round-trip.

Enabled by default; can be disabled via ``LLMTracker(cache=False)``.

When ``cache_dir`` is provided, entries are persisted to a SQLite database
inside that directory.  The DB is loaded into memory on init and dirty
entries are flushed back periodically (and on ``close()``) so the cache
survives process restarts without blocking the hot path with synchronous
I/O.
"""

import base64
import hashlib
import json
import logging
import math
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional, Set, Union

logger = logging.getLogger(__name__)

# Default interval (seconds) between automatic background flushes.
_DEFAULT_FLUSH_INTERVAL = 10.0

# Unknown gateway headers may select a customer account or workspace. Hash
# those by default. Only omit transport details and per-attempt identifiers.
_UNKEYED_HEADERS = frozenset({
    "connection", "keep-alive", "proxy-connection", "transfer-encoding",
    "content-length", "user-agent", "accept-encoding",
    "traceparent", "tracestate", "x-request-id", "request-id", "x-client-request-id",
    "x-ms-client-request-id", "x-correlation-id", "x-trace-id", "x-amzn-trace-id",
    "x-b3-traceid", "x-b3-spanid", "idempotency-key", "x-idempotency-key",
    "x-stainless-retry-count", "x-stainless-read-timeout",
    "amz-sdk-invocation-id", "amz-sdk-request",
})
# A gateway can echo arbitrary credentials or set new ones on a response.
_REPLAY_HEADERS = frozenset({"content-type", "content-language"})


def _allows_storage(name: str, value: str) -> bool:
    if name == "vary":
        # We cannot distinguish variants selected by a field we omit.
        return all(field.strip() != "*" and field.strip().lower() not in _UNKEYED_HEADERS
                   for field in value.split(","))
    if name in ("cache-control", "pragma"):
        for part in value.lower().split(","):
            directive, _, arg = part.partition("=")
            if directive.strip() in ("no-store", "no-cache", "private"):
                return False
            if directive.strip() in ("max-age", "s-maxage") and arg.strip(' "') == "0":
                return False
    return True


def _header_items(headers):
    """Keep repeated values distinct for HTTPX and mitmproxy."""
    if hasattr(headers, "multi_items"):
        return headers.multi_items()
    if hasattr(headers, "get_all"):
        return ((name, value) for name in headers for value in headers.get_all(name))
    return headers.items()


# Name of the SQLite database file inside the cache directory.
_DB_FILENAME = "cache.db"


def _make_cache_key(request_body: dict, request_url: str = "",
                    headers: Optional[Mapping[str, str]] = None,
                    cache_scope: Optional[str] = None) -> Optional[str]:
    """Scope stored response bytes to their endpoint, format and provider context."""
    body = dict(request_body)
    if body.get("stream") is False:
        del body["stream"]  # Omitted and false both request a non-streamed reply.
    vary: dict[str, list[str]] = {}
    if headers is not None:
        for name, value in _header_items(headers):
            name = name.lower()
            if not _allows_storage(name, value):
                return None
            if name not in _UNKEYED_HEADERS:
                vary.setdefault(name, []).append(value)
    # Earlier versions could mix anonymous requests with authenticated
    # calls through request hooks or unrecognized gateway headers.
    parts = ["response-v4", request_url, body, vary]
    # Ordinary Role-Model requests still share across roles and restarts.
    if cache_scope is not None:
        parts.append(cache_scope)
    canonical = json.dumps(parts, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass
class CacheEntry:
    """A cached LLM API response."""

    response_bytes: bytes
    response_headers: Dict[str, str] = field(default_factory=dict)
    latency_seconds: float = 0.0

    cacheable: bool = field(init=False, repr=False)

    def __post_init__(self):
        self.cacheable = all(
            _allows_storage(key.lower(), value) for key, value in self.response_headers.items()
        )
        self.response_headers = {
            key: value for key, value in self.response_headers.items()
            if key.lower() in _REPLAY_HEADERS
        }

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dict."""
        return {
            "response_bytes_b64": base64.b64encode(self.response_bytes).decode("ascii"),
            "response_headers": self.response_headers,
            "latency_seconds": self.latency_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CacheEntry":
        """Deserialize from a JSON-compatible dict."""
        headers = data.get("response_headers", {}) if isinstance(data, dict) else None
        if not isinstance(headers, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in headers.items()
        ):
            raise ValueError("Invalid cached headers")
        latency = data.get("latency_seconds", 0.0)
        if type(latency) not in (float, int) or not math.isfinite(latency) or latency < 0:
            raise ValueError("Invalid cached latency")
        body = base64.b64decode(data["response_bytes_b64"], validate=True)
        # Old caches could contain a billable receipt next to a truncated
        # stream or a provider error. Recheck replay eligibility on load.
        prefix = body.lstrip()
        receipt = None
        if prefix.startswith((b"data:", b"event:", b":", b"id:", b"retry:")):
            from .usage import extract_usage_streaming

            receipt = extract_usage_streaming(body, {}, "")
        elif prefix.startswith(b"["):
            from .usage import extract_usage

            # The model can be in the original URL, unavailable on reload.
            receipt = extract_usage(body, request_model="<cached>")
        if receipt is not None and not receipt.cacheable:
            raise ValueError("Incomplete or failed cached stream")
        return cls(
            response_bytes=body,
            response_headers=headers,
            latency_seconds=latency,
        )


class ResponseCache:
    """Thread-safe in-memory response cache with lazy SQLite persistence.

    Every entry is kept in memory until explicitly cleared.
    When ``cache_dir`` is set, entries are loaded from a SQLite database on
    init and dirty entries are flushed to the DB:

    * Periodically by a background daemon thread (every ``flush_interval``
      seconds, default 10).
    * Explicitly via :meth:`flush`.
    * Automatically when :meth:`close` is called (which ``LLMTracker.stop``
      calls for you).

    This keeps ``put`` and ``get`` free of disk I/O.

    Parameters
    ----------
    cache_dir : str or Path, optional
        Directory for the SQLite cache database (``cache.db``).
        If ``None`` (default), the cache is in-memory only.
    flush_interval : float, optional
        Seconds between automatic background flushes (default 10).
        Set to 0 to disable the background flush thread (manual /
        close-only flushing).
    """

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        flush_interval: float = _DEFAULT_FLUSH_INTERVAL,
        *,
        autostart: bool = True,
    ) -> None:
        self._store: Dict[str, CacheEntry] = {}
        self._lock = threading.Lock()
        # Serialize disk operations without blocking ordinary cache reads or puts.
        self._io_lock = threading.Lock()
        self._cache_dir: Optional[Path] = Path(cache_dir) if cache_dir else None

        # Dirty tracking — keys that need to be written on next flush
        self._dirty: Set[str] = set()

        # Background flush thread
        self._flush_interval = flush_interval
        self._flush_stop = threading.Event()
        self._flush_thread: Optional[threading.Thread] = None

        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._init_db()
            self._load_from_db()
            if autostart:
                self.start()

    # ------------------------------------------------------------------
    # SQLite helpers
    # ------------------------------------------------------------------

    @property
    def _db_path(self) -> Path:
        assert self._cache_dir is not None
        return self._cache_dir / _DB_FILENAME

    def _connect(self) -> sqlite3.Connection:
        """Open a connection to the cache database."""
        # Two processes enabling WAL on a new database can get SQLITE_BUSY
        # immediately, bypassing SQLite's normal busy timeout. Keep the whole
        # retry loop within the usual five-second connection timeout.
        deadline = time.monotonic() + 5
        delay = .005
        while True:
            conn = sqlite3.connect(str(self._db_path), timeout=max(0, deadline - time.monotonic()))
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                return conn
            except sqlite3.Error as exc:
                conn.close()
                remaining = deadline - time.monotonic()
                primary_code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
                if primary_code != sqlite3.SQLITE_BUSY or remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, .1)

    def _init_db(self) -> None:
        """Create the cache table if it does not exist."""
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    key         TEXT PRIMARY KEY,
                    data_json   TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _load_from_db(self) -> None:
        """Load all entries from the SQLite database into memory."""
        conn = self._connect()
        try:
            cursor = conn.execute("SELECT key, data_json FROM cache")
            loaded = 0
            for key, data_json in cursor:
                try:
                    data = json.loads(data_json)
                    entry = CacheEntry.from_dict(data)
                    if entry.cacheable:
                        self._store[key] = entry
                        loaded += 1
                except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
                    logger.warning("Skipping corrupt cache row %s: %s", key, exc)
            if loaded:
                logger.debug("Loaded %d cache entries from %s", loaded, self._db_path)
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Background flush thread
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start or resume periodic disk writes for an active tracker."""
        if self._cache_dir is None or self._flush_interval <= 0 or self._flush_thread is not None:
            return
        self._flush_stop.clear()
        self._flush_thread = threading.Thread(
            target=self._flush_loop, daemon=True, name="agentopt-cache-flush",
        )
        self._flush_thread.start()

    def _flush_loop(self) -> None:
        while not self._flush_stop.wait(timeout=self._flush_interval):
            try:
                self.flush()
            except sqlite3.Error:
                logger.warning("Cache database unavailable, will retry pending writes", exc_info=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, key: str) -> Optional[CacheEntry]:
        """Look up a cached response. Returns ``None`` on miss."""
        with self._lock:
            return self._store.get(key)

    def put(self, key: str, entry: CacheEntry) -> None:
        """Store a response in the cache. DB write is deferred to flush."""
        if not entry.cacheable:
            return
        with self._lock:
            self._store[key] = entry
            if self._cache_dir is not None:
                self._dirty.add(key)

    def flush(self) -> None:
        """Write all dirty entries to the database in a single transaction."""
        if self._cache_dir is None:
            return

        with self._io_lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        with self._lock:
            to_write = {k: self._store[k] for k in self._dirty if k in self._store}

        if not to_write:
            return

        conn = self._connect()
        try:
            conn.executemany(
                "INSERT OR REPLACE INTO cache (key, data_json) VALUES (?, ?)",
                [
                    (key, json.dumps(entry.to_dict(), ensure_ascii=True))
                    for key, entry in to_write.items()
                ],
            )
            conn.commit()
            logger.debug("Flushed %d cache entries to database", len(to_write))
            # Dirty keys are only cleared on success. If the write fails, they stay in _dirty for the next retry.
            with self._lock:
                for key, entry in to_write.items():
                    # A concurrent response may have replaced this snapshot.
                    if self._store.get(key) is entry:
                        self._dirty.discard(key)
        finally:
            conn.close()

    def clear(self) -> None:
        """Remove all cached entries and clear the database."""
        with self._io_lock:
            if self._cache_dir is not None:
                conn = self._connect()
                try:
                    conn.execute("DELETE FROM cache")
                    conn.commit()
                finally:
                    conn.close()
            with self._lock:
                self._store.clear()
                self._dirty.clear()

    def close(self) -> None:
        """Flush pending writes and stop the background thread."""
        if self._flush_thread is not None:
            self._flush_stop.set()
            self._flush_thread.join(timeout=5.0)
            self._flush_thread = None
        self.flush()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)
