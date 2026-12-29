"""Local backend — runs the mitmproxy ``SessionMaster`` in this process.

The original ``LLMTracker`` implementation, lifted behind the
:class:`_Backend` interface so :class:`._remote_backend.RemoteBackend`
can ship as a sibling.  The daemon (:mod:`.daemon`) wraps a singleton
of this class to expose the surface over HTTP.

Nothing in this module reaches outside the proxy package — :mod:`._backend`
owns the ABC and the shared CA-bundle helpers.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterator, List, Optional, Tuple, Union

from ._backend import _Backend, _ensure_ca_bundle
from .cache import ResponseCache
from .interceptor import (
    ActiveSession,
    LocalHandler,
    _active_session_var,
    install_redirect,
    child_environment,
    install_subprocess_redirect,
    uninstall_redirect,
    uninstall_subprocess_redirect,
)
from .mitm_runner import SessionMaster
from .models import CallRecord
from .providers import ProviderRegistry
from .recording import Recorder
from .session import SessionInfo, SessionManager
from .usage import UsageExtractionError

if TYPE_CHECKING:
    from agentopt.routing.base import Router

logger = logging.getLogger(__name__)


class LocalBackend(_Backend):
    """In-process backend: per-session mitmproxy + httpx monkey-patch."""

    _DEFAULT_CACHE_DIR = ".agentopt_cache"

    def __init__(
        self,
        cache: bool = True,
        cache_dir: Optional[Union[str, Path]] = _DEFAULT_CACHE_DIR,
    ) -> None:
        self._active = False
        self._response_cache = ResponseCache(cache_dir=cache_dir, autostart=False) if cache else None
        self._session_manager = SessionManager()
        self._registry = ProviderRegistry()
        self._recorder = Recorder(self._session_manager)
        # session_id -> SessionMaster
        self._masters: Dict[str, SessionMaster] = {}
        self._unpublished: set[str] = set()
        self._masters_lock = threading.RLock()
        self._lifecycle = threading.Condition(self._masters_lock)
        self._starting = 0
        self._stopping = False

    # -- lifecycle ----------------------------------------------------

    def start(self) -> None:
        """Install httpx + subprocess redirects.  Masters spin up per-track()."""
        with self._lifecycle:
            while self._stopping:
                self._lifecycle.wait()
            if self._active:
                return
            if self._masters:
                raise RuntimeError("Retry stop() to close remaining sessions before restart")
            if self._response_cache is not None:
                self._response_cache.start()
            install_redirect()
            install_subprocess_redirect()
            self._active = True

    def stop(self) -> None:
        """Stop accepting sessions and drain all already-started registrations."""
        with self._lifecycle:
            while self._stopping:
                self._lifecycle.wait()
            if not self._active and not self._masters:
                return
            uninstall = self._active
            self._stopping = True
            self._active = False
            self._lifecycle.notify_all()
            while self._starting:
                self._lifecycle.wait()
            sessions = list(self._masters)
        try:
            errors = []
            for session_id in sessions:
                try:
                    self.close_session(session_id)
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise RuntimeError("Proxy shutdown incomplete; retry stop()") from errors[0]
            self._session_manager.force_end_all()
            # SessionManager already retains ended records. Copying them to
            # _records would make every subsequent public query count twice.
            if self._response_cache is not None:
                self._response_cache.close()
        finally:
            if uninstall:
                uninstall_subprocess_redirect()
                uninstall_redirect()
            with self._lifecycle:
                self._stopping = False
                self._lifecycle.notify_all()

    # -- session management ------------------------------------------

    def open_session(
        self,
        data_id: Optional[str] = None,
        combo_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        router: Optional["Router"] = None,
        cache_scope: Optional[str] = None,
        tracker_id: Optional[str] = None,
    ) -> Tuple[SessionInfo, int]:
        """Create a session + start its ``SessionMaster``.  No ContextVar.

        Imperative counterpart to :meth:`track`.  Used by the daemon
        (:mod:`.daemon`) where session lifecycle is driven by HTTP
        endpoints, not a context manager.

        When a *router* is supplied, the session's mitmproxy addon
        applies it to every subprocess request; the in-process
        ``LocalHandler`` is constructed by :meth:`track`, not here.
        """
        with self._lifecycle:
            if not self._active:
                raise RuntimeError("call backend.start() before opening a session")
            self._starting += 1
        session = master = None
        try:
            session = self._session_manager.create_session(
                data_id=data_id, combo_id=combo_id, agent_id=agent_id,
                cache_scope=cache_scope, tracker_id=tracker_id,
            )
            master = SessionMaster(
                session=session,
                registry=self._registry,
                recorder=self._recorder,
                cache=self._response_cache,
                router=router,
            )
            port = master.start()
            with self._lifecycle:
                if not self._active:
                    raise RuntimeError("tracker stopped while the session was starting")
                self._masters[session.session_id] = master
        except Exception:
            try:
                if master is not None:
                    master.stop()
            except Exception:
                with self._masters_lock:
                    self._masters[session.session_id] = master
                    self._unpublished.add(session.session_id)
                logger.exception(
                    "Failed to stop SessionMaster after startup failure for session %s",
                    session.session_id if session is not None else "not-created",
                )
            else:
                if session is not None:
                    self._session_manager.end_session(session.session_id, discard_empty=True)
            raise
        finally:
            with self._lifecycle:
                self._starting -= 1
                self._lifecycle.notify_all()
        return session, port

    def local_listener(self, session_id: str, origin: str) -> int:
        with self._masters_lock:
            return self._masters[session_id].local_listener(origin)

    def close_session(self, session_id: str) -> None:
        """Stop the session's ``SessionMaster`` and archive its records."""
        with self._masters_lock:
            master = self._masters.get(session_id)
            if master is not None:
                master.stop()
                del self._masters[session_id]
            self._session_manager.end_session(session_id, discard_empty=session_id in self._unpublished)
            self._unpublished.discard(session_id)

    def close(self):
        self.stop()

    @contextmanager
    def track(
        self,
        data_id: Optional[str] = None,
        combo_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        router: Optional["Router"] = None,
        cache_scope: Optional[str] = None,
    ) -> Iterator[SessionInfo]:
        """Create a tracking session with its own mitmproxy port.

        Sets the ``_active_session_var`` ContextVar so the in-process
        httpx patch records calls into this session.  Eagerly starts a
        ``SessionMaster`` so subprocesses can use ``get_session_env``
        without further setup.

        If *router* is given, it applies to both the in-process httpx
        path and the subprocess mitmproxy addon for this session.
        """
        session, port = self.open_session(
            data_id=data_id, combo_id=combo_id, agent_id=agent_id, router=router,
            cache_scope=cache_scope,
        )
        handler = LocalHandler(
            session=session,
            recorder=self._recorder,
            cache=self._response_cache,
            router=router,
        )
        active = ActiveSession(
            session=session,
            port=port,
            path_patterns=self._registry.path_patterns,
            handler=handler,
            local_listener=lambda origin: self.local_listener(session.session_id, origin),
        )
        token = _active_session_var.set(active)

        try:
            yield session
        finally:
            _active_session_var.reset(token)
            handler.aiohttp.close()
            self.close_session(session.session_id)

    def get_session_env(self, session: SessionInfo) -> Dict[str, str]:
        """Return env vars that route a subprocess through this session's port."""
        with self._masters_lock:
            master = self._masters.get(session.session_id)
        assert master is not None, (
            f"no SessionMaster for {session.session_id}; "
            "is the session inside its track() scope?"
        )
        bundle = _ensure_ca_bundle()
        return child_environment(f"http://127.0.0.1:{master.port}", bundle)

    # -- provider registry -------------------------------------------

    def register_provider(
        self, name: str, base_url: str, path_patterns: tuple,
    ) -> None:
        """Add or replace a provider.

        The shared ``ProviderRegistry`` is updated for both interception
        paths: the subprocess addon sees the new intercept hostname
        immediately via the shared reference, and the in-process httpx
        patch picks up the new path patterns at the next ``track()``
        entry (which snapshots ``registry.path_patterns`` onto the
        ``ActiveSession``).
        """
        self._registry.register(name, base_url, path_patterns)

    # -- cache management --------------------------------------------

    def flush_cache(self) -> None:
        """Flush dirty cache entries to disk immediately."""
        if self._response_cache is not None:
            self._response_cache.flush()

    def clear_cache(self) -> None:
        """Clear all cached responses and database rows."""
        if self._response_cache is not None:
            self._response_cache.clear()

    # -- record queries ----------------------------------------------

    def _all_records(self, *, tracker_id: Optional[str] = None) -> List[CallRecord]:
        """Gather records from both the local archive and live sessions."""
        return self._session_manager.get_all_records(tracker_id=tracker_id)

    def get_records(
        self,
        data_id: Optional[str] = None,
        combo_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        *, tracker_id: Optional[str] = None,
    ) -> List[CallRecord]:
        """Return ``CallRecord`` list, filtered by any combination of IDs."""
        result = []
        for r in self._all_records(tracker_id=tracker_id):
            if data_id is not None and r.data_id != data_id:
                continue
            if combo_id is not None and r.combo_id != combo_id:
                continue
            if agent_id is not None and r.agent_id != agent_id:
                continue
            result.append(r)
        return result

    def get_usage(
        self,
        data_id: Optional[str] = None,
        combo_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        *, tracker_id: Optional[str] = None,
    ) -> Dict[str, Tuple[int, int]]:
        """Return aggregated ``{model: (input_tokens, output_tokens)}``."""
        records = self.get_records(
            data_id=data_id, combo_id=combo_id, agent_id=agent_id, tracker_id=tracker_id
        )
        totals: Dict[str, List[int]] = {}
        for r in records:
            if r.usage_unavailable:
                raise UsageExtractionError(
                    "Token usage is unavailable for a successful model call. "
                    "Enable provider usage reporting (stream_options.include_usage for OpenAI streams)."
                )
            if r.model not in totals:
                totals[r.model] = [0, 0]
            totals[r.model][0] += r.prompt_tokens
            totals[r.model][1] += r.completion_tokens
        return {k: (v[0], v[1]) for k, v in totals.items()}

    def get_cached_latency(
        self,
        data_id: Optional[str] = None,
        combo_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        *, tracker_id: Optional[str] = None,
    ) -> float:
        """Return total latency (seconds) from cached responses."""
        records = self.get_records(
            data_id=data_id, combo_id=combo_id, agent_id=agent_id, tracker_id=tracker_id
        )
        return sum(r.latency_seconds for r in records if r.cached)

    def clear(self) -> None:
        """Clear all locally archived records."""
        self._session_manager.clear_ended()
