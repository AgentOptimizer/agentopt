"""Build and dispatch ``CallRecord`` instances from raw upstream results.

Both interception paths — the in-process httpx wrapper and the mitmproxy
addon — reduce to the same five inputs: a session, the request body, the
response body, an upstream URL, a latency measurement, and a status. This
module owns the conversion to ``CallRecord`` so the two paths can't drift.

The token-extraction-failure surfacing rules (``<parse-failed>`` sentinel,
warn-once-per-host) live here too, because they're properties of the
recording semantics, not of either transport.
"""

from __future__ import annotations

import logging
import re
import threading
from datetime import datetime, timezone
from typing import Optional, Set
from urllib.parse import unquote_plus, urlparse, urlsplit

from .models import CallRecord, http_success
from .output_text import streamed_text
from .session import SessionInfo, SessionManager
from .usage import (
    PARSE_FAILED_MODEL,
    UsageExtractionError,
    extract_usage,
    extract_usage_streaming,
    provider_error_without_receipt,
)

logger = logging.getLogger(__name__)


_CREDENTIAL_PARAMS = frozenset({
    "key", "apikey", "xapikey", "xgoogapikey", "token", "apitoken", "accesstoken",
    "authtoken", "refreshtoken", "xauthtoken", "xapitoken", "xaccesstoken",
    "authorization", "clientsecret", "signature", "sig", "password",
    "xamzcredential", "xamzsecuritytoken", "xamzsignature", "xgoogcredential", "xgoogsignature",
})


def _record_url(url: str) -> str:
    """Redact credentials only on the ledger copy, preserving routing and cache keys."""
    parts = urlsplit(url)

    def scrub(query):
        fields = []
        for entry in query.split("&"):
            key, sep, value = entry.partition("=")
            name = unquote_plus(key).strip().casefold().replace("-", "").replace("_", "")
            if value and name in _CREDENTIAL_PARAMS:
                value = "[REDACTED]"
            fields.append(key + sep + value)
        return "&".join(fields)

    safe = parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1],
                          query=scrub(parts.query), fragment=scrub(parts.fragment))
    return url if safe == parts else safe.geturl()


class Recorder:
    """Builds ``CallRecord`` instances and hands them to a ``SessionManager``.

    Holds the warn-once-per-host set so we don't log-spam token-extraction
    failures across many requests to the same upstream.  Thread-safe — both
    the main thread (in-process httpx wrapper) and any number of mitmproxy
    addon threads can call ``record`` concurrently.
    """

    def __init__(self, session_manager: SessionManager) -> None:
        self._sm = session_manager
        self._stream_warned_hosts: Set[str] = set()
        self._lock = threading.Lock()

    def record(
        self,
        session: SessionInfo,
        request_body_json: dict,
        response_body: Optional[bytes],
        request_url: str,
        latency_seconds: float,
        *,
        cached: bool,
        is_streaming: bool,
        status_code: int = 200,
        error: Optional[str] = None,
        request_not_sent: bool = False,
    ) -> bool:
        """Add a call to the session and return whether its response can be cached.

        ``response_body`` is ``None`` only on the connection-failure path,
        where the caller already supplied an ``error`` message.  On any
        HTTP response (2xx, 4xx, 5xx) ``response_body`` is the raw bytes
        and we still record — non-2xx responses are real work that should
        appear in the ledger.
        """
        usage = None
        parse_err: Optional[str] = None
        model = request_body_json.get("model")
        if not isinstance(model, str) or not model.strip() or not model.isprintable():
            # GenerateContent requests place the chosen model in the URL.
            # modelVersion can be missing or be a dated provider snapshot.
            match = re.search(r"/models/([\w.-]+):(?:streamGenerateContent|generateContent)/?$",
                              urlparse(request_url).path)
            model = match[1] if match else None

        provider_failed = False
        if response_body is not None:
            sse = is_streaming and not response_body.lstrip().startswith((b"[", b"{"))
            try:
                if sse:
                    usage = extract_usage_streaming(
                        response_body, {**request_body_json, "model": model}, request_url,
                        interrupted=status_code == 0,
                    )
                else:
                    usage = extract_usage(response_body, request_model=model)
                provider_failed = usage.provider_failed
            except UsageExtractionError as exc:
                parse_err = str(exc)
                if http_success(status_code):
                    provider_failed = provider_error_without_receipt(response_body, sse=sse)

        prompt_tokens = 0
        completion_tokens = 0
        resp_body_for_record: dict = {}
        if usage is not None:
            model = model or usage.model
            prompt_tokens = usage.prompt_tokens
            completion_tokens = usage.completion_tokens
            resp_body_for_record = usage.response_body

        success = http_success(status_code)
        record_error = error or (None if success else f"HTTP {status_code}")
        # Surface token-extraction failures on otherwise-successful calls
        # loudly — silent zeros mask real proxy gaps.
        if usage is None and success and not error:
            parse_err = parse_err or "response body was empty"
            host = urlparse(request_url).hostname or "<unknown>"
            record_error = f"agentopt proxy could not extract token usage for {host}: {parse_err}"
            self._maybe_warn(host, parse_err)
            if not model:
                model = PARSE_FAILED_MODEL
        elif not model:
            model = "unknown"

        ledger_url = _record_url(request_url)
        if record_error and ledger_url != request_url:
            record_error = record_error.replace(request_url, ledger_url)
        self._sm.add_record(
            session.session_id,
            CallRecord(
                data_id=session.data_id,
                combo_id=session.combo_id,
                agent_id=session.agent_id,
                model=model,
                token_details=usage.token_details if usage else {},
                usage_measured=usage is not None,
                provider_failed=provider_failed,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_seconds=latency_seconds,
                request_url=ledger_url,
                request_body=request_body_json,
                response_body=resp_body_for_record,
                output_text=(streamed_text(response_body) or None)
                if response_body and success and (is_streaming or response_body.lstrip().startswith(b"["))
                else None,
                timestamp=datetime.now(timezone.utc).isoformat(),
                cached=cached,
                status_code=status_code,
                error=record_error,
                request_not_sent=request_not_sent,
            ),
        )
        return usage is not None and usage.cacheable

    def _maybe_warn(self, host: str, reason: str) -> None:
        with self._lock:
            if host in self._stream_warned_hosts:
                return
            self._stream_warned_hosts.add(host)
        logger.warning(
            "agentopt: call to %s succeeded but token usage could not be extracted — %s",
            host,
            reason,
        )
