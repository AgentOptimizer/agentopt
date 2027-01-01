"""Per-evaluation attribution and explicit usage for non-proxied harnesses."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
import hashlib
import inspect
import json
import logging
import math
from threading import Lock

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .harness import ModelHarnessPair, configuration_fields
from .model_price import token_charge
from .proxy import LLMTracker
from .proxy.models import http_success
from .submission_format import TOKEN_FIELDS, token_details_fit


_current = ContextVar("agentopt_evaluation", default=None)
_receipt_sink = ContextVar("agentopt_receipt_sink", default=None)


@contextmanager
def _capture_receipts(sink):
    """Bind a journal callback to one dispatched evaluation and its workers."""
    token = _receipt_sink.set(sink)
    try:
        yield
    finally:
        _receipt_sink.reset(token)


# Let an already dispatched synchronous call settle a nearby receipt while
# bounding the delay before the selector propagates cancellation.
_RECEIPT_GRACE_SECONDS = 0.35


def _discard_cancelled_result(job):
    # Sync factories may return a coroutine after the event loop has closed.
    # Close it without dispatching any post-cancellation work.
    if not job.cancelled() and job.exception() is None:
        result = job.result()
        if inspect.iscoroutine(result) and inspect.getcoroutinestate(result) == inspect.CORO_CREATED:
            result.close()


class ModelCall(BaseModel):
    """Safe local measurements. No prompts, responses, headers or session credentials."""
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)
    model: str = Field(min_length=1)
    role: str | None = None
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    token_details: dict[str, int] = Field(default_factory=dict)
    unproxied: bool = False
    status_code: int = Field(default=200, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    latency_seconds: float | None = Field(default=None, ge=0)
    cached: bool = False
    source: str = Field(pattern="^(manual|proxy)$")

    @model_validator(mode="after")
    def valid(self):
        if not self.model.strip() or not self.model.isprintable():
            raise ValueError("Supply the actual model ID")
        if (self.prompt_tokens is None) != (self.completion_tokens is None):
            raise ValueError("Report both token counts or neither")
        if self.token_details:
            if self.prompt_tokens is None or any(n < 0 for n in self.token_details.values()):
                raise ValueError("Token details require nonnegative counts and both totals")
            if self.token_details.keys() - TOKEN_FIELDS:
                raise ValueError("Unknown token detail")
            if not token_details_fit(self.token_details, self.prompt_tokens, self.completion_tokens):
                raise ValueError("Token breakdown exceeds the reported totals")
        if self.source == "proxy" and self.unproxied:
            raise ValueError("Proxy calls cannot be marked unproxied")
        if self.source == "proxy" and self.cost_usd is not None:
            raise ValueError("Proxy costs are computed from usage")
        if self.source == "manual" and self.cached and self.latency_seconds is None:
            raise ValueError("Cached calls require the original latency")
        return self

    @property
    def usage_unavailable(self):
        return self.prompt_tokens is None and self.cost_usd is None

    def price(self, prices):
        if self.cost_usd is not None or self.prompt_tokens is None:
            return self.cost_usd
        amount = token_charge(self.model, self.prompt_tokens, self.completion_tokens, self.token_details, prices)
        return None if amount is None else float(amount)


class ReportedCall(ModelCall):
    data_id: str = Field(exclude=True)
    combo_id: str = Field(exclude=True)

    @property
    def agent_id(self):
        return self.role


def call_totals(calls, prices):
    inputs, outputs, costs, charges = {}, {}, [], []
    for call in calls:
        if call.prompt_tokens is not None:
            inputs[call.model] = inputs.get(call.model, 0) + call.prompt_tokens
            outputs[call.model] = outputs.get(call.model, 0) + call.completion_tokens
        cost = call.price(prices)
        costs.append(cost)
        if not call.cached:
            charges.append(cost)

    def total(values):
        return None if None in values else math.fsum(values)

    return inputs, outputs, total(costs), total(charges)


def resolve_role(role, model, config):
    if role is not None:
        return role
    # Internal callers have already normalized pairs to actual model IDs.
    matches = [name for name, primary in config.items() if primary == model]
    return matches[0] if len(matches) == 1 else None


def proxy_calls(tracker, data_id):
    if isinstance(tracker, LLMTracker):
        records = tracker.get_records(data_id=data_id)
    else:
        records = [r for r in tracker.get_records() if r.data_id == data_id]
    # Nested role sessions can be archived in a different order from their calls.
    if len(records) > 1 and all(getattr(r, "timestamp", None) for r in records):
        return sorted(records, key=lambda r: r.timestamp)
    return records


def _cache_scope(combo):
    """Scope only harness evaluations, using stable public candidate fields."""
    fields = configuration_fields(combo)
    if not fields.get("harnesses"):
        return None
    identity = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(identity.encode()).hexdigest()


class EvaluationContext:
    def __init__(self, tracker, data_id, combo_id, combo, session, *, workers=None):
        self.data_id = data_id
        self.combo_id = combo_id
        self._tracker = tracker
        self._models = configuration_fields(combo)["combo"]
        self._cache_scopes = {name: _cache_scope({name: value}) for name, value in combo.items()}
        self._scope = ContextVar("role_session", default=(None, session))
        self._calls = {}
        self._lock = Lock()
        self._receipt_sink = _receipt_sink.get()
        self._workers = workers
        self._unfinished_sync = False

    async def _run_sync(self, fn, /, *args, **kwargs):
        """Keep attribution active while a cancelled worker settles its receipts."""
        if self._workers is None:
            return await asyncio.to_thread(fn, *args, **kwargs)
        job = self._workers.submit(copy_context().run, fn, *args, **kwargs)
        worker = asyncio.wrap_future(job)
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            if job.cancel():  # A queued call can still be prevented.
                raise
            job.add_done_callback(_discard_cancelled_result)
            if not worker.done():
                self._unfinished_sync = True
                try:
                    await asyncio.wait((worker,), timeout=_RECEIPT_GRACE_SECONDS)
                finally:
                    if not worker.done():
                        worker.cancel()
                    elif not worker.cancelled() and worker.exception() is None:
                        self._unfinished_sync = False
            raise

    @contextmanager
    def role(self, name):
        """Isolate each role in a tracker session, including subprocess traffic."""
        if name not in self._models:
            raise ValueError("Unknown evaluation role")
        if isinstance(self._tracker, LLMTracker):
            with self._tracker.track(
                data_id=self.data_id, combo_id=self.combo_id, agent_id=name,
                cache_scope=self._cache_scopes[name],
            ) as session:
                with self._activate(name, session):
                    yield self
        else:
            with self._activate(name, self._scope.get()[1]):
                yield self

    @contextmanager
    def _activate(self, role, session):
        token = self._scope.set((role, session))
        try:
            yield
        finally:
            self._scope.reset(token)

    def _reported_calls(self, *, closing=False):
        with self._lock:
            if closing:
                # An abandoned synchronous worker can outlive this evaluation.
                self._receipt_sink = None
            return tuple(self._calls.values())

    def cached_latency(self):
        calls = self._reported_calls()
        if not calls:
            return 0.0
        records = proxy_calls(self._tracker, self.data_id)
        return math.fsum(c.latency_seconds for c in calls
                         if c.cached and (not records or c.unproxied))

    def session_env(self):
        """Return only the tracker-provided child process environment overrides."""
        return self._tracker.get_session_env(self._scope.get()[1])

    def report_usage(self, call_id: str, *, model: str, role: str | None = None,
                     prompt_tokens: int | None = None, completion_tokens: int | None = None,
                     cost_usd: float | None = None, latency_seconds: float | None = None,
                     cached: bool = False, unproxied: bool = False, token_details: dict[str, int] | None = None) -> None:
        """Report a call outside proxy coverage. Repeating an identical ID is idempotent.

        Token details are subsets of the reported input and output totals.
        """
        if type(call_id) is not str or not call_id.strip() or type(model) is not str:
            raise ValueError("Expected a call ID and the actual called model name")
        if role is not None and role not in self._models:
            raise ValueError("Unknown explicit role")
        call = ReportedCall(data_id=self.data_id, combo_id=self.combo_id, model=model,
                            role=resolve_role(role or self._scope.get()[0], model, self._models),
                            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                            token_details={} if token_details is None else token_details,
                            cost_usd=cost_usd, latency_seconds=latency_seconds, cached=cached,
                            source="manual", unproxied=unproxied)
        with self._lock:
            if call_id in self._calls:
                if self._calls[call_id] != call:
                    raise ValueError("Conflicting reports for the same call ID")
                return
            self._calls[call_id] = call
            if self._receipt_sink is not None and not cached:
                self._receipt_sink(call)


def current_evaluation() -> EvaluationContext:
    context = _current.get()
    if context is None:
        raise RuntimeError("No active AgentOpt evaluation")
    return context


@contextmanager
def evaluation_scope(tracker, data_id, combo_id, combo, manual, *, workers=None, unmetered=None):
    paired = any(isinstance(candidate, ModelHarnessPair) for candidate in combo.values())
    # Unattributed calls can depend on the whole combination. Explicit role
    # sessions below only depend on that role's own candidate.
    kwargs = {"cache_scope": _cache_scope(combo)} if paired and isinstance(tracker, LLMTracker) else {}
    with tracker.track(data_id=data_id, combo_id=combo_id, **kwargs) as session:
        context = EvaluationContext(tracker, data_id, combo_id, combo, session, workers=workers)
        token = _current.set(context)
        try:
            yield context
        finally:
            _current.reset(token)
            if context._unfinished_sync and unmetered is not None:
                unmetered.add(data_id)
            reported = context._reported_calls(closing=True)
            records = proxy_calls(tracker, data_id) if paired or reported else []
            if reported:
                # Only add receipts explicitly identified as outside proxy coverage.
                # Model and token counts alone cannot distinguish retries from duplicates.
                extra = tuple(c for c in reported if not records or c.unproxied)
                if len(extra) != len(reported):
                    logging.getLogger(__name__).warning(
                        "Ignoring manual usage for a proxy-tracked evaluation. "
                        "Mark only separate calls outside the proxy as unproxied=True.")
                if extra:
                    manual[data_id] = extra
    if paired and records and not manual.get(data_id) and not any(
        http_success(getattr(r, "status_code", 200)) and not getattr(r, "provider_failed", False)
        for r in records
    ):
        raise RuntimeError("All tracked provider requests failed")
