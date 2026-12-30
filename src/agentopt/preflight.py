"""Optional checks over the declared search space, before selector construction."""
from __future__ import annotations

import inspect
import math
from contextlib import nullcontext
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from typing import Any, Callable, Protocol

from .base_models import ModelsConfig
from .evaluation import EvaluationContext
from .harness import ModelHarnessPair, candidate_label, validate_models


class _KeywordContextRun(Protocol):
    def __call__(self, model: str, question: Any, /, *, context: EvaluationContext) -> Any: ...


class HarnessAdapter(Protocol):
    """A Python object can implement this directly. validate_local(model) is optional."""
    harness: str

    @property
    def run(self) -> Callable[[str, Any], Any] | Callable[[str, Any, EvaluationContext], Any] | _KeywordContextRun: ...


def adapter_pair(model: str, adapter: HarnessAdapter) -> ModelHarnessPair:
    """Bind a local harness instance to a model, keeping only public identity in saved output."""
    if not callable(getattr(adapter, "run", None)) or not hasattr(adapter, "harness"):
        raise ValueError("Supply a named harness with a callable run method")
    pair = ModelHarnessPair(model, adapter.harness, getattr(adapter, "harness_version", None),
                           getattr(adapter, "harness_config_id", None))
    object.__setattr__(pair, "_adapter", adapter)
    return pair


_IDENTITY_CHANGED = "Harness identity changed. Rebuild the candidates with adapter_pair"


def _matches_identity(pair, adapter):
    try:
        return (getattr(adapter, "harness", None) == pair.harness
                and getattr(adapter, "harness_version", None) == pair.harness_version
                and getattr(adapter, "harness_config_id", None) == pair.harness_config_id)
    except Exception:
        # A dynamic property may no longer be readable. Keep private details
        # out of errors and preserve any probe charges in the report.
        return False


def _validate_bound_identity(pair):
    if isinstance(pair, ModelHarnessPair) and pair._adapter is not None:
        if not _matches_identity(pair, pair._adapter):
            raise ValueError(_IDENTITY_CHANGED)


def _bound_run(pair):
    _validate_bound_identity(pair)
    return pair._adapter.run


def _single_role_agent(models):
    """Dispatch a user-supplied harness. Multi-role orchestration stays with the user's Agent."""
    validate_models(models)
    if len(models) != 1:
        raise TypeError("Supply agent= for a workflow with multiple roles")
    role, candidates = next(iter(models.items()))
    two_arguments = set()
    keyword_context = set()
    for candidate in candidates:
        if not isinstance(candidate, ModelHarnessPair) or candidate._adapter is None:
            raise TypeError("Supply agent= or bind each single-role candidate with adapter_pair(model, harness)")
        if inspect.isclass(candidate._adapter):
            raise TypeError("Supply a harness instance to adapter_pair")
        run = _bound_run(candidate)
        try:
            signature = inspect.signature(run)
        except (TypeError, ValueError):
            continue  # Native callables may have no Python signature.
        # Decide before execution. Retrying on TypeError could repeat a paid call.
        # Prefer an explicitly named context even when it has a default.
        # Do not inject it into arbitrary **kwargs passed on to a provider.
        param = signature.parameters.get("context")
        if param and param.kind == param.POSITIONAL_ONLY:
            # An optional third positional-only context binds with two
            # arguments too. Pass the evaluation context explicitly.
            if tuple(signature.parameters).index("context") != 2:
                raise TypeError("Expected run(model, question, context)")
            try:
                signature.bind(candidate.model, None, None)
            except TypeError as exc:
                raise TypeError("Expected run(model, question, context)") from exc
            continue
        if param and param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
            try:
                signature.bind(candidate.model, None, context=None)
            except TypeError as exc:
                # Positional fallback could silently bind context to a timeout.
                raise TypeError("Expected run(model, question, context)") from exc
            keyword_context.add(candidate)
            continue
        try:
            signature.bind(candidate.model, None)
        except TypeError:
            try:
                signature.bind(candidate.model, None, None)
            except TypeError as exc:
                raise TypeError("Expected run(model, question) or run(model, question, context)") from exc
        else:
            two_arguments.add(candidate)

    class HarnessAgent:
        def __init__(self, combo):
            self.pair = combo[role]

        async def run(self, question):
            from .evaluation import current_evaluation

            pair = self.pair
            run = _bound_run(pair)
            with current_evaluation().role(role) as context:
                args = (pair.model, question)
                kwargs = {}
                if pair in keyword_context:
                    kwargs["context"] = context
                elif pair not in two_arguments:
                    args += (context,)
                if inspect.iscoroutinefunction(run):
                    return await run(*args, **kwargs)
                answer = await context._run_sync(run, *args, **kwargs)
                return await answer if inspect.isawaitable(answer) else answer

    return HarnessAgent


class CheckState(StrEnum):
    PASS = "PASS"
    FAILED = "FAILED"
    WARNING = "WARNING"
    UNCHECKED = "UNCHECKED"


@dataclass(frozen=True)
class Check:
    state: CheckState
    message: str
    cost_usd: float | None = None

    def __post_init__(self):
        if not isinstance(self.state, CheckState) or not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("Return a Check with a CheckState and an explanation")
        if self.cost_usd is not None and not _amount(self.cost_usd):
            raise ValueError("Invalid probe cost")


def _amount(n):
    try:
        return type(n) in (int, float) and math.isfinite(n) and n >= 0
    except OverflowError:
        return False


@dataclass(frozen=True)
class Probe:
    """Contract for one synthetic request with retries disabled."""
    max_cost_usd: float
    prompt: str = "Reply OK."
    max_output_tokens: int = 4
    timeout_seconds: int = 10


@dataclass(frozen=True)
class Preflight:
    mode: str = "none"
    on_failure: str = "raise"
    validate_local: Callable[[str, Any], Check] | None = None
    adapters: tuple[HarnessAdapter, ...] = ()
    live_probe: Callable[[str, Any, Probe], Check] | None = None
    max_requests: int = 0
    max_cost_usd: float = 0
    per_request_usd: float = 0


@dataclass(frozen=True)
class CheckResult:
    role: str
    candidate: str
    check: Check


@dataclass(frozen=True)
class PreflightReport:
    results: tuple[CheckResult, ...]
    requests: int
    cost_usd: float | None
    restored_requests: int = 0
    restored_cost_usd: float | None = 0.0


class PreflightError(ValueError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def preflight(models: ModelsConfig, options: Preflight = Preflight()) -> tuple[ModelsConfig, PreflightReport]:
    """Return (filtered models, report). No Agent or dataset is used for checks."""
    return _preflight(models, options)


def _preflight(models, options, journal=None):
    validate_models(models)
    if not isinstance(options, Preflight) or options.mode not in ("none", "local", "live"):
        raise ValueError("Expected Preflight with mode none, local or live")
    if options.on_failure not in ("raise", "skip"):
        raise ValueError("on_failure must be raise or skip")
    live = options.mode == "live"
    if live and not (callable(options.live_probe) and type(options.max_requests) is int and options.max_requests > 0
                     and _amount(options.max_cost_usd) and _amount(options.per_request_usd)
                     and options.max_cost_usd >= options.per_request_usd > 0):
        raise ValueError("Live checks require a live_probe, max_requests, max_cost_usd and positive per_request_usd")
    if options.validate_local is not None and not callable(options.validate_local):
        raise ValueError("Expected an offline validation callback")
    registry = {}
    for adapter in options.adapters:
        key = adapter_pair("probe", adapter)
        if key in registry:
            raise ValueError("Duplicate adapter identity")
        registry[key] = adapter
    entries: list[CheckResult] = []
    requests = 0
    spent = Fraction(0)
    restored = 0
    previous = Fraction(0)
    position = -1
    bindings = {}
    invalidated = set()

    def report():
        return PreflightReport(tuple(entries), requests, None if spent is None else float(spent),
                               restored, None if previous is None else float(previous))

    def adapter_for(candidate):
        if not isinstance(candidate, ModelHarnessPair):
            return None
        if candidate._adapter is not None or not registry:
            return candidate._adapter
        key = ModelHarnessPair("probe", candidate.harness, candidate.harness_version, candidate.harness_config_id)
        return registry.get(key)

    def identity_failure(role, candidate):
        adapter = adapter_for(candidate)
        if adapter is not None and ((role, candidate) in invalidated or not _matches_identity(candidate, adapter)):
            return Check(CheckState.FAILED, _IDENTITY_CHANGED)
        return None

    def offline(role, candidate):
        if options.mode == "none":
            return Check(CheckState.UNCHECKED, "Structural validation only")
        if options.validate_local:
            return options.validate_local(role, candidate)
        if isinstance(candidate, ModelHarnessPair) and (registry or candidate._adapter is not None):
            adapter = adapter_for(candidate)
            if adapter is None:
                return Check(CheckState.FAILED, "Register an adapter matching this harness version and configuration")
            validate = getattr(adapter, "validate_local", None)
            if validate is not None:
                return validate(candidate.model)
        return Check(CheckState.UNCHECKED, "Supply validate_local to check offline dependencies")

    def local(role, candidate):
        try:
            check = offline(role, candidate)
        except Exception as exc:
            check = Check(CheckState.FAILED, f"Offline check raised {type(exc).__name__}. Check dependencies")
        if not isinstance(check, Check) or check.cost_usd is not None:
            raise ValueError("Offline checks must return an unbilled Check")
        return check

    def probe(role, candidate):
        nonlocal spent, requests, position
        # The journal follows candidate order, including locally rejected slots.
        # Only dispatched requests count toward the separate probe budget.
        position += 1
        if adapter_for(candidate) is not None:
            bindings[position] = (role, candidate)
        if journal is not None and position < len(journal.records):
            record = journal.records[position]
            state, cost = record
            if cost is None:
                return Check(CheckState.FAILED, _IDENTITY_CHANGED)
            check = Check(CheckState(state), "Restored from the checkpoint's probe history", cost)
            if cost > options.per_request_usd:
                entries.append(CheckResult(role, candidate_label(candidate), check))
                raise PreflightError("Saved probe exceeded its per-request limit", report())
            return check
        failure = identity_failure(role, candidate)
        if failure is not None:
            if journal is not None:
                try:
                    journal.skip()
                except OSError as exc:
                    raise PreflightError("Cannot persist the skipped probe", report()) from exc
            return failure
        limit = Fraction(str(options.per_request_usd))
        if requests + restored >= options.max_requests or previous + spent + limit > Fraction(str(options.max_cost_usd)):
            raise PreflightError("Insufficient probe budget. Increase limits or narrow candidates", report())
        if journal is not None:
            try:
                journal.reserve()
            except OSError as exc:
                raise PreflightError("Cannot reserve the next probe on disk", report()) from exc
        requests += 1
        try:
            check = options.live_probe(role, candidate, Probe(options.per_request_usd))
        except Exception as exc:
            check = Check(CheckState.FAILED, f"Live probe raised {type(exc).__name__}")
        if not isinstance(check, Check) or check.cost_usd is None:
            spent = None
            entries.append(CheckResult(role, candidate_label(candidate), Check(CheckState.FAILED, "Probe charge unavailable")))
            raise PreflightError("Unknown live expense. Reconcile before retrying", report())
        spent += Fraction(str(check.cost_usd))
        # A callback can change its own adapter or a previously checked
        # one. Save those rejections atomically with the charge, even if the
        # next probe cannot run (budget, crash, or unavailable dependency).
        changed = {i: pair for i, pair in bindings.items() if identity_failure(*pair) is not None}
        invalidated.update(changed.values())
        for i in changed:
            del bindings[i]
        if journal is not None:
            try:
                journal.settle(check, changed)
            except OSError as exc:
                entries.append(CheckResult(role, candidate_label(candidate), check))
                raise PreflightError("Cannot persist the probe charge. Reconcile before retrying", report()) from exc
        if check.cost_usd > options.per_request_usd:
            entries.append(CheckResult(role, candidate_label(candidate), check))
            raise PreflightError("Probe exceeded its per-request limit", report())
        if changed and options.on_failure == "raise":
            entries.append(CheckResult(role, candidate_label(candidate), check))
            owner, rejected = next(iter(changed.values()))
            label = candidate_label(rejected)
            entries.append(CheckResult(owner, label, Check(CheckState.FAILED, _IDENTITY_CHANGED)))
            raise PreflightError(f"{owner} / {label} failed. {_IDENTITY_CHANGED}", report())
        return check

    def filter_candidates(space, validate):
        filtered = {}
        for role, candidates in space.items():
            kept = []
            for candidate in candidates:
                label = candidate_label(candidate)
                check = validate(role, candidate)
                if check is not None:
                    entries.append(CheckResult(role, label, check))
                if check is None or check.state != CheckState.FAILED:
                    kept.append(candidate)
                elif options.on_failure == "raise":
                    raise PreflightError(f"{role} / {label} failed. {check.message}", report())
            if not kept:
                raise PreflightError(f"No candidates remain for {role}", report())
            filtered[role] = tuple(kept) if isinstance(candidates, tuple) else kept
        return filtered

    # A later callback may mutate an earlier candidate. Check every survivor
    # before any probes and before handing the final search space to a selector.
    filtered = filter_candidates(models, local)
    filtered = filter_candidates(filtered, identity_failure)
    if live:
        with journal.open(filtered) if journal is not None else nullcontext():
            # Restore the entire ledger before applying the failure policy.
            # A later billed probe may have invalidated an earlier adapter.
            if journal is not None:
                for record in journal.records:
                    if record is None:
                        restored += 1
                        previous = None
                        raise PreflightError("Unknown prior live expense. Reconcile before retrying", report())
                    if record[1] is not None:
                        restored += 1
                        previous += Fraction(str(record[1]))
            filtered = filter_candidates(filtered, probe)
            filtered = filter_candidates(filtered, identity_failure)
    return filtered, report()
