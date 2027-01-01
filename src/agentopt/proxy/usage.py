"""Token-usage extraction from LLM API response bodies.

Three input shapes are handled:

* JSON object — OpenAI/Anthropic/Gemini single-response format.
* JSON array — Gemini's ``streamGenerateContent`` non-SSE format
  (returned without ``alt=sse``).
* SSE stream — ``data: {...}`` frames from any provider's streaming API.

Failure mode: the extractors raise :class:`UsageExtractionError` with a
message describing the expected fields without echoing provider data.
No silent zeros — a successful HTTP call whose usage we can't parse is a
proxy gap that should surface, not a 0-token record.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from ..submission_format import token_details_fit


# Sentinel model name for a successful response whose usage we couldn't extract.
PARSE_FAILED_MODEL = "<parse-failed>"


# OpenAI-compatible chat/completions paths.  Used to surface the
# ``stream_options.include_usage`` quirk specifically.
_OPENAI_COMPAT_PATHS = (
    "/v1/chat/completions",
    "/v1/completions",
    "/chat/completions",
)


# Recognized token-count keys, in priority order.
_PROMPT_KEYS = ("prompt_tokens", "input_tokens", "promptTokenCount")
_COMPLETION_KEYS = ("completion_tokens", "output_tokens")
_GEMINI_COMPLETION_KEYS = ("candidatesTokenCount", "thoughtsTokenCount")
_TOKEN_COUNT_KEYS = (*_PROMPT_KEYS, *_COMPLETION_KEYS, *_GEMINI_COMPLETION_KEYS,
                     "totalTokenCount", "toolUsePromptTokenCount", "cache_read_input_tokens",
                     "cache_creation_input_tokens")


class UsageExtractionError(ValueError):
    """Raised when token usage can't be parsed from an LLM response.

    The exception message is suitable for attaching to a ``CallRecord.error``
    so a proxy gap is visible without combing through logs.
    """


@dataclass(frozen=True)
class ParsedUsage:
    """Token usage extracted from an LLM response."""

    model: Optional[str]
    prompt_tokens: int
    completion_tokens: int
    response_body: dict  # representative chunk — kept for CallRecord debug
    token_details: dict[str, int] = field(default_factory=dict)
    cacheable: bool = True
    provider_failed: bool = False

    def __post_init__(self):
        if self.model is not None and (
            not isinstance(self.model, str) or not self.model.strip() or not self.model.isprintable()
        ):
            raise UsageExtractionError("Invalid model identifier in provider receipt")
        if not token_details_fit(self.token_details, self.prompt_tokens, self.completion_tokens):
            raise UsageExtractionError("Token breakdown exceeds the reported totals")


# ---------------------------------------------------------------------------
# Request body decoding (shared by interceptor + mitm addon)
# ---------------------------------------------------------------------------


def decode_json_body(body: Optional[bytes]) -> Dict[str, Any]:
    """Best-effort JSON decode of a request body.

    Non-JSON or non-dict bodies become ``{}`` rather than raising, so the
    proxy never blocks a request just because it can't introspect the body.
    """
    if not body:
        return {}
    try:
        parsed = json.loads(body)
    except (ValueError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


# ---------------------------------------------------------------------------
# Streaming detection
# ---------------------------------------------------------------------------


def is_streaming_request(request_body: dict, path_or_url: str) -> bool:
    """Whether the request expects a streamed response.

    Detects:
    * OpenAI / Anthropic — ``"stream": true`` in the body.
    * Gemini — ``:streamGenerateContent`` endpoint, with or without
      ``?alt=sse`` (Gemini doesn't put a stream flag in the body).
    """
    if request_body.get("stream") is True:
        return True
    return "streamGenerateContent" in path_or_url or "alt=sse" in path_or_url


def is_openai_compatible_url(url: str) -> bool:
    path = urlparse(url).path or ""
    return path.rstrip("/").endswith(_OPENAI_COMPAT_PATHS)


def has_include_usage(request_body: dict) -> bool:
    opts = request_body.get("stream_options")
    return isinstance(opts, dict) and opts.get("include_usage") is True


# ---------------------------------------------------------------------------
# Per-provider usage shape — internal helpers
# ---------------------------------------------------------------------------


def ensure_openai_include_usage(json_body: dict, request_url: str) -> bool:
    """Inject ``stream_options.include_usage=True`` for OpenAI-compatible streams.

    Returns True if the body was mutated.  No-op for non-streaming
    requests, non-OpenAI-compatible URLs, or bodies that already opted in.
    """
    if not is_openai_compatible_url(request_url):
        return False
    if json_body.get("stream") is not True:
        return False
    if has_include_usage(json_body):
        return False
    opts = json_body.get("stream_options")
    if isinstance(opts, dict):
        opts["include_usage"] = True
    else:
        json_body["stream_options"] = {"include_usage": True}
    return True


def _validate_counts(usage: dict) -> None:
    if not isinstance(usage, dict):
        raise UsageExtractionError("expected an object containing token counts")
    for key in _TOKEN_COUNT_KEYS:
        count = usage.get(key)
        if count is not None and (type(count) is not int or count < 0):
            raise UsageExtractionError(f"expected a nonnegative integer for {key}")


def _gemini_audio(usage, result, counters):
    # Input and tool-result modalities are disjoint. The cache modality
    # breakdown is a subset of the prompt and must not be added again.
    for source, total in (("promptTokensDetails", "promptTokenCount"),
                          ("toolUsePromptTokensDetails", "toolUsePromptTokenCount"),
                          ("candidatesTokensDetails", "candidatesTokenCount")):
        parts = usage.get(source)
        if parts is None:
            continue
        if not isinstance(parts, list):
            raise UsageExtractionError(f"expected a list for {source}")
        count = None
        for part in parts:
            if not isinstance(part, dict):
                raise UsageExtractionError(f"expected a modality object for {source}")
            tokens = part.get("tokenCount")
            if part.get("modality") != "AUDIO" or tokens is None:
                continue
            if type(tokens) is not int or tokens < 0:
                raise UsageExtractionError(f"expected a nonnegative audio token count for {source}")
            count = (count or 0) + tokens
        if count is not None:
            counters[source] = max(count, counters.get(source, 0))
        if usage.get(total) is not None and counters.get(source, 0) > usage[total]:
            raise UsageExtractionError(f"audio count exceeds {total}")
    if "promptTokensDetails" in counters or "toolUsePromptTokensDetails" in counters:
        result["input_audio"] = counters.get("promptTokensDetails", 0) + counters.get("toolUsePromptTokensDetails", 0)
    if "candidatesTokensDetails" in counters:
        result["output_audio"] = counters["candidatesTokensDetails"]


def _details(usage: dict, *, partial=False, audio=None) -> dict[str, int]:
    """Normalize reported subsets. Missing detail is distinct from reported zero."""
    result = {}

    def take(obj, key, name):
        if not isinstance(obj, dict):
            raise UsageExtractionError("expected an object containing token details")
        value = obj.get(key)
        if value is None:
            return
        if type(value) is not int or value < 0:
            raise UsageExtractionError(f"expected a nonnegative integer for {key}")
        result[name] = value

    take(usage, "cache_read_input_tokens", "cache_read")
    take(usage, "cache_creation_input_tokens", "cache_write")
    take(usage, "cachedContentTokenCount", "cache_read")
    take(usage, "thoughtsTokenCount", "reasoning")
    _gemini_audio(usage, result, {} if audio is None else audio)
    creation = usage.get("cache_creation")
    if creation is not None:
        take(creation, "ephemeral_5m_input_tokens", "cache_write_5m")
        take(creation, "ephemeral_1h_input_tokens", "cache_write_1h")
        if not partial:
            _finish_writes(result)
    for key in ("input_tokens_details", "prompt_tokens_details"):
        if usage.get(key) is not None:
            take(usage[key], "cached_tokens", "cache_read")
            take(usage[key], "audio_tokens", "input_audio")
    for key in ("output_tokens_details", "completion_tokens_details"):
        if usage.get(key) is not None:
            take(usage[key], "reasoning_tokens", "reasoning")
            take(usage[key], "audio_tokens", "output_audio")
    return result


def _finish_writes(details):
    # A provider can send the two lifetimes in separate stream events.
    if "cache_write_5m" in details or "cache_write_1h" in details:
        writes = details.get("cache_write_5m", 0) + details.get("cache_write_1h", 0)
        if writes > details.setdefault("cache_write", writes):
            raise UsageExtractionError("Cache write breakdown exceeds total")


def _merge_details(target, details):
    for key, count in details.items():
        target[key] = max(target.get(key, 0), count)


def _extra_input(usage, details):
    # Anthropic reports these outside input_tokens. OpenAI and Gemini
    # already include cached tokens in the prompt total. Gemini reports
    # results from tool execution in a separate input counter.
    return ((usage.get("cache_read_input_tokens") or 0)
            + details.get("cache_write", 0)
            + (usage.get("toolUsePromptTokenCount") or 0))


def _gemini_completion_tokens(usage: dict) -> int:
    """Sum visible output and reasoning tokens for Gemini thinking models.

    Gemini reports ``candidatesTokenCount`` (visible) and
    ``thoughtsTokenCount`` (reasoning) separately; both bill as output.
    Both prompt and tool-use prompt are input tokens in the Gemini
    GenerateContent UsageMetadata total, so subtract both in the fallback.

    Raises :class:`UsageExtractionError` if no recognized completion field
    is present.
    """
    candidates = usage.get("candidatesTokenCount")
    thoughts = usage.get("thoughtsTokenCount")
    reported_output = (candidates or 0) + (thoughts or 0)
    total = usage.get("totalTokenCount")
    prompt = usage.get("promptTokenCount")
    tools = usage.get("toolUsePromptTokenCount") or 0
    if total is not None and prompt is not None:
        inferred = total - prompt - tools
        if inferred < reported_output or (
            candidates is not None and thoughts is not None and inferred != reported_output
        ):
            raise UsageExtractionError("Gemini token counts conflict with the reported total")
        return inferred
    if candidates is not None or thoughts is not None:
        return reported_output

    raise UsageExtractionError(
        f"no Gemini completion-token field in usage dict — searched "
        f"{list(_GEMINI_COMPLETION_KEYS)} (or totalTokenCount >= "
        "promptTokenCount + toolUsePromptTokenCount)."
    )


def _extract_usage_dict(usage: dict) -> Tuple[int, int, dict]:
    """Return normalized counts and their breakdown from a usage dict.

    Raises :class:`UsageExtractionError` if a prompt-style or completion-style
    key cannot be found.  Both axes must be present — silent zero-fill would
    mask broken responses.
    """
    _validate_counts(usage)
    prompt = next((usage[k] for k in _PROMPT_KEYS if k in usage), None)
    if prompt is None:
        raise UsageExtractionError(
            f"no prompt-token field in usage dict — searched "
            f"{list(_PROMPT_KEYS)}."
        )

    completion = next((usage[k] for k in _COMPLETION_KEYS if k in usage), None)
    if completion is None:
        # Gemini's usageMetadata uses different keys.  This raises with
        # its own diagnostic if neither standard nor Gemini fields match.
        completion = _gemini_completion_tokens(usage)

    details = _details(usage)
    return prompt + _extra_input(usage, details), completion, details


def _provider_failed(chunk):
    # A successful HTTP exchange can still report a billable provider failure.
    for event in (chunk, chunk.get("response")):
        if isinstance(event, dict) and (
            event.get("type") in ("error", "response.failed")
            or event.get("status") in ("failed", "cancelled")
            or event.get("error")
        ):
            return True
    return False


def _parse_chunk(chunk: dict, request_model: Optional[str] = None) -> Optional[ParsedUsage]:
    """Extract usage from one response object.

    Returns ``None`` when the chunk has no usage section at all (a normal
    state for, e.g., a Gemini chunk that's only carrying content).  Raises
    :class:`UsageExtractionError` when usage IS present but its fields
    can't be read — that's a real provider-shape mismatch.
    """
    failed = _provider_failed(chunk)
    if isinstance(chunk.get("response"), dict) and not chunk.get("usage"):
        chunk = chunk["response"]
    model = chunk.get("model") or chunk.get("modelVersion")
    usage = chunk.get("usage") or chunk.get("usageMetadata")
    msg = chunk.get("message")
    if not usage and isinstance(msg, dict):
        usage = msg.get("usage")
        model = model or msg.get("model")
    if not usage:
        return None
    model = model or request_model
    if not model:
        raise UsageExtractionError(
            "usage dict present but no `model` / `modelVersion` field."
        )

    prompt, completion, details = _extract_usage_dict(usage)
    return ParsedUsage(
        model=model,
        prompt_tokens=prompt,
        completion_tokens=completion,
        response_body=chunk, token_details=details,
        cacheable=not failed, provider_failed=failed,
    )


# ---------------------------------------------------------------------------
# Public extractors
# ---------------------------------------------------------------------------


def extract_usage(body_bytes: bytes, request_model: Optional[str] = None) -> ParsedUsage:
    """Parse usage from a non-streaming response body.

    Raises :class:`UsageExtractionError` on any failure — empty body,
    invalid JSON, unrecognized shape, or missing token-count keys.  The
    exception message names exactly what was searched and what was found.
    """
    if not body_bytes:
        raise UsageExtractionError("response body was empty")

    try:
        parsed = json.loads(body_bytes)
    except (ValueError, RecursionError) as exc:
        raise UsageExtractionError(
            f"response body is not valid JSON ({type(exc).__name__}, {len(body_bytes)} bytes)"
        ) from exc

    if isinstance(parsed, dict):
        usage = _parse_chunk(parsed, request_model)
        if usage is None:
            raise UsageExtractionError(
                "response body is a JSON object but has no recognized "
                "usage section (expected one of: usage, usageMetadata, "
                "or message.usage)."
            )
        return usage

    if isinstance(parsed, list):
        # Gemini's streamGenerateContent without alt=sse returns a JSON
        # array of partial chunks; usage typically lands on the final ones.
        best_model: Optional[str] = None
        details: dict[str, int] = {}
        best_prompt = 0
        best_completion = 0
        any_extracted = False
        provider_failed = False
        cacheable = True
        last_error: Optional[UsageExtractionError] = None
        for chunk in parsed:
            if not isinstance(chunk, dict):
                cacheable = False
                continue
            # A separate provider error may have no usage of its own.
            provider_failed |= _provider_failed(chunk)
            try:
                u = _parse_chunk(chunk, request_model)
            except UsageExtractionError as exc:
                last_error = exc
                continue
            if u is None:
                continue
            any_extracted = True
            last_error = None
            _merge_details(details, u.token_details)
            best_model = best_model or u.model
            metadata = u.response_body.get("usageMetadata")
            if isinstance(metadata, dict) and metadata.get("totalTokenCount") is not None:
                # A complete Gemini snapshot supersedes any provisional total
                # that had not yet separated tool inputs from response tokens.
                best_prompt, best_completion = u.prompt_tokens, u.completion_tokens
            else:
                best_prompt = max(best_prompt, u.prompt_tokens)
                best_completion = max(best_completion, u.completion_tokens)
        # A valid final snapshot can supersede an incomplete early frame.
        # Never cache an earlier count when the latest receipt is invalid.
        if last_error is not None:
            raise last_error
        if not any_extracted:
            raise UsageExtractionError(
                f"response body is a JSON array of {len(parsed)} items but "
                "none carried recognized usage/model fields"
            )
        last_obj = parsed[-1] if parsed and isinstance(parsed[-1], dict) else {}
        return ParsedUsage(
            model=best_model,
            prompt_tokens=best_prompt,
            completion_tokens=best_completion,
            response_body=last_obj, token_details=details,
            cacheable=cacheable and not provider_failed, provider_failed=provider_failed,
        )

    raise UsageExtractionError(
        f"response body is JSON but neither object nor array "
        f"(got {type(parsed).__name__})"
    )


def sse_events(raw: bytes):
    """Decode SSE data lines, including multiline JSON and compact CLI streams."""
    def decode(lines):
        payload = b"\n".join(lines)
        if payload.strip() == b"[DONE]":
            yield "[DONE]"
            return
        try:
            yield json.loads(payload)
        except (ValueError, RecursionError):
            # Some providers omit the blank line between complete objects.
            if len(lines) > 1:
                for line in lines:
                    yield from decode([line])
            else:
                yield None

    data = []
    for line in raw.splitlines():
        if line.startswith(b"data:"):
            data.append(line[5:])
        elif not line and data:
            yield from decode(data)
            data.clear()
    if data:
        yield from decode(data)


def provider_error_without_receipt(raw: bytes, *, sse: bool) -> bool:
    """Check explicit failure envelopes only when usage parsing failed."""
    if sse:
        chunks = sse_events(raw)
    else:
        try:
            parsed = json.loads(raw)
        except (ValueError, RecursionError):
            return False
        chunks = parsed if isinstance(parsed, list) else [parsed]
    return any(isinstance(chunk, dict) and _provider_failed(chunk) for chunk in chunks)


def _track_finishes(states: dict[int, bool], items: list, field: str) -> bool:
    """Track independently finishing outputs without trusting provider indexes."""
    for position, item in enumerate(items):
        if not isinstance(item, dict):
            return False
        index = item.get("index", position)
        if type(index) is not int or index < 0:
            return False
        states[index] = bool(item.get(field))
    return True


def extract_usage_streaming(
    raw_sse: bytes, request_body: dict, request_url: str, *, interrupted: bool = False,
) -> ParsedUsage:
    """Parse token usage from accumulated SSE bytes.

    Anthropic splits usage across events (``message_start`` carries input,
    ``message_delta`` carries output), so we scan all frames and take the
    max of each axis.  Per-frame missing fields are NOT errors — only the
    aggregate result is checked.

    Raises :class:`UsageExtractionError` if no frame yielded usable usage.
    """
    prompt_tokens = 0
    completion_tokens = 0
    model: Optional[str] = request_body.get("model")
    sse_lines_seen = 0
    final_receipt = False
    provider_failed = False
    cacheable = True
    anthropic_start = False
    needs_terminal = choices_finished = candidates_finished = False
    choice_states: dict[int, bool] = {}
    candidate_states: dict[int, bool] = {}
    extra_reads = 0
    gemini: dict[str, int] = {}
    audio: dict[str, int] = {}
    details: dict[str, int] = {}
    found_prompt = found_completion = False

    for chunk in sse_events(raw_sse):
        sse_lines_seen += 1
        if chunk == "[DONE]":
            break
        if not isinstance(chunk, dict):
            # A damaged frame cannot be replayed, even if a valid receipt
            # follows it. Continue parsing for billing.
            cacheable = False
            continue

        provider_failed |= _provider_failed(chunk)
        event = chunk.get("type")
        anthropic_start |= event == "message_start"
        needs_terminal |= event in ("response.created", "response.in_progress")
        nested = chunk.get("response")
        content = nested if isinstance(nested, dict) else chunk
        choices = content.get("choices")
        candidates = content.get("candidates")
        if isinstance(choices, list):
            needs_terminal = True
            cacheable &= _track_finishes(choice_states, choices, "finish_reason")
            # A final OpenAI receipt uses choices=[], or a separate usage
            # frame follows the last choice with an explicit finish reason.
            choices_finished = all(
                isinstance(item, dict) and item.get("finish_reason") for item in choices
            )
        if isinstance(candidates, list) and candidates:
            needs_terminal = True
            cacheable &= _track_finishes(candidate_states, candidates, "finishReason")
            candidates_finished = all(
                isinstance(item, dict) and item.get("finishReason") for item in candidates
            )
        terminal = (
            event in ("message_delta", "response.completed", "response.incomplete", "response.failed")
            or choices_finished or candidates_finished
        )
        if not chunk.get("usage") and not chunk.get("usageMetadata"):
            chunk = content
        usage = chunk.get("usage") or chunk.get("usageMetadata")
        msg = chunk.get("message")
        if isinstance(msg, dict) and msg.get("usage"):
            usage = usage or msg["usage"]
            model = model or msg.get("model")
        if not usage:
            continue

        # Per-chunk reads stay tolerant: a frame may legitimately carry
        # only one direction (Anthropic message_start has input only).
        # The aggregate is what's checked at the end.
        _validate_counts(usage)
        if terminal and (
            any(usage.get(k) is not None for k in (*_COMPLETION_KEYS, *_GEMINI_COMPLETION_KEYS))
            or (usage.get("totalTokenCount") is not None
                and (usage.get("promptTokenCount") is not None or "promptTokenCount" in gemini))
        ):
            final_receipt = True
        _merge_details(details, _details(usage, partial=True, audio=audio))
        # A provisional Gemini total may arrive before the tool input count.
        # Accumulate the axes before inferring output from a total.
        for key in ("promptTokenCount", "toolUsePromptTokenCount", "totalTokenCount", *_GEMINI_COMPLETION_KEYS):
            if usage.get(key) is not None:
                gemini[key] = max(gemini.get(key, 0), usage[key])
        # Anthropic reports cache usage outside input_tokens. Each counter
        # can arrive in a different event and cumulative events can repeat.
        extra_reads = max(extra_reads, usage.get("cache_read_input_tokens") or 0)
        prompt_axis, completion_axis = _streaming_chunk_axes(usage)
        if prompt_axis > prompt_tokens:
            prompt_tokens = prompt_axis
        if completion_axis > completion_tokens:
            completion_tokens = completion_axis
        model = model or chunk.get("model") or chunk.get("modelVersion")
        found_prompt |= any(usage.get(key) is not None for key in _PROMPT_KEYS)
        found_completion |= any(usage.get(key) is not None for key in (*_COMPLETION_KEYS, *_GEMINI_COMPLETION_KEYS))

    if "promptTokenCount" in gemini and any(k in gemini for k in ("totalTokenCount", *_GEMINI_COMPLETION_KEYS)):
        completion_tokens = _gemini_completion_tokens(gemini)
        found_completion = True

    if (interrupted or anthropic_start or needs_terminal) and not final_receipt:
        raise UsageExtractionError("Interrupted stream has no final usage receipt")
    if found_prompt and found_completion:
        # A usage-only frame can close a single-output stream. For multiple
        # outputs the last frame may finish just one sibling, leaving other
        # partial answers. Keep the receipt but never replay those answers.
        for states in (choice_states, candidate_states):
            if len(states) > 1 and not all(states.values()):
                cacheable = False
        requested = request_body.get("n")
        if type(requested) is int and requested > 1 and len(choice_states) < requested:
            cacheable = False
        _finish_writes(details)
        prompt_tokens += extra_reads + gemini.get("toolUsePromptTokenCount", 0) + details.get("cache_write", 0)
        return ParsedUsage(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            response_body={}, token_details=details,
            cacheable=cacheable and not provider_failed, provider_failed=provider_failed,
        )

    # No frame produced usage — diagnose with the most actionable message.
    if found_prompt or found_completion:
        reason = "stream ended without both input and output token counts"
    elif (
        is_openai_compatible_url(request_url)
        and request_body.get("stream") is True
        and not has_include_usage(request_body)
    ):
        reason = (
            "OpenAI-compatible streams omit usage by default — set "
            '`stream_options={"include_usage": True}` on the request '
            "to enable token tracking. (Anthropic streams are unaffected.)"
        )
    elif sse_lines_seen == 0:
        reason = (
            f"streaming response had no `data: ...` SSE frames "
            f"(body length={len(raw_sse)} bytes). "
            "If this is a non-SSE chunked stream (e.g. Gemini's "
            "`streamGenerateContent` without `alt=sse`), the non-streaming "
            "code path handles JSON arrays; otherwise this provider's "
            "streaming format may need explicit support in the proxy parser."
        )
    else:
        reason = (
            f"streaming response had {sse_lines_seen} SSE frames "
            "but none carried recognized usage/model fields"
        )
    raise UsageExtractionError(reason)


def _streaming_chunk_axes(usage: dict) -> Tuple[int, int]:
    """Lenient per-chunk read for streaming.

    Streaming chunks legitimately carry only one direction at a time, so
    missing keys here fall through to ``0``. The caller checks that both
    axes appeared across the whole response.
    """
    prompt_axis = usage.get("prompt_tokens") or usage.get("input_tokens") or usage.get("promptTokenCount") or 0
    # For completion, prefer explicit fields then fall through to Gemini-style.
    completion_axis = (
        usage.get("completion_tokens")
        or usage.get("output_tokens")
        or (usage.get("candidatesTokenCount") or 0)
        + (usage.get("thoughtsTokenCount") or 0)
    )
    return prompt_axis, completion_axis
