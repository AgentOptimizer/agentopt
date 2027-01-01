"""A billable receipt must not make a failed stream replayable."""

import json

import httpx
import pytest

from agentopt import LLMTracker
from agentopt.proxy.cache import CacheEntry, ResponseCache
from agentopt.proxy.usage import extract_usage_streaming


def _event(**frame):
    return b"data: " + json.dumps(frame).encode() + b"\n\n"


_USAGE = {"prompt_tokens": 8, "completion_tokens": 3}
_GEMINI = {
    "candidates": [{"finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 3, "totalTokenCount": 11},
}
_START = _event(choices=[{"index": 0, "finish_reason": None}, {"index": 1, "finish_reason": None}])
_FIRST = _event(choices=[{"index": 0, "finish_reason": "stop"}], usage=_USAGE)
_SECOND = _event(choices=[{"index": 1, "finish_reason": "stop"}])
_FINAL = _event(choices=[], usage=_USAGE) + b"data: [DONE]\n\n"
_COMPLETE = _START + _SECOND + _FIRST + _FINAL
_BROKEN = {
    "array-error": json.dumps([_GEMINI, {"error": {"code": 500}}]).encode(),
    "wrapped-error": json.dumps([{"response": {"status": "failed"}}, _GEMINI]).encode(),
    "damaged-sse": b'data: {"broken":\n\n' + _COMPLETE,
    "unfinished-sibling": _START + _FIRST,
    "unfinished-sibling-before-receipt": _START + _FIRST + _FINAL,
    "invalid-index": _event(choices=[{"index": [], "finish_reason": None}]) + _COMPLETE,
}


@pytest.mark.parametrize("broken", _BROKEN.values(), ids=_BROKEN.keys())
def test_retry_fetches_complete_response_and_keeps_both_receipts(tmp_path, broken):
    array = broken.startswith(b"[")
    path = "/v1beta/models/m:streamGenerateContent" if array else "/v1/chat/completions"
    body = {"model": "m", "stream": True}
    if not array:
        body["n"] = 2
    good = json.dumps([_GEMINI]).encode() if array else _COMPLETE
    replies = iter([broken, good])

    def reply(request):
        media = "application/json" if array else "text/event-stream"
        return httpx.Response(200, content=next(replies), headers={"content-type": media})

    with LLMTracker(cache=True, cache_dir=tmp_path) as tracker, tracker.track():
        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            for expected in (broken, good, good):
                assert client.post("http://127.0.0.1:1" + path, json=body).content == expected
        assert [(r.cached, r.prompt_tokens, r.completion_tokens) for r in tracker.get_records()] == [
            (False, 8, 3), (False, 8, 3), (True, 8, 3),
        ]


def test_reopen_skips_broken_streams_and_retains_valid_ones(tmp_path):
    cache = ResponseCache(tmp_path, flush_interval=0)
    valid = {"array": json.dumps([_GEMINI]).encode(), "sse": _COMPLETE}
    for name, data in valid.items():
        cache.put(name, CacheEntry(data))
    for name, data in _BROKEN.items():
        cache.put(name, CacheEntry(data))
    cache.close()

    reopened = ResponseCache(tmp_path, flush_interval=0)
    try:
        for name, data in valid.items():
            assert reopened.get(name).response_bytes == data
        assert all(reopened.get(name) is None for name in _BROKEN)
    finally:
        reopened.close()


def test_receipt_for_fewer_choices_than_requested_is_not_replayed():
    for n in (1, 2, 10**12):
        usage = extract_usage_streaming(_FIRST + _FINAL, {"model": "m", "n": n}, "/chat/completions")
        assert (usage.prompt_tokens, usage.completion_tokens) == (8, 3)
        assert usage.cacheable is (n == 1)


def test_interleaved_gemini_candidates_finish_independently():
    start = _event(candidates=[{"index": 0}, {"index": 1}])
    last = _event(candidates=[{"index": 1, "finishReason": "STOP"}], usageMetadata=_GEMINI["usageMetadata"])
    for complete in (False, True):
        middle = _event(candidates=[{"index": 0, "finishReason": "STOP"}]) if complete else b""
        usage = extract_usage_streaming(start + middle + last, {}, ":streamGenerateContent")
        assert (usage.prompt_tokens, usage.completion_tokens) == (8, 3)
        assert usage.cacheable is complete
