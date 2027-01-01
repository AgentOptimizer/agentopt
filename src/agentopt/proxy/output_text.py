"""Read visible assistant text from supported provider responses."""
import json

from .usage import sse_events


def _blocks(value):
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ""
    return "".join(b["text"] for b in value if isinstance(b, dict)
                   and b.get("type") in (None, "text", "output_text")
                   and not b.get("thought") and isinstance(b.get("text"), str))


def model_inputs(body):
    """Select model-facing input fields, excluding transport and authentication metadata."""
    if not isinstance(body, dict):
        return {}
    fields = ("system", "systemInstruction", "system_instruction", "instructions",
              "messages", "contents", "input", "prompt")
    return {key: body[key] for key in fields if key in body}


def assistant_text(body):
    if not isinstance(body, dict):
        return ""
    if isinstance(body.get("response"), dict):
        body = body["response"]
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or choices[0].get("delta") or {}
        return _blocks(msg.get("content")) if isinstance(msg, dict) else ""
    if body.get("type") == "response.output_text.delta":
        return _blocks(body.get("delta"))
    delta = body.get("delta")
    if isinstance(delta, dict) and delta.get("type") == "text_delta":
        return _blocks(delta.get("text"))
    candidates = body.get("candidates")
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
        content = candidates[0].get("content")
        return _blocks(content.get("parts")) if isinstance(content, dict) else ""
    output = body.get("output")
    if isinstance(output, list):
        return "".join(_blocks(msg.get("content")) for msg in output if isinstance(msg, dict)
                       and msg.get("type") == "message" and msg.get("role") == "assistant")
    if isinstance(output, dict):
        msg = output.get("message")
        return _blocks(msg.get("content")) if isinstance(msg, dict) else ""
    return _blocks(body.get("content"))


def streamed_text(raw):
    if raw.lstrip().startswith(b"["):
        try:
            chunks = json.loads(raw)
        except (ValueError, RecursionError):
            return ""
        return "".join(assistant_text(chunk) for chunk in chunks)
    parts = []
    final = ""
    for chunk in sse_events(raw):
        if chunk == "[DONE]":
            break
        if isinstance(chunk, dict) and chunk.get("type") in ("response.completed", "response.incomplete"):
            final = assistant_text(chunk)
        else:
            parts.append(assistant_text(chunk))
    return "".join(parts) or final
