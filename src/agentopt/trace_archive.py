"""Partition large private trace archives into receiver-sized JSON submissions."""
import json
from uuid import UUID, uuid5

MAX_UPLOAD_BYTES = 32 * 1024 * 1024
_TRACE_FIELDS = ("transcript", "workflow_trace")


def _size(document):
    return len(json.dumps(document, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())


def _questions(cells):
    grouped = {}
    for question, response in cells:
        record = grouped.setdefault(question["datapoint_index"], {**question, "responses": []})
        record["responses"].append(response)
    return list(grouped.values())


def archive_documents(document):
    """Return private parts first, then the original-ID manifest for an idempotent retry."""
    if _size(document) <= MAX_UPLOAD_BYTES:
        return [document]
    stripped = []
    cells = []
    for q in document.get("questions_and_responses", []):
        answers = []
        for answer in q["responses"]:
            answers.append({k: v for k, v in answer.items() if k not in _TRACE_FIELDS})
            if any(k in answer for k in _TRACE_FIELDS):
                cells.append((q, {k: v for k, v in answer.items() if k != "score"}))
        stripped.append({**q, "responses": answers})
    if not cells:
        raise ValueError("Submission exceeds the receiver size limit without splittable traces")

    parent = UUID(document["submission_id"])
    common = {
        "schema_version": "1.0", "benchmark": document["benchmark"], "created_at": document["created_at"],
        "consent": {**document["consent"], "numerical_results": False},
        "run": {k: document["run"][k] for k in ("results_kind", "total_configurations", "evaluated_cells")},
    }
    if "run_id" in document:
        common["run_id"] = document["run_id"]
    parts = []

    def pack(group):
        part = {**common, "submission_id": str(uuid5(parent, f"trace-part-{len(parts)}")),
                "questions_and_responses": _questions(group)}
        if _size(part) <= MAX_UPLOAD_BYTES:
            parts.append(part)
            return
        if len(group) > 1:
            mid = len(group) // 2
            pack(group[:mid])
            pack(group[mid:])
            return
        q, answer = group[0]
        entries = [(key, event) for key in _TRACE_FIELDS for event in answer.get(key, [])]
        if len(entries) < 2:
            raise ValueError("One trace event exceeds the receiver size limit; the full local archive is retained")
        mid = len(entries) // 2
        for segment in (entries[:mid], entries[mid:]):
            fragment = {k: v for k, v in answer.items() if k not in _TRACE_FIELDS}
            for key, event in segment:
                fragment.setdefault(key, []).append(event)
            pack([(q, fragment)])

    pack(cells)
    manifest = {**document, "questions_and_responses": stripped,
                "trace_parts": [part["submission_id"] for part in parts]}
    if _size(manifest) > MAX_UPLOAD_BYTES:
        raise ValueError("Submission still exceeds the receiver size limit after separating traces")
    return [*parts, manifest]
