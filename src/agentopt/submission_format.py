"""Build and validate AgentOpt 1.0 summary and 1.1 to 1.3 matrix submissions."""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import uuid

SCHEMA_VERSION = "1.0"
MATRIX_VERSION = "1.1"
HARNESS_VERSION = "1.2"
TOKEN_VERSION = "1.3"
TOKEN_FIELDS = ("cache_read", "cache_write", "cache_write_5m", "cache_write_1h",
                "reasoning", "input_audio", "output_audio")
HARNESS_FIELDS = ("harnesses", "harness_versions", "harness_config_ids")
LATENCY_METRICS = (
    "agent_runtime_with_cache_adjustment_seconds",
    "cumulative_llm_server_seconds",
)
MAX_CONFIGS = 10_000
MAX_QUESTIONS = 100_000
MAX_ROLES = 20
MAX_TEXT = 20_000
MAX_RESPONSE_TEXT = 50_000
MEAN_TOLERANCE = 1e-4

# Strings that look like credentials are rejected anywhere free text is allowed.
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{30,}"),
    re.compile(r"hf_[A-Za-z0-9]{30,}"),
    re.compile(r"(?i)\bauthorization\s*:\s*(?:bearer|basic)\s+\S+"),
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")


def unique_fields(pairs):
    """Refuse ambiguous fields, especially duplicate consent choices."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _str(v, lo=0, hi=None):
    return isinstance(v, str) and len(v) >= lo and (hi is None or len(v) <= hi)


class _Errors(list):
    def add(self, path, message):
        self.append(f"{path}: {message}")


def _keys(obj, path, required, optional, errors):
    if not isinstance(obj, dict):
        errors.add(path, "must be an object")
        return False
    for k in required:
        if k not in obj:
            errors.add(path, f"missing required field '{k}'")
    for k in obj:
        if k not in required and k not in optional:
            errors.add(path, f"unexpected field '{k}'")
    return True


# Match known credential names in private trace structures only. Role names,
# token measurements and arbitrary words in translated text are not headers.
_CREDENTIAL_FIELDS = {
    "authorization", "proxyauthorization", "apikey", "xapikey", "xgoogapikey",
    "xauthtoken", "xapitoken", "xaccesstoken", "xamzsecuritytoken",
    "accesstoken", "refreshtoken", "clientsecret", "awssecretaccesskey", "awssessiontoken",
}
_HEADER_NAMES = _CREDENTIAL_FIELDS | {"cookie", "setcookie"}
_HEADER_GROUPS = {"headers", "httpheaders", "requestheaders", "responseheaders", "extraheaders"}


def _field_name(key):
    return key.strip().casefold().replace("_", "").replace("-", "") if isinstance(key, str) else ""


def _credential_present(value):
    if isinstance(value, list):
        return any(_credential_present(item) for item in value)
    if not isinstance(value, str):
        return False
    text = re.sub(r"^(?:bearer|basic)\s+", "", value.strip().casefold())
    return text not in {"", "***", "[redacted]", "<redacted>", "[filtered]"}


def _sensitive_headers(headers):
    if isinstance(headers, dict):
        headers = headers.items()
    elif isinstance(headers, str):
        headers = headers.splitlines()
    elif not isinstance(headers, list):
        return False
    # HTTP libraries export maps, ordered pairs or name/value objects.
    for entry in headers:
        if isinstance(entry, dict):
            if _sensitive_headers(entry):  # A list of individual header maps.
                return True
            name, value = entry.get("name", entry.get("key")), entry.get("value")
        elif isinstance(entry, (tuple, list)) and len(entry) == 2:
            name, value = entry
        elif isinstance(entry, str):
            name, _, value = entry.partition(":")
        else:
            continue
        if _field_name(name) in _HEADER_NAMES and _credential_present(value):
            return True
    return False


def _scan_secrets(value, path, errors):
    if isinstance(value, str):
        if re.search(r"[\ud800-\udfff]", value):
            errors.add(path, "must be valid UTF-8 text")
            return
        for pattern in SECRET_PATTERNS:
            for match in pattern.finditer(value):
                # A raw Authorization header may be redacted just like a structured one.
                name, _, credential = match[0].partition(":")
                if _field_name(name) == "authorization" and not _credential_present(credential):
                    continue
                errors.add(path, "looks like a credential or secret; remove it before sharing")
                return
    elif isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str) or re.search(r"[\ud800-\udfff]", k):
                errors.add(path, "field names must be valid UTF-8 text")
                continue
            if any(pattern.search(k) for pattern in SECRET_PATTERNS):
                errors.add(path, "field name looks like a credential or secret")
                continue
            if path.startswith("submission.questions_and_responses") and (
                ".workflow_trace[" in path or ".transcript[" in path
            ):
                field = _field_name(k)
                if ((field in _CREDENTIAL_FIELDS and _credential_present(v))
                        or (field in _HEADER_GROUPS and _sensitive_headers(v))):
                    errors.add(path, "remove credential fields before sharing")
                    continue
            _scan_secrets(v, f"{path}.{k}", errors)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _scan_secrets(v, f"{path}[{i}]", errors)


def _tokens(obj, path, errors):
    if not isinstance(obj, dict):
        errors.add(path, "must be an object mapping model name to a token count")
        return
    for model, count in obj.items():
        if not _str(model, 1, 200):
            errors.add(path, "model names must be 1 to 200 characters")
        if not _int(count) or count < 0:
            errors.add(f"{path}.{model}", "must be an integer >= 0")


def _config(obj, path, roles, errors):
    if not isinstance(obj, dict) or not obj:
        errors.add(path, "must be a non-empty object mapping role to model")
        return None
    for role, model in obj.items():
        if role not in roles:
            errors.add(path, f"role '{role}' is not listed in benchmark.roles")
        if not _str(model, 1, 200):
            errors.add(f"{path}.{role}", "model name must be 1 to 200 characters")
    return json.dumps(obj, sort_keys=True)


def _metadata(entry):
    return {k: entry[k] for k in HARNESS_FIELDS if entry.get(k) is not None}


def configuration_identity(entry, key="config"):
    """Canonical serialized assignment, independent of display labels and role order."""
    config = entry.get(key)
    metadata = _metadata(entry)
    return json.dumps([config, metadata] if metadata else config, sort_keys=True, separators=(",", ":"))


def trace_part_id(submission_id, index):
    """The parent and position determine the stable ID used for every retry."""
    return str(uuid.uuid5(uuid.UUID(submission_id), f"trace-part-{index}"))


def trace_parts_match(doc):
    return all(part == trace_part_id(doc["submission_id"], i) for i, part in enumerate(doc["trace_parts"]))


def trace_part_header(document):
    """Shared fields of private fragments, including the 1.3 to 1.2 projection."""
    header = {
        "schema_version": HARNESS_VERSION if document["schema_version"] in (HARNESS_VERSION, TOKEN_VERSION) else SCHEMA_VERSION,
        "benchmark": document["benchmark"], "created_at": document["created_at"],
        "consent": {**document["consent"], "numerical_results": False},
        "run": {k: document["run"][k] for k in ("results_kind", "total_configurations", "evaluated_cells")},
    }
    if "run_id" in document:
        header["run_id"] = document["run_id"]
    return header


class TraceManifest:
    """Check stored fragments against a validated manifest, one private object at a time."""

    def __init__(self, doc, records):
        self.header = trace_part_header(doc)
        self.expected = set(doc["trace_parts"])
        self.answers = set()
        self.missing = set()
        for question in records:
            for response in question["responses"]:
                key = self._key(question, response)
                self.answers.add(key)
                if response["response"] is None and not (response.get("workflow_trace") or response.get("transcript")):
                    self.missing.add(key)

    @staticmethod
    def _key(question, response):
        return (question["datapoint_index"], question["question"], question.get("reference_answer"),
                configuration_identity(response), response["response"])

    def accept(self, part):
        sid = part["submission_id"]
        if sid not in self.expected or not part.get("questions_and_responses"):
            return False
        header = {k: v for k, v in part.items() if k not in ("submission_id", "questions_and_responses")}
        if header != self.header:
            return False
        for question in part["questions_and_responses"]:
            if not question["responses"]:
                return False
            for response in question["responses"]:
                if "score" in response or not (response.get("transcript") or response.get("workflow_trace")):
                    return False
                key = self._key(question, response)
                if key not in self.answers:
                    return False
                self.missing.discard(key)
        self.expected.remove(sid)
        return True

    def complete(self):
        return not self.expected and not self.missing


def public_identifier(value):
    return (_str(value, 1, 200)
            and all(ch.isalnum() or ch in "._-+:" for ch in value))


def public_name(value):
    return (isinstance(value, str) and bool(value) and value.isprintable()
            and value.strip() == value and "@" not in value
            and not re.search(r"(?i)(password|api[_-]?key|secret|token)\s*[:=]", value)
            and not any(pattern.search(value) for pattern in SECRET_PATTERNS))


def _assignment(entry, key, path, roles, errors):
    config = entry.get(key)
    if _config(config, path, roles, errors) is None:
        return None
    for field in HARNESS_FIELDS:
        if field not in entry:
            continue
        values = entry[field]
        parent = config if field == "harnesses" else entry.get("harnesses")
        if not isinstance(values, dict) or not values or not isinstance(parent, dict):
            errors.add(path, f"{field} requires a non-empty role map and matching harnesses")
            continue
        for role, value in values.items():
            if (role not in parent or not _str(value, 1, 200) or not public_name(value)
                    or (field != "harnesses" and not public_identifier(value))):
                errors.add(path, f"invalid {field} identity or role")
    return configuration_identity(entry, key)


def _extensions(doc):
    return list(HARNESS_FIELDS) if doc.get("schema_version") in (HARNESS_VERSION, TOKEN_VERSION) else []


def _has_matrix(doc):
    return doc.get("schema_version") in (MATRIX_VERSION, TOKEN_VERSION) or (
        doc.get("schema_version") == HARNESS_VERSION and "matrix" in doc)


def token_details_fit(counts, inputs, outputs):
    """Audio can overlap the other categories. Cache lifetimes are disjoint."""
    writes = counts.get("cache_write", 0)
    return (counts.get("cache_write_5m", 0) + counts.get("cache_write_1h", 0) <= writes
            and counts.get("cache_read", 0) + writes <= inputs
            and counts.get("input_audio", 0) <= inputs
            and max(counts.get("reasoning", 0), counts.get("output_audio", 0)) <= outputs)


def _token_details(point, path, errors):
    details = point["token_details"]
    if not isinstance(details, dict) or not details:
        errors.add(path, "expected per-model token details")
        return
    inputs, outputs = point.get("input_tokens"), point.get("output_tokens")
    if not isinstance(inputs, dict) or not isinstance(outputs, dict):
        errors.add(path, "requires per-model token totals")
        return
    for model, counts in details.items():
        p = f"{path}.{model}"
        if not _int(inputs.get(model)) or not _int(outputs.get(model)):
            errors.add(p, "missing token totals for this model")
            continue
        if not isinstance(counts, dict) or not counts:
            errors.add(p, "expected a nonempty breakdown")
            continue
        if any(k not in TOKEN_FIELDS or not _int(n) or n < 0 for k, n in counts.items()):
            errors.add(p, "expected known token fields with nonnegative integer counts")
            continue
        if not token_details_fit(counts, inputs[model], outputs[model]):
            errors.add(p, "token detail exceeds its parent total")


def _reported_details(calls):
    # Share only counters. No prompts, call identifiers, timing or raw provider fields.
    totals = {}
    for call in calls:
        details = call.get("token_details") or {}
        for key in TOKEN_FIELDS:
            if key in details:
                model = totals.setdefault(call["model"], {})
                model[key] = model.get(key, 0) + details[key]
    return totals


def _datapoints(points, path, num_questions, errors, matrix_mode=False, *, token_version=False):
    seen = set()
    scores = []
    if not isinstance(points, list):
        errors.add(path, "must be a list")
        return scores
    if len(points) > num_questions:
        errors.add(path, f"has {len(points)} entries but benchmark.num_questions is {num_questions}")
    for i, point in enumerate(points):
        p = f"{path}[{i}]"
        required = ["index", "score", "latency_seconds"]
        if matrix_mode:
            required.append("deployment_cost_usd")
        optional = ["input_tokens", "output_tokens"]
        if matrix_mode:
            optional += ["total_input_tokens", "total_output_tokens"]
        if token_version:
            optional.append("token_details")
        if not _keys(point, p, required, optional, errors):
            continue
        if token_version and "token_details" in point:
            _token_details(point, f"{p}.token_details", errors)
        cost = point.get("deployment_cost_usd")
        if cost is not None and (not _num(cost) or cost < 0):
            errors.add(p, "deployment_cost_usd must be null or a finite number >= 0")
        idx = point.get("index")
        if not _int(idx) or not 0 <= idx < num_questions:
            errors.add(p, "index must be an integer from 0 to num_questions - 1")
        elif idx in seen:
            errors.add(p, f"duplicate index {idx}")
        else:
            seen.add(idx)
        if not _num(point.get("score")):
            errors.add(p, "score must be a finite number")
        else:
            scores.append(point["score"])
        lat = point.get("latency_seconds")
        if not _num(lat) or lat < 0:
            errors.add(p, "latency_seconds must be a number >= 0")
        for key in ("input_tokens", "output_tokens"):
            if key in point:
                _tokens(point[key], f"{p}.{key}", errors)
            if f"total_{key}" in point:
                total = point[f"total_{key}"]
                if not _int(total) or total < 0:
                    errors.add(p, f"total_{key} must be a nonnegative integer")
                elif key in point and isinstance(point[key], dict) and all(_int(n) for n in point[key].values()):
                    if sum(point[key].values()) != total:
                        errors.add(p, f"total_{key} differs from the per-model counts")
    return scores


def _reconcile_receipts(row, path, errors):
    """Validate present row summaries against the underlying 1.3 observations."""
    points = row["datapoints"]
    if not points or not all(isinstance(p, dict) for p in points):
        return
    for key in ("input_tokens", "output_tokens"):
        if key not in row:
            continue
        totals = {}
        for point in points:
            counts = point.get(key)
            if not isinstance(counts, dict) or not all(_int(n) for n in counts.values()):
                errors.add(path, f"{key} requires per-model counts on every datapoint")
                break
            for model, count in counts.items():
                totals[model] = totals.get(model, 0) + count
        else:
            if row[key] != totals:
                errors.add(path, f"{key} does not match the sum of datapoint counts")
    for field, key in (("cost_usd_per_sample", "deployment_cost_usd"), ("latency_seconds", "latency_seconds")):
        if field not in row:
            continue
        values = [p.get(key) for p in points]
        if all(_num(v) for v in values):
            if not _num(row[field]) or not math.isclose(row[field], math.fsum(values) / len(values), abs_tol=1e-12):
                errors.add(path, f"{field} does not match the datapoint mean")
        elif row[field] is not None:
            errors.add(path, f"{field} requires all datapoints to be measured")


def _numerical(items, doc, errors):
    path = "numerical_results"
    benchmark, run = doc["benchmark"], doc["run"]
    roles = set(benchmark["roles"]) if isinstance(benchmark.get("roles"), list) else set()
    nq = benchmark["num_questions"] if _int(benchmark.get("num_questions")) else 1
    matrix_mode = _has_matrix(doc)
    minimum = 0 if matrix_mode else 1
    if not isinstance(items, list) or not minimum <= len(items) <= MAX_CONFIGS:
        errors.add(path, f"must be a list of 1 to {MAX_CONFIGS} configurations")
        return
    total = run.get("total_configurations")
    if _int(total) and len(items) > total:
        errors.add(path, f"has {len(items)} entries but run.total_configurations is {total}")
    if run.get("results_kind") == "full" and _int(total) and len(items) != total:
        errors.add(path, "a full result must include every configuration (run.total_configurations)")
    seen, best = set(), 0
    for i, item in enumerate(items):
        p = f"{path}[{i}]"
        if not _keys(item, p, ["config", "accuracy", "latency_seconds", "num_samples"],
                     ["label", "cost_usd_per_sample", "input_tokens", "output_tokens", "is_best", "datapoints"] + _extensions(doc), errors):
            continue
        key = _assignment(item, "config", f"{p}.config", roles, errors)
        if key is not None:
            if key in seen:
                errors.add(p, "duplicate configuration")
            seen.add(key)
        if "label" in item and not _str(item["label"], 0, 500):
            errors.add(p, "label must be a string of at most 500 characters")
        if not _num(item.get("accuracy")):
            errors.add(p, "accuracy must be a finite number")
        lat = item.get("latency_seconds")
        if not _num(lat) or lat < 0:
            errors.add(p, "latency_seconds must be a number >= 0")
        cost = item.get("cost_usd_per_sample")
        if "cost_usd_per_sample" in item and cost is not None and (not _num(cost) or cost < 0):
            errors.add(p, "cost_usd_per_sample must be null or a number >= 0")
        for k in ("input_tokens", "output_tokens"):
            if k in item:
                _tokens(item[k], f"{p}.{k}", errors)
        ns = item.get("num_samples")
        if not _int(ns) or not 1 <= ns <= nq:
            errors.add(p, "num_samples must be an integer from 1 to benchmark.num_questions")
        elif run.get("results_kind") == "full" and ns != nq:
            errors.add(p, "a full result must evaluate every question (num_samples == num_questions)")
        if "is_best" in item:
            if not isinstance(item["is_best"], bool):
                errors.add(p, "is_best must be true or false")
            elif item["is_best"]:
                best += 1
        if matrix_mode and "datapoints" not in item:
            errors.add(p, "matrix rows require datapoints")
        if "datapoints" in item:
            scores = _datapoints(item["datapoints"], f"{p}.datapoints", nq, errors, matrix_mode,
                                 token_version=doc.get("schema_version") == TOKEN_VERSION)
            if doc.get("schema_version") == TOKEN_VERSION and isinstance(item["datapoints"], list):
                _reconcile_receipts(item, p, errors)
            if isinstance(item["datapoints"], list) and _int(ns) and len(item["datapoints"]) != ns:
                errors.add(p, "num_samples must equal the number of datapoints")
            if scores and _num(item.get("accuracy")) and abs(sum(scores) / len(scores) - item["accuracy"]) > MEAN_TOLERANCE:
                errors.add(p, "accuracy does not match the mean of the datapoint scores")
    if best > 1:
        errors.add(path, "at most one configuration may have is_best true")


def _text(items, doc, errors):
    path = "questions_and_responses"
    benchmark = doc["benchmark"]
    roles = set(benchmark["roles"]) if isinstance(benchmark.get("roles"), list) else set()
    nq = benchmark["num_questions"] if _int(benchmark.get("num_questions")) else 1
    if not isinstance(items, list) or len(items) > min(nq, MAX_QUESTIONS):
        errors.add(path, "must be a list with at most one entry per question")
        return
    seen = set()
    for i, item in enumerate(items):
        p = f"{path}[{i}]"
        if not _keys(item, p, ["datapoint_index", "question", "responses"], ["reference_answer"], errors):
            continue
        idx = item.get("datapoint_index")
        if not _int(idx) or not 0 <= idx < nq:
            errors.add(p, "datapoint_index must be an integer from 0 to num_questions - 1")
        elif idx in seen:
            errors.add(p, f"duplicate datapoint_index {idx}")
        else:
            seen.add(idx)
        if not _str(item.get("question"), 1, MAX_TEXT):
            errors.add(p, f"question must be 1 to {MAX_TEXT} characters")
        ref = item.get("reference_answer")
        if "reference_answer" in item and ref is not None and not _str(ref, 0, MAX_TEXT):
            errors.add(p, f"reference_answer must be null or at most {MAX_TEXT} characters")
        responses = item.get("responses")
        if not isinstance(responses, list) or len(responses) > MAX_CONFIGS:
            errors.add(p, "responses must be a list")
            continue
        for j, resp in enumerate(responses):
            rp = f"{p}.responses[{j}]"
            if not _keys(resp, rp, ["config", "response"], ["score", "transcript", "workflow_trace"] + _extensions(doc), errors):
                continue
            _assignment(resp, "config", f"{rp}.config", roles, errors)
            missing_final = resp.get("response") is None and bool(resp.get("workflow_trace") or resp.get("transcript") or doc.get("trace_parts"))
            if not missing_final and not _str(resp.get("response"), 0, MAX_RESPONSE_TEXT):
                errors.add(rp, f"response must be at most {MAX_RESPONSE_TEXT} characters")
            if "workflow_trace" in resp:
                events = resp["workflow_trace"]
                if not isinstance(events, list) or not all(
                    isinstance(e, dict) and _str(e.get("event"), 1) for e in events
                ):
                    errors.add(rp, "workflow_trace must be an ordered list of named event objects")
            if "transcript" in resp:
                steps = resp["transcript"]
                if not isinstance(steps, list):
                    errors.add(rp, "transcript must be an ordered list")
                else:
                    for k, step in enumerate(steps):
                        sp = f"{rp}.transcript[{k}]"
                        if _keys(step, sp, ["role", "model", "output"], ["input"], errors):
                            if "input" in step and not isinstance(step["input"], dict):
                                errors.add(sp, "input must be an object")
                            if step.get("role") is not None and not _str(step["role"], 1, 200):
                                errors.add(sp, "invalid role")
                            if not _str(step.get("model"), 1, 200):
                                errors.add(sp, "invalid model")
                            if step.get("output") is not None and not isinstance(step["output"], str):
                                errors.add(sp, "output must be text or null")
            if "score" in resp and doc["consent"].get("numerical_results") is False:
                errors.add(rp, "response scores require numerical sharing")
            if "score" in resp and not _num(resp["score"]):
                errors.add(rp, "score must be a finite number")


def _matrix(doc, errors):
    matrix = doc.get("matrix")
    if not _keys(matrix, "matrix", ["configurations", "question_ids", "latency_metric"], [], errors):
        return
    if matrix.get("latency_metric") not in LATENCY_METRICS:
        errors.add("matrix.latency_metric", "unsupported latency definition")
    questions = matrix.get("question_ids")
    if (not isinstance(questions, list) or len(questions) != doc["benchmark"]["num_questions"]
            or not all(_str(q, 1, 200) for q in questions) or len(set(questions)) != len(questions)):
        errors.add("matrix.question_ids", "expected one distinct ID per question")
    configs = matrix.get("configurations")
    if not isinstance(configs, list) or len(configs) != doc["run"]["total_configurations"]:
        errors.add("matrix.configurations", "expected one entry per candidate configuration")
        return
    ids, assignments = set(), set()
    roles = set(doc["benchmark"]["roles"])
    for i, entry in enumerate(configs):
        path = f"matrix.configurations[{i}]"
        if not _keys(entry, path, ["id", "roles"], _extensions(doc), errors):
            continue
        cid = entry.get("id")
        if not _str(cid, 1, 200) or cid in ids:
            errors.add(path, "expected a unique configuration ID")
        else:
            ids.add(cid)
        key = _assignment(entry, "roles", path, roles, errors)
        if key in assignments:
            errors.add(path, "duplicate role assignment")
        assignments.add(key)
    if doc["schema_version"] in (HARNESS_VERSION, TOKEN_VERSION):
        records = doc.get("questions_and_responses")
        for question in records if isinstance(records, list) else ():
            if isinstance(question, dict) and isinstance(question.get("responses"), list):
                for response in question["responses"]:
                    if isinstance(response, dict) and configuration_identity(response) not in assignments:
                        errors.add("questions_and_responses", "configuration is outside the declared axis")
    count = 0
    rows = doc.get("numerical_results")
    if not isinstance(rows, list):
        errors.add("matrix", "matrix sharing requires numerical results")
        return
    for row in rows:
        if not isinstance(row, dict):
            continue
        if configuration_identity(row) not in assignments:
            errors.add("numerical_results", "configuration is outside the declared axis")
        if isinstance(row.get("datapoints"), list):
            count += len(row["datapoints"])
    if count != doc["run"]["evaluated_cells"]:
        errors.add("run.evaluated_cells", "must equal the number of observed matrix cells")


def validate(doc):
    """Return a list of human-readable problems; an empty list means valid."""
    errors = _Errors()
    top_optional = ["trace_parts", "run_id", "agentopt_version", "numerical_results", "questions_and_responses"]
    if isinstance(doc, dict) and _has_matrix(doc):
        top_optional.append("matrix")
    if not _keys(doc, "submission", ["schema_version", "submission_id", "created_at", "consent", "benchmark", "run"],
                 top_optional, errors):
        return list(errors)
    if doc.get("schema_version") not in (SCHEMA_VERSION, MATRIX_VERSION, HARNESS_VERSION, TOKEN_VERSION):
        errors.add("schema_version", "unsupported submission version")
    sid = doc.get("submission_id")
    if not isinstance(sid, str) or not UUID_RE.fullmatch(sid):
        errors.add("submission_id", "must be a lowercase UUID string")
    if "run_id" in doc and (not isinstance(doc["run_id"], str) or not UUID_RE.fullmatch(doc["run_id"])):
        errors.add("run_id", "must be a lowercase UUID string")
    created = doc.get("created_at")
    if not isinstance(created, str) or not TIME_RE.fullmatch(created):
        errors.add("created_at", "must be a UTC timestamp like 2026-11-29T22:00:00Z")
    else:
        try:
            dt.datetime.fromisoformat(created.replace("Z", "+00:00"))
        except ValueError:
            errors.add("created_at", "is not a real date and time")
    if "agentopt_version" in doc and not _str(doc["agentopt_version"], 1, 64):
        errors.add("agentopt_version", "must be 1 to 64 characters")

    consent = doc.get("consent")
    consent_ok = _keys(consent, "consent", ["numerical_results", "questions_and_responses"], ["notice_version"], errors)
    if consent_ok:
        for k in ("numerical_results", "questions_and_responses"):
            if not isinstance(consent.get(k), bool):
                errors.add(f"consent.{k}", "must be true or false")
        if "notice_version" in consent and not _str(consent["notice_version"], 1, 64):
            errors.add("consent.notice_version", "must be 1 to 64 characters")

    if "trace_parts" in doc:
        parts = doc["trace_parts"]
        if (not consent_ok or consent.get("questions_and_responses") is not True
                or not isinstance(parts, list) or not parts
                or not all(isinstance(p, str) and UUID_RE.fullmatch(p) for p in parts)
                or len(set(parts)) != len(parts) or sid in parts):
            errors.add("trace_parts", "expected unique private submission IDs with text sharing enabled")

    bench = doc.get("benchmark")
    bench_ok = _keys(bench, "benchmark", ["name", "roles", "num_questions"], ["description", "metric"], errors)
    if bench_ok:
        if not _str(bench.get("name"), 1, 200):
            errors.add("benchmark.name", "must be 1 to 200 characters")
        for k, hi in (("description", 2000), ("metric", 200)):
            if k in bench and not _str(bench[k], 0, hi):
                errors.add(f"benchmark.{k}", f"must be at most {hi} characters")
        roles = bench.get("roles")
        if (not isinstance(roles, list) or not 1 <= len(roles) <= MAX_ROLES or len(set(map(str, roles))) != len(roles)
                or not all(_str(r, 1, 64) for r in roles)):
            errors.add("benchmark.roles", f"must be 1 to {MAX_ROLES} unique role names of 1 to 64 characters")
            bench_ok = False
        nq = bench.get("num_questions")
        if not _int(nq) or not 1 <= nq <= MAX_QUESTIONS:
            errors.add("benchmark.num_questions", f"must be an integer from 1 to {MAX_QUESTIONS}")
            bench_ok = False

    run = doc.get("run")
    run_ok = _keys(run, "run", ["results_kind", "total_configurations", "evaluated_cells"],
                   ["method", "objective_mode", "stop_reason", "selection_cost_usd", "selection_wall_time_seconds"], errors)
    if run_ok:
        if run.get("results_kind") not in ("full", "estimate"):
            errors.add("run.results_kind", "must be 'full' or 'estimate'")
        tc, cells = run.get("total_configurations"), run.get("evaluated_cells")
        if not _int(tc) or not 1 <= tc <= MAX_CONFIGS:
            errors.add("run.total_configurations", f"must be an integer from 1 to {MAX_CONFIGS}")
            run_ok = False
        if not _int(cells) or cells < 0:
            errors.add("run.evaluated_cells", "must be an integer >= 0")
            run_ok = False
        if run.get("objective_mode") not in (None, "single", "multi"):
            errors.add("run.objective_mode", "must be 'single' or 'multi'")
        for k in ("method", "stop_reason"):
            if run.get(k) is not None and not _str(run[k], 1, 64):
                errors.add(f"run.{k}", "must be null or 1 to 64 characters")
        for k in ("selection_cost_usd", "selection_wall_time_seconds"):
            if run.get(k) is not None and (not _num(run[k]) or run[k] < 0):
                errors.add(f"run.{k}", "must be null or a number >= 0")
        if run_ok and bench_ok:
            cells_max = tc * bench["num_questions"]
            if cells > cells_max:
                errors.add("run.evaluated_cells", "exceeds total_configurations x num_questions")
            elif run.get("results_kind") == "full" and cells != cells_max:
                errors.add("run.results_kind", "'full' requires every configuration on every question; use 'estimate'")
            elif run.get("results_kind") == "estimate" and cells == cells_max:
                errors.add("run.results_kind", "every cell was evaluated, so this is 'full'")

    if consent_ok and isinstance(consent.get("numerical_results"), bool):
        if consent["numerical_results"] and "numerical_results" not in doc:
            errors.add("numerical_results", "consent.numerical_results is true, so this section is required")
        if not consent["numerical_results"] and isinstance(run, dict):
            if "selection_cost_usd" in run or "selection_wall_time_seconds" in run:
                errors.add("run", "cost and wall time require numerical sharing")
        if not consent["numerical_results"] and "numerical_results" in doc:
            errors.add("numerical_results", "present although consent.numerical_results is false")
    if consent_ok and isinstance(consent.get("questions_and_responses"), bool):
        if consent["questions_and_responses"] and "questions_and_responses" not in doc:
            errors.add("questions_and_responses", "consent.questions_and_responses is true, so this section is required")
        if not consent["questions_and_responses"] and "questions_and_responses" in doc:
            errors.add("questions_and_responses", "present although consent.questions_and_responses is false")

    if bench_ok and run_ok and "numerical_results" in doc and consent_ok and consent.get("numerical_results") is True:
        _numerical(doc["numerical_results"], doc, errors)
    if bench_ok and run_ok and _has_matrix(doc):
        _matrix(doc, errors)
    if bench_ok and "questions_and_responses" in doc and consent_ok and consent.get("questions_and_responses") is True:
        _text(doc["questions_and_responses"], doc, errors)
    if not errors:
        _scan_secrets(doc, "submission", errors)
    return list(errors)


# ---------------------------------------------------------------- build ----

def _combo_from_label(label):
    combo, prev = {}, None
    for part in label.split(" + "):
        if "=" in part:
            prev, model = part.split("=", 1)
            combo[prev] = model
        elif prev is not None:
            combo[prev] += " + " + part
        else:
            combo[part] = part
    return combo


def _cost(model_result):
    try:
        from agentopt.model_price import compute_price
    except ImportError:
        return None
    points = model_result.get("datapoint_results") or []
    if points and all("deployment_cost_usd" in p for p in points):
        costs = [p["deployment_cost_usd"] for p in points]
        return None if None in costs else math.fsum(costs) / len(points)
    if not model_result.get("input_tokens") and not model_result.get("output_tokens"):
        return None
    total = compute_price(model_result.get("input_tokens", {}), model_result.get("output_tokens", {}))
    n = len(model_result.get("datapoint_results") or []) or 1
    return None if total is None else total / n


def build(results, *, name, num_questions, description=None, metric=None, share_numbers=True,
          text_records=None, agentopt_version=None, notice_version=None, include_datapoints=True):
    """Convert a ``results.json`` (a dumped ``SelectionResults``) to a submission.

    ``text_records`` is the optional questions and responses section; it is only
    included when given, and the consent flag follows from that.
    """
    if not share_numbers and text_records is None:
        return None
    items = results.get("results", [])
    matrix = results.get("matrix")
    matrix_mode = matrix is not None and share_numbers and include_datapoints
    if matrix is not None and len(matrix["question_ids"]) != num_questions:
        raise ValueError("num_questions differs from the supplied question axis")
    roles = []
    if matrix:
        roles = list(dict.fromkeys(role for c in matrix["configurations"] for role in c["roles"]))
    configs = []
    for r in items:
        combo = r.get("combo") or _combo_from_label(r["model_name"])
        for role in combo:
            if role not in roles:
                roles.append(role)
        configs.append((r, combo))
    cells = results.get("total_evaluations") or sum(len(r.get("datapoint_results") or []) for r in items)
    total = len(matrix["configurations"]) if matrix else max(len(items), 1)
    doc = {
        "schema_version": MATRIX_VERSION if matrix_mode else SCHEMA_VERSION,
        "submission_id": str(uuid.uuid4()),
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "consent": {"numerical_results": bool(share_numbers), "questions_and_responses": text_records is not None},
        "benchmark": {"name": name, "roles": roles, "num_questions": num_questions},
        "run": {
            "results_kind": "full" if cells == total * num_questions else "estimate",
            "total_configurations": total,
            "evaluated_cells": cells,
            "stop_reason": results.get("stop_reason"),
        },
    }
    if matrix_mode:
        doc["matrix"] = {**matrix, "configurations": [
            {k: v for k, v in c.items() if k not in HARNESS_FIELDS or v is not None}
            for c in matrix["configurations"]
        ]}
    if notice_version:
        doc["consent"]["notice_version"] = notice_version
    if agentopt_version:
        doc["agentopt_version"] = agentopt_version
    if description:
        doc["benchmark"]["description"] = description
    if metric:
        doc["benchmark"]["metric"] = metric
    if results.get("objective_mode"):
        doc["run"]["objective_mode"] = results["objective_mode"]
    if share_numbers:
        doc["run"]["selection_cost_usd"] = (
            None if results.get("unmeasured_failed_attempts") else results.get("selection_cost")
        )
        doc["run"]["selection_wall_time_seconds"] = results.get("selection_wall_time_seconds")
        out = []
        for r, combo in configs:
            if r["accuracy"] is None:
                continue
            points = r.get("datapoint_results") or []
            if matrix_mode:
                if not points:
                    continue
                costs = [d.get("deployment_cost_usd") for d in points]
                mean_cost = math.fsum(costs) / len(costs) if all(c is not None for c in costs) else None
            else:
                mean_cost = _cost(r)
            row = {
                "config": combo, **_metadata(r), "label": r["model_name"], "accuracy": r["accuracy"],
                "latency_seconds": r["latency_seconds"], "cost_usd_per_sample": mean_cost,
                "num_samples": len(r.get("datapoint_results") or []) or 1, "is_best": bool(r.get("is_best")),
            }
            if len(row["label"]) > 500:
                del row["label"]
            if not any(
                (p.get("input_tokens") == {} and p.get("output_tokens") == {})
                or any(c.get("prompt_tokens") is None for c in p.get("calls", []))
                for p in points
            ):
                for key in ("input_tokens", "output_tokens"):
                    if key in r:
                        row[key] = r[key]
            if include_datapoints and points:
                row["datapoints"] = []
                for d in points:
                    point = {"index": d["datapoint_index"], "score": d["score"], "latency_seconds": d["latency_seconds"]}
                    keys = ["input_tokens", "output_tokens"]
                    if matrix_mode:
                        point["deployment_cost_usd"] = d.get("deployment_cost_usd")
                        keys += ["total_input_tokens", "total_output_tokens"]
                    if not (d.get("input_tokens") == {} and d.get("output_tokens") == {}) and not any(
                        c.get("prompt_tokens") is None for c in d.get("calls", [])
                    ):
                        point.update({k: d[k] for k in keys if k in d})
                        if matrix_mode and (details := _reported_details(d.get("calls", []))):
                            point["token_details"] = details
                            doc["schema_version"] = TOKEN_VERSION
                    row["datapoints"].append(point)
            out.append(row)
        doc["numerical_results"] = out
    if text_records is not None:
        if not share_numbers:
            text_records = [
                {**record, "responses": [
                    {k: v for k, v in response.items() if k != "score"}
                    for response in record["responses"]
                ]} for record in text_records
            ]
        doc["questions_and_responses"] = text_records
    if (any(_metadata(row) for row in doc.get("numerical_results", []))
            or any(_metadata(c) for c in doc.get("matrix", {}).get("configurations", []))
            or any(_metadata(r) for q in text_records or [] for r in q["responses"])):
        if doc["schema_version"] != TOKEN_VERSION:
            doc["schema_version"] = HARNESS_VERSION
    return doc


def build_replay(replay):
    """Import the numerical matrix from an archived AgentOpt 0.1-draft replay."""
    if replay.get("schema_version") != "0.1-draft" or replay.get("run_type") != "offline_matrix_replay":
        raise ValueError("expected an archived 0.1-draft offline matrix replay")
    if replay["sharing"] != {"numerical_results": True, "questions_and_responses": False}:
        raise ValueError("the replay importer supports numbers-only submissions")
    benchmark = replay["benchmark"]
    if replay["metrics"]["latency_seconds"] != (
        "Sum of successful model calls' server-reported latencies within this workflow evaluation (seconds)."
    ):
        raise ValueError("unrecognized replay latency definition")
    configs = benchmark["configuration_axis"]
    questions = benchmark["question_axis"]
    indexes = {qid: i for i, qid in enumerate(questions)}
    groups = {c["id"]: [] for c in configs}
    for cell in replay["observations"]:
        groups[cell["configuration_id"]].append({
            "datapoint_index": indexes[cell["question_id"]],
            "score": cell["score"], "latency_seconds": cell["latency_seconds"],
            "deployment_cost_usd": cell["deployment_cost_usd"],
            "total_input_tokens": cell["input_tokens"], "total_output_tokens": cell["output_tokens"],
        })
    rows = []
    for config in configs:
        points = groups[config["id"]]
        if points:
            rows.append({
                "combo": config["roles"], **_metadata(config), "model_name": config["id"], "datapoint_results": points,
                "accuracy": math.fsum(p["score"] for p in points) / len(points),
                "latency_seconds": math.fsum(p["latency_seconds"] for p in points) / len(points),
            })
    selection = replay["selection"]
    doc = build({
        "matrix": {"question_ids": questions, "configurations": configs, "latency_metric": "cumulative_llm_server_seconds"},
        "results": rows, "total_evaluations": len(replay["observations"]),
        "selection_cost": selection["replay_api_spend_usd"], "objective_mode": selection["objective_mode"],
        "stop_reason": selection["stop_reason"],
    }, name=benchmark["name"], num_questions=len(questions), metric=replay["metrics"]["score"])
    doc["submission_id"] = replay["run_id"]
    return doc
