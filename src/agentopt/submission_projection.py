"""Numerical projections shared by the local and hosted Explorer."""
import math

if __package__:
    from .submission_format import configuration_identity
else:  # Standalone Cloudflare worker bundle
    from submission_format import configuration_identity


def explorer_run(doc):
    """Calculate assignment means over their observed questions in a validated matrix."""
    if not doc["consent"]["numerical_results"] or doc["schema_version"] not in ("1.1", "1.2", "1.3") or "matrix" not in doc:
        return None
    sparse = doc["run"]["results_kind"] == "estimate"
    bench = doc["benchmark"]
    roles = bench["roles"]
    matrix = doc["matrix"]
    questions = bench["num_questions"]
    ids = {configuration_identity(item, "roles"): item["id"] for item in matrix["configurations"]}
    model_indices = {}
    configurations = []
    seen = set()
    for row in doc["numerical_results"]:
        assignment = configuration_identity(row)
        points = row.get("datapoints", [])
        samples = len(points)
        if assignment in seen or assignment not in ids or (not sparse and samples != questions):
            return None
        seen.add(assignment)
        if not samples:
            continue
        if any(point["deployment_cost_usd"] is None for point in points):
            return None
        models = [-1 if model is None else model_indices.setdefault(model, len(model_indices)) for model in (row["config"].get(r) for r in roles)]
        configurations.append([
            ids[assignment], models,
            math.fsum(point["score"] for point in points) / samples,
            math.fsum(point["deployment_cost_usd"] for point in points) / samples * 1000,
            math.fsum(point["latency_seconds"] for point in points) / samples,
            samples,
        ])
    if not configurations or (not sparse and seen != ids.keys()):
        return None
    configurations.sort(key=lambda c: (c[3], -c[2], c[0]))
    frontier = []
    for i, config in enumerate(configurations):
        if (not frontier or config[2] > configurations[frontier[-1]][2]
                or config[2:4] == configurations[frontier[-1]][2:4]):
            frontier.append(i)
    sid = doc["submission_id"]
    # Preserve the existing positional model-only feed and attach the full
    # assignment by axis ID for readers that understand the extension.
    extra = {"configuration_axis": matrix["configurations"]} if doc["schema_version"] in ("1.2", "1.3") else {}
    return {**extra, "id": "run-" + sid, "name": bench["name"], "group": "Submitted runs",
            "metric": bench.get("metric") or "Mean score", "roles": roles, "models": list(model_indices),
            "configs": configurations, "questions": questions, "frontier": frontier, "latency": True,
            "submission_id": sid, "evaluated_cells": doc["run"]["evaluated_cells"],
            "results_kind": doc["run"]["results_kind"], "total_cells": questions * len(ids),
            "latency_metric": matrix["latency_metric"]}
