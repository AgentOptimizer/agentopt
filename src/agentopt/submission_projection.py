"""Numerical projections shared by the local and hosted Explorer."""
import math


def explorer_run(doc):
    """Calculate assignment means over their observed questions in a validated matrix."""
    if not doc["consent"]["numerical_results"] or doc["schema_version"] != "1.1":
        return None
    sparse = doc["run"]["results_kind"] == "estimate"
    bench = doc["benchmark"]
    roles = bench["roles"]
    matrix = doc["matrix"]
    questions = bench["num_questions"]
    ids = {tuple(item["roles"].get(r) for r in roles): item["id"] for item in matrix["configurations"]}
    model_indices = {}
    configurations = []
    seen = set()
    for row in doc["numerical_results"]:
        assignment = tuple(row["config"].get(r) for r in roles)
        points = row.get("datapoints", [])
        samples = len(points)
        if assignment in seen or assignment not in ids or (not sparse and samples != questions):
            return None
        seen.add(assignment)
        if not samples:
            continue
        if any(point["deployment_cost_usd"] is None for point in points):
            return None
        models = [-1 if model is None else model_indices.setdefault(model, len(model_indices)) for model in assignment]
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
    return {"id": "run-" + sid, "name": f"{bench['name']} 路 {sid[:8]}", "group": "Submitted runs",
            "metric": bench.get("metric") or "Mean score", "roles": roles, "models": list(model_indices),
            "configs": configurations, "questions": questions, "frontier": frontier, "latency": True,
            "submission_id": sid, "evaluated_cells": doc["run"]["evaluated_cells"],
            "results_kind": doc["run"]["results_kind"], "total_cells": questions * len(ids),
            "latency_metric": matrix["latency_metric"]}
