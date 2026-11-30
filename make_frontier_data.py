"""Build data.json for the AgentOpt Pareto preview.
Quality = mean score over questions. Cost = mean USD per question x 1000 (USD per 1,000 queries).
Latency (HotpotQA and MathQA only) = mean cumulative server-side LLM latency per question, in seconds.
Frontier = configurations no other configuration beats on both quality (higher) and cost (lower).
The page computes the three-objective (quality, cost, latency) frontier itself from the same numbers."""
import csv, json, re, sys
from pathlib import Path

DATA = Path(sys.argv[1]); OUT = Path(sys.argv[2])

def read_matrix(path):
    with open(path, newline='') as f:
        r = csv.reader(f); next(r)
        return {row[0]: [float(x) for x in row[1:]] for row in r}

def mean(v): return sum(v) / len(v)

def frontier(rows):  # rows sorted by cost asc; returns indices on the frontier
    best, out = -1.0, []
    for i, (q, c) in enumerate(rows):
        if q > best + 1e-12:
            out.append(i); best = q
    return out

BENCH = [
  ("hotpotqa", "HotpotQA", "Question answering", "Mean answer score", "qa"),
  ("mathqa",   "MathQA",   "Question answering", "Mean accuracy",     "qa"),
  ("bing_querylogs",   "Bing query logs",   "Data pipelines (SCOPE)", "Mean performance score", "scope"),
  ("restaurant_valid", "Restaurant (valid)", "Data pipelines (SCOPE)", "Mean performance score", "scope"),
  ("restaurant_test",  "Restaurant (test)",  "Data pipelines (SCOPE)", "Mean performance score", "scope"),
  ("stackoverflow",    "Stack Overflow",     "Data pipelines (SCOPE)", "Mean performance score", "scope"),
  ("bird_dev",         "BIRD dev",           "Data pipelines (SCOPE)", "Mean performance score", "scope"),
  ("bird_mini_dev",    "BIRD mini-dev",      "Data pipelines (SCOPE)", "Mean performance score", "scope"),
]

out = {"benchmarks": []}
for key, name, group, metric, kind in BENCH:
    if kind == "qa":
        d = DATA / key
        acc = read_matrix(d / "accuracy_matrix.csv"); cost = read_matrix(d / "cost_matrix_usd.csv")
        lat = read_matrix(d / "latency_matrix_seconds.csv")
        assert acc.keys() == cost.keys() == lat.keys()
        roles, models, cfgs = [], [], []
        def mid(m):
            if m not in models: models.append(m)
            return models.index(m)
        for rowname in acc:
            parts = [p.split("=", 1) for p in rowname.split(" + ")]
            for r, _ in parts:
                if r not in roles: roles.append(r)
            asg = {r: m for r, m in parts}
            cfgs.append((rowname, [mid(asg[r]) for r in roles], mean(acc[rowname]), mean(cost[rowname]) * 1000, mean(lat[rowname])))
        nq = len(next(iter(acc.values())))
    else:
        d = DATA / "scope" / key
        acc = read_matrix(d / "accuracy_matrix.csv"); cost = read_matrix(d / "cost_matrix_usd.csv")
        conf = json.load(open(d / "configs.json"))
        roles, models, cfgs = [], [], []
        for c in conf:
            for r in c["config"]:
                if r not in roles: roles.append(r)
        def mid(m):
            if m not in models: models.append(m)
            return models.index(m)
        for c in conf:
            rn = c["model_name"]
            asg = [mid(c["config"][r]) if r in c["config"] else -1 for r in roles]
            cfgs.append((str(c["config_id"]), asg, mean(acc[rn]), mean(cost[rn]) * 1000, None))
        nq = len(next(iter(acc.values())))
    # sort by cost asc, then quality desc
    order = sorted(range(len(cfgs)), key=lambda i: (cfgs[i][3], -cfgs[i][2]))
    cfgs = [cfgs[i] for i in order]
    fr = frontier([(c[2], c[3]) for c in cfgs])
    out["benchmarks"].append({
        "id": key, "name": name, "group": group, "metric": metric,
        "questions": nq, "roles": roles, "models": models,
        "latency": kind == "qa",
        "configs": [[c[0], c[1], round(c[2], 4), float(f"{c[3]:.5g}")] + ([float(f"{c[4]:.5g}")] if c[4] is not None else []) for c in cfgs],
        "frontier": fr,
    })
    print(f"{name:18s} configs={len(cfgs):5d} questions={nq:5d} roles={roles} models={len(models):2d} frontier={len(fr)}")

OUT.write_text(json.dumps(out, separators=(",", ":")))
print("bytes:", OUT.stat().st_size)
