"""Read the public numerical feed for one verified, approved submission."""
import argparse
import json
from uuid import UUID

import httpx


SITES = {
    "team": ("https://agentoptimizer.github.io/agentopt/", "agentopt-submissions"),
    "pilot": ("https://agentopt-explorer-pilot.agentopt-lab.workers.dev/", "agentopt-submissions-test"),
}


def check_result(submission_id, site):
    if str(UUID(submission_id)) != submission_id:
        raise ValueError("Expected a canonical lowercase submission UUID")
    base, receiver = SITES[site]
    run = "run-" + submission_id
    url = base + "benchmark-results/frontiers/#" + run
    feed = f"https://{receiver}.agentopt-lab.workers.dev/v1/explorer/runs"
    try:
        response = httpx.get(feed, timeout=10, follow_redirects=False)
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPStatusError as error:
        return {"status": "unverified", "http_status": error.response.status_code, "url": url}
    except (httpx.HTTPError, ValueError):
        return {"status": "unverified", "url": url}
    runs = data.get("benchmarks") if isinstance(data, dict) else None
    if not isinstance(runs, list) or data.get("submitted_runs_unavailable"):
        return {"status": "unverified", "url": url}
    found = any(isinstance(row, dict) and row.get("id") == run for row in runs)
    return {"status": "visible" if found else "pending", "url": url}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True, choices=SITES)
    parser.add_argument("submission_id")
    args = parser.parse_args()
    print(json.dumps(check_result(args.submission_id, args.site)))
