"""Read the public numerical feed for one verified, approved submission."""
import argparse
import json
from uuid import UUID

import httpx


SITE = "https://agentoptimizer.github.io/agentopt/"
FEED = "https://agentopt-submissions.agentopt-lab.workers.dev/v1/explorer/runs"


def check_result(submission_id):
    if str(UUID(submission_id)) != submission_id:
        raise ValueError("Expected a canonical lowercase submission UUID")
    run = "run-" + submission_id
    url = SITE + "benchmark-results/frontiers/#" + run
    try:
        response = httpx.get(FEED, timeout=10, follow_redirects=False)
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
    parser.add_argument("submission_id")
    args = parser.parse_args()
    print(json.dumps(check_result(args.submission_id)))
