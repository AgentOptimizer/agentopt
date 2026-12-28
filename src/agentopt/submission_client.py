"""Send a prepared benchmark submission to the selected AgentOpt receiver."""
import hashlib
import os
from pathlib import Path

import httpx

from .submission_format import validate
from .trace_archive import archive_documents


DEFAULT_PORT = 8765


# Keep previously queued pilot submissions on the pilot receiver.
PILOT_SUBMISSION_URL = "https://agentopt-submissions-test.agentopt-lab.workers.dev/v1/submissions"
TEAM_SUBMISSION_URL = "https://agentopt-submissions.agentopt-lab.workers.dev/v1/submissions"
# Existing clients keyed consent files by the SHA-256 of the pilot's original URL.
PILOT_PREFERENCE_KEY = "a405b24b51ff9ee895293495fc81963148fbb97b382a0c54b37746edee6641fa"
PUBLIC_NOTICE = "team-explorer-v1"


def configured_team_url():
    return os.environ.get("AGENTOPT_SUBMISSION_URL", TEAM_SUBMISSION_URL)


def team_endpoint():
    value = configured_team_url()
    return https_endpoint(value) if value else None


def submit_sdk_result(result, *, name, endpoint, checkpoint=False, restored_only=False):
    from .model_selection.base import save_json
    from .submission_outbox import enqueue_submission

    doc = result.build_submission(name=name)
    if doc is None:
        return
    doc["consent"]["notice_version"] = PUBLIC_NOTICE
    directory = Path.home() / ".agentopt" / "submissions"
    directory.mkdir(parents=True, exist_ok=True)
    def save(document):
        nonlocal doc
        doc = document
        path = directory / (document["submission_id"] + ".json")
        save_json(path, document)
        print(f"Local submission: {path}", flush=True)

    queued = enqueue_submission(doc, endpoint=endpoint, checkpoint=checkpoint, save_local=save,
                                previous_files=directory.glob("*.json") if restored_only else ())
    print("Queued background upload." if queued else "Unchanged checkpoint; no new upload.", flush=True)
    show_delivery(result, doc, endpoint)


def explorer_url(document, destination):
    """Only advertise known Explorer routes for plottable numerical runs."""
    from .submission_projection import explorer_run

    if destination == TEAM_SUBMISSION_URL and document["consent"].get("notice_version") == PUBLIC_NOTICE:
        site = "https://agentoptimizer.github.io/agentopt"
    elif destination.isdecimal():
        site = f"http://127.0.0.1:{destination}"
    else:
        return None
    run = explorer_run(document)
    if run:
        return f"{site}/benchmark-results/frontiers/#{run['id']}"
    return None


def show_delivery(result, document, destination):
    sid = document["submission_id"]
    result.submission_id = sid
    result.explorer_url = explorer_url(document, destination)
    print(f"Check delivery: agentopt upload-status {sid}", flush=True)
    if result.explorer_url:
        label = "Local Explorer (requires --explorer-site)" if destination.isdecimal() else "Public Pareto Explorer"
        print(f"{label} once available: {result.explorer_url}", flush=True)
    elif not document["consent"]["numerical_results"]:
        print("Private submission only. No public result link.", flush=True)
    else:
        print("No Explorer link for this receiver or result. Keep the local results.", flush=True)


class SubmissionUploadError(RuntimeError):
    """The receiver did not confirm storage of this submission."""

    def __init__(self, message, *, retryable=True):
        super().__init__(message)
        self.retryable = retryable


def https_endpoint(value: str) -> str:
    """Validate the full submission URL before collecting or sending a run."""
    try:
        url = httpx.URL(value)
    except httpx.InvalidURL as exc:
        raise ValueError("Invalid HTTPS submission URL") from exc
    if url.scheme != "https" or not url.host or url.userinfo or url.query or url.fragment:
        raise ValueError("Use an HTTPS submission URL without credentials, query, or fragment")
    endpoint = str(url)
    # Retry snapshots queued before the same pilot receiver changed hostname.
    if hashlib.sha256(endpoint.encode("utf-8")).hexdigest() == PILOT_PREFERENCE_KEY:
        return PILOT_SUBMISSION_URL
    return endpoint


def upload_submission(submission: dict, *, port: int | None = None, endpoint: str | None = None) -> dict:
    """Send one validated payload. Keep its submission ID when retrying."""
    if port is None and endpoint is None:
        endpoint = team_endpoint()
        if endpoint is None:
            raise ValueError("Configure a team submission URL or pass a local test port explicitly")
    if port is not None and (type(port) is not int or not 1 <= port <= 65535):
        raise ValueError("Submission port must be between 1 and 65535")
    problems = validate(submission)
    if problems:
        raise ValueError("Invalid submission: " + " | ".join(problems[:10]))
    consent = submission["consent"]
    if not (consent["numerical_results"] or consent["questions_and_responses"]):
        raise ValueError("Both sharing options are off")

    url = https_endpoint(endpoint) if endpoint is not None else f"http://127.0.0.1:{port}/v1/submissions"
    documents = archive_documents(submission)
    for part in documents[:-1]:
        _post_document(url, part)
    return _post_document(url, documents[-1])


def _post_document(url, submission):
    try:
        response = httpx.post(url, json=submission, trust_env=False, follow_redirects=False,
                              timeout=httpx.Timeout(30, connect=2))
    except httpx.RequestError as exc:
        raise SubmissionUploadError(f"No receipt from the receiver at {url}") from exc
    if response.status_code not in (200, 201):
        status = response.status_code
        raise SubmissionUploadError(f"The receiver returned HTTP {status}",
                                    retryable=status in (408, 425, 429) or status >= 500)
    try:
        receipt = response.json()
    except ValueError as exc:
        raise SubmissionUploadError("Invalid receipt from the receiver") from exc
    expected = "stored" if response.status_code == 201 else "already_stored"
    if (not isinstance(receipt, dict) or receipt.get("submission_id") != submission["submission_id"]
            or receipt.get("status") != expected):
        raise SubmissionUploadError("The receiver did not confirm this submission ID")
    return receipt
