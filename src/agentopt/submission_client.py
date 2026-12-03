"""Send a prepared benchmark submission to the selected AgentOpt receiver."""
import httpx

from .submission_format import validate


DEFAULT_PORT = 8765


class SubmissionUploadError(RuntimeError):
    """The receiver did not confirm storage of this submission."""


def https_endpoint(value: str) -> str:
    """Validate the full submission URL before collecting or sending a run."""
    try:
        url = httpx.URL(value)
    except httpx.InvalidURL as exc:
        raise ValueError("Invalid HTTPS submission URL") from exc
    if url.scheme != "https" or not url.host or url.userinfo or url.query or url.fragment:
        raise ValueError("Use an HTTPS submission URL without credentials, query, or fragment")
    return str(url)


def upload_submission(submission: dict, *, port: int = DEFAULT_PORT, endpoint: str | None = None) -> dict:
    """Send one validated payload. Keep its submission ID when retrying."""
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Submission port must be between 1 and 65535")
    problems = validate(submission)
    if problems:
        raise ValueError("Invalid submission: " + " | ".join(problems[:10]))
    consent = submission["consent"]
    if not (consent["numerical_results"] or consent["questions_and_responses"]):
        raise ValueError("Both sharing options are off")

    url = https_endpoint(endpoint) if endpoint is not None else f"http://127.0.0.1:{port}/v1/submissions"
    try:
        response = httpx.post(url, json=submission, trust_env=False, follow_redirects=False,
                              timeout=httpx.Timeout(30, connect=2))
    except httpx.RequestError as exc:
        raise SubmissionUploadError(f"No receipt from the receiver at {url}") from exc
    if response.status_code not in (200, 201):
        raise SubmissionUploadError(f"The receiver returned HTTP {response.status_code}")
    try:
        receipt = response.json()
    except ValueError as exc:
        raise SubmissionUploadError("Invalid receipt from the receiver") from exc
    expected = "stored" if response.status_code == 201 else "already_stored"
    if (not isinstance(receipt, dict) or receipt.get("submission_id") != submission["submission_id"]
            or receipt.get("status") != expected):
        raise SubmissionUploadError("The receiver did not confirm this submission ID")
    return receipt
