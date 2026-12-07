"""Resolve first-use sharing choices before recording benchmark observations."""
import hashlib
import json
import sys
from pathlib import Path

from .model_selection.base import SharingOptions, save_json
from .submission_client import PILOT_PREFERENCE_KEY, PILOT_SUBMISSION_URL


def _preference_path(port, endpoint):
    scope = "local-file" if port is None else f"localhost-{port}"
    if endpoint is not None:
        key = (PILOT_PREFERENCE_KEY if endpoint == PILOT_SUBMISSION_URL
               else hashlib.sha256(endpoint.encode("utf-8")).hexdigest())
        scope = "https-" + key
    return Path.home() / ".agentopt" / ("sharing-public-v1" if endpoint else "sharing-v1") / f"{scope}.json"


def _read_choices(path):
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return SharingOptions(doc["numerical_results"], doc["questions_and_responses"])
    except FileNotFoundError:
        return None


def _ask_yes_no(question, default):
    hint = "Y/n" if default else "y/N"
    while True:
        answer = input(f"{question} [{hint}]: ").strip().lower()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please enter Y or N.", flush=True)


def choose_sharing(*, port=None, endpoint=None, benchmark_name=None, numbers=None, text=None,
                   review=False, confirmed=False):
    """Remember an interactive choice per destination. CLI overrides apply to this run."""
    path = _preference_path(port, endpoint)
    try:
        saved = _read_choices(path)
        defaults = saved or SharingOptions()
    except (OSError, ValueError, KeyError, TypeError):
        print("Saved sharing choices could not be read. Review them or explicitly confirm this run.", flush=True)
        if not confirmed and (not sys.stdin or not sys.stdin.isatty()):
            return SharingOptions(False, False)
        saved = None
        defaults = SharingOptions() if confirmed else SharingOptions(False, False)
    requested = SharingOptions(defaults.numerical_results if numbers is None else numbers,
                               defaults.questions_and_responses if text is None else text)
    print("Evaluation traces are saved locally under ~/.agentopt/traces/ for every sharing choice.", flush=True)
    if endpoint is not None:
        print("The AgentOpt Explorer website uses shared metrics to show this dataset's Pareto frontier.\n"
              "AgentOpt keeps shared questions and answers private.", flush=True)
    elif port is None:
        print("AgentOpt will record your selection for local export.", flush=True)
    else:
        print("AgentOpt will record the selected data and send it to the receiver on this computer.", flush=True)
    if benchmark_name is not None:
        label = "Dataset" if endpoint or port is not None else "Dataset for local export"
        print(f"{label}: {benchmark_name}", flush=True)
    expands = saved and ((requested.numerical_results and not saved.numerical_results)
                         or (requested.questions_and_responses and not saved.questions_and_responses))
    if (confirmed or (numbers is False and text is False and not review)
            or (saved and not review and not expands) or not sys.stdin or not sys.stdin.isatty()):
        sections = []
        if requested.numerical_results:
            sections.append("score, latency, cost and token counts")
        if requested.questions_and_responses:
            sections.append("original questions, role inputs and outputs, workflow events (including SQL results and fallbacks), final answers, and failure details")
        print("Selected for this run: " + (" and ".join(sections) or "nothing") + ".", flush=True)
        return requested

    try:
        share_numbers = numbers is not False and _ask_yes_no(
            "Share score, latency, cost and token counts for each configuration and question?",
            requested.numerical_results)
        share_text = text is not False and _ask_yes_no(
            "Share the original questions, role inputs and outputs, workflow events (including SQL results and fallbacks), final answers, and failure details?", requested.questions_and_responses)
    except EOFError:
        print("Sharing choices incomplete. Continuing this run with sharing off.", flush=True)
        return SharingOptions(False, False)
    choice = SharingOptions(share_numbers, share_text)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_json(path, {"numerical_results": choice.numerical_results,
                         "questions_and_responses": choice.questions_and_responses})
    except OSError:
        print("Could not save the preference. This choice applies to the current run only; "
              "previous settings may still apply next time.", flush=True)
    return choice
