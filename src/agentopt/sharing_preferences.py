"""Resolve first-use sharing choices before recording benchmark observations."""
import hashlib
import json
import sys
from pathlib import Path

from .model_selection.base import SharingOptions, save_json


def _preference_path(port, endpoint):
    scope = "local-file" if port is None else f"localhost-{port}"
    if endpoint is not None:
        scope = "https-" + hashlib.sha256(endpoint.encode("utf-8")).hexdigest()
    return Path.home() / ".agentopt" / ("sharing-public-v1" if endpoint else "sharing-v1") / f"{scope}.json"


def _read_choices(path):
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return SharingOptions(doc["numerical_results"], doc["questions_and_responses"])
    except (OSError, ValueError, KeyError, TypeError):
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
    saved = _read_choices(path)
    defaults = saved or SharingOptions()
    requested = SharingOptions(defaults.numerical_results if numbers is None else numbers,
                               defaults.questions_and_responses if text is None else text)
    if endpoint is not None:
        print("AgentOpt stores the data you share. Numerical summaries are public in the AgentOpt Pareto Explorer. "
              "Shared questions and answers are stored privately.", flush=True)
    elif port is None:
        print("AgentOpt will record your selection for local export.", flush=True)
    else:
        print("AgentOpt will record the selected data and send it to the receiver on this computer.", flush=True)
    if benchmark_name is not None:
        label = "Dataset shown in Explorer" if endpoint or port is not None else "Dataset for local export"
        print(f"{label}: {benchmark_name}", flush=True)
    print(f"1. Numerical results [{'on' if requested.numerical_results else 'off'}]: "
          "score, latency, cost and tokens by model configuration and question.", flush=True)
    print(f"2. Original questions and the agent's final answers [{'on' if requested.questions_and_responses else 'off'}]",
          flush=True)

    if numbers is False and text is False and not review:
        return SharingOptions(False, False)
    expands = saved and ((requested.numerical_results and not saved.numerical_results)
                         or (requested.questions_and_responses and not saved.questions_and_responses))
    if confirmed or (saved and not review and not expands):
        return requested
    if not sys.stdin or not sys.stdin.isatty():
        print("No interactive terminal. Using the sharing settings shown above for this run.", flush=True)
        return requested

    try:
        share_numbers = numbers is not False and _ask_yes_no(
            "Share numerical evaluation results?", requested.numerical_results)
        share_text = text is not False and _ask_yes_no(
            "Share the original questions and the agent's final answers?", requested.questions_and_responses)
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
