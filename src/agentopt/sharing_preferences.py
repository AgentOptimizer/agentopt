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


def choose_sharing(*, port=None, endpoint=None, numbers=None, text=None, review=False, confirmed=False):
    """Remember an interactive choice per destination. CLI overrides apply to this run."""
    path = _preference_path(port, endpoint)
    saved = _read_choices(path)
    defaults = saved or SharingOptions()
    requested = SharingOptions(defaults.numerical_results if numbers is None else numbers,
                               defaults.questions_and_responses if text is None else text)
    if endpoint is not None:
        print(f"AgentOpt will send selected data to {endpoint}. Shared numerical summaries will be public in the team Explorer. Shared question and answer text stays private.", flush=True)
    elif port is None:
        print("AgentOpt will record your selection for local export.", flush=True)
    else:
        print("AgentOpt will record the selected data and send it to the receiver on this computer.", flush=True)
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
        print("No interactive confirmation available. Continuing this run with sharing off.", flush=True)
        return SharingOptions(False, False)

    choices = {"0": SharingOptions(False, False)}
    if numbers is not False:
        choices["1"] = SharingOptions(True, False)
    if text is not False:
        choices["2"] = SharingOptions(False, True)
    if numbers is not False and text is not False:
        choices["1,2"] = SharingOptions()
    labels = {"1,2": "1,2 (both)", "1": "1", "2": "2", "0": "0 (neither)"}
    menu = " | ".join(label for key, label in labels.items() if key in choices)
    while True:
        try:
            answer = input(f"Choose once for future runs [{menu}]: ").replace(" ", "").strip()
        except EOFError:
            print("No choice received. Continuing this run with sharing off.", flush=True)
            return SharingOptions(False, False)
        if answer in choices:
            break
        print("Enter one of the choices shown above.", flush=True)
    choice = choices[answer]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_json(path, {"numerical_results": choice.numerical_results,
                         "questions_and_responses": choice.questions_and_responses})
    except OSError:
        print("Could not save the preference. This choice applies to the current run only; "
              "previous settings may still apply next time.", flush=True)
    return choice
