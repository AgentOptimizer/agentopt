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

    choices = {"0": SharingOptions(False, False)}
    if numbers is not False:
        choices["1"] = SharingOptions(True, False)
    if text is not False:
        choices["2"] = SharingOptions(False, True)
    if numbers is not False and text is not False:
        choices["1,2"] = SharingOptions()
    labels = {"1,2": "1,2 (both)", "1": "1", "2": "2", "0": "0 (neither)"}
    enabled = [key for key, on in (("1", requested.numerical_results), ("2", requested.questions_and_responses)) if on]
    default = ",".join(enabled) or "0"
    default_names = {"1,2": "both", "1": "1", "2": "2", "0": "neither"}
    menu = " | ".join([f"Enter ({default_names[default]})"] +
                      [label for key, label in labels.items() if key in choices and key != default])
    while True:
        try:
            answer = input(f"Choose [{menu}]: ").strip()
            answer = answer.replace(" ", "") if answer else default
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
