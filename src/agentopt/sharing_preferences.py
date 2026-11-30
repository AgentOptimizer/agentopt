"""Resolve first-use sharing choices before recording benchmark observations."""
import json
import sys
from pathlib import Path

from .model_selection.base import SharingOptions, save_json


def _preference_path(port):
    scope = "local-file" if port is None else f"localhost-{port}"
    return Path.home() / ".agentopt" / "sharing-v1" / f"{scope}.json"


def _read_choices(path):
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return SharingOptions(doc["numerical_results"], doc["questions_and_responses"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def choose_sharing(*, port=None, numbers=None, text=None, review=False, confirmed=False):
    """Remember an interactive choice per destination. CLI overrides apply to this run."""
    path = _preference_path(port)
    saved = _read_choices(path)
    defaults = saved or SharingOptions()
    requested = SharingOptions(defaults.numerical_results if numbers is None else numbers,
                               defaults.questions_and_responses if text is None else text)
    print("Sharing:", flush=True)
    print(f"1. Numerical evaluation results [{'on' if requested.numerical_results else 'off'}]: "
          "model assignments, question IDs, scores, latency, costs and token usage.", flush=True)
    print(f"2. Question and answer text [{'on' if requested.questions_and_responses else 'off'}]: "
          "the original question and the agent's actual final answer for each evaluated assignment. "
          "This text is also recorded in enabled Gittins checkpoints.", flush=True)
    if port is None:
        print("Selected data will be available for local export. This step does not upload it.", flush=True)
    else:
        print(f"Selected data will be saved locally and uploaded to http://127.0.0.1:{port}/v1/submissions "
              "after evaluation.", flush=True)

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
    labels = {"1,2": "both", "1": "numerical results only", "2": "question and answer text only",
              "0": "neither; continue evaluation"}
    menu = " | ".join(f"{key} = {label}" for key, label in labels.items() if key in choices)
    print("Choose what to share before evaluation. Your choice will be remembered for this destination.", flush=True)
    while True:
        try:
            answer = input(f"{menu}\nYour choice: ").replace(" ", "").strip()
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
