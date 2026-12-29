"""Resolve first-use sharing choices before recording benchmark observations."""
import argparse
import hashlib
import io
import json
import os
import sys
from pathlib import Path

from .model_selection.base import SharingOptions, save_json
from .submission_client import PILOT_PREFERENCE_KEY, PILOT_SUBMISSION_URL
from .submission_format import unique_fields


def _preference_path(port, endpoint, home=None):
    scope = "local-file" if port is None else f"localhost-{port}"
    if endpoint is not None:
        key = (PILOT_PREFERENCE_KEY if endpoint == PILOT_SUBMISSION_URL
               else hashlib.sha256(endpoint.encode("utf-8")).hexdigest())
        scope = "https-" + key
    return (home or Path.home()) / ".agentopt" / ("sharing-public-v1" if endpoint else "sharing-v1") / f"{scope}.json"


CLI_CHOICES = """Append one of these options to your command:
  Explorer metrics only: --confirm-sharing --share-numerical-results --no-share-text
  Metrics and private text: --confirm-sharing --share-numerical-results --share-text
  Local evaluation only: --no-upload"""


class SharingChoiceRequired(ValueError):
    """The run needs a sharing choice before evaluation can start."""


def add_sharing_arguments(parser):
    parser.epilog = CLI_CHOICES
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("--no-upload", action="store_true", help="Evaluate locally without prompting or uploading")
    consent = parser.add_mutually_exclusive_group()
    consent.add_argument("--review-sharing", action="store_true",
                         help="Review saved choices. Your answers override category flags for this run.")
    consent.add_argument("--confirm-sharing", action="store_true",
                         help="Use the specified categories for this run. This flag alone grants no consent.")
    parser.add_argument("--share-numerical-results", action=argparse.BooleanOptionalAction,
                        help="Share numerical metrics for the Explorer frontier")
    parser.add_argument("--share-text", action=argparse.BooleanOptionalAction,
                        help="Privately share original questions, model inputs and outputs, workflow records, "
                             "final answers and failure details")


def cli_sharing(args, parser, *, endpoint=None, port=None, benchmark_name=None, home=None):
    if args.no_upload:
        endpoint = port = None
    try:
        return choose_sharing(port=port, endpoint=endpoint, benchmark_name=benchmark_name,
                              numbers=args.share_numerical_results, text=args.share_text,
                              review=args.review_sharing, confirmed=args.confirm_sharing, home=home)
    except SharingChoiceRequired as error:
        parser.error(f"{error}\n{CLI_CHOICES}")


def _has_terminal_input():
    try:
        stream = sys.stdin
        if stream is None or not stream.isatty():
            return False
        if os.name == "nt" and isinstance(stream, io.TextIOWrapper):
            # The Windows CRT also reports NUL as a tty. Only a console can read an answer.
            import ctypes
            import msvcrt
            from ctypes import wintypes
            handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
            mode = wintypes.DWORD()
            return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))
        return True
    except (OSError, ValueError):
        return False


def _ask_yes_no(question, default=None):
    hint = "y/n" if default is None else ("Y/n" if default else "y/N")
    while True:
        answer = input(f"{question} [{hint}]: ").strip().lower()
        if not answer and default is not None:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please enter y or n.", flush=True)


def choose_sharing(*, port=None, endpoint=None, benchmark_name=None, numbers=None, text=None,
                   review=False, confirmed=False, home=None):
    """Save only completed interactive choices. Explicit overrides last one run."""
    if port is None and endpoint is None:
        # Explicit categories can still be used to build a local submission file.
        return SharingOptions(numbers is True, text is True)
    path = _preference_path(port, endpoint, home)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
        saved = SharingOptions(doc["numerical_results"], doc["questions_and_responses"])
    except FileNotFoundError:
        saved = None
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        print("Saved sharing choices could not be read.", file=sys.stderr)
        saved = None

    explicit = numbers is not None or text is not None
    prompt = review or (saved is None and not explicit)
    if prompt and not _has_terminal_input():
        raise SharingChoiceRequired("A sharing choice is required for this receiver before evaluation can start.")
    destination = endpoint or f"http://127.0.0.1:{port}"
    print(f"Sharing preferences for {destination}", flush=True)
    if benchmark_name:
        print(f"Dataset: {benchmark_name}", flush=True)
    print("Evaluation traces are saved locally in the run folder for every sharing choice.", flush=True)
    if prompt:
        try:
            metrics = _ask_yes_no("Share numerical metrics (score, latency, cost and token counts including available breakdowns) "
                                  "to display the frontier in the Explorer?", saved.numerical_results if saved else None)
            private = _ask_yes_no("Privately share original questions, model inputs and outputs, workflow records, "
                                  "final answers and failure details?", saved.questions_and_responses if saved else None)
        except (EOFError, OSError):
            raise SharingChoiceRequired("Sharing choices were incomplete. Evaluation did not start.") from None
        saved = SharingOptions(metrics, private)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            save_json(path, {"numerical_results": metrics, "questions_and_responses": private})
        except OSError:
            print("Could not save sharing preferences. These choices apply to this run only.", file=sys.stderr)
        # A review records a new decision, even if a wrapper supplied older flags.
        return saved

    defaults = SharingOptions() if (confirmed and explicit) or saved is None else saved
    return SharingOptions(defaults.numerical_results if numbers is None else numbers,
                          defaults.questions_and_responses if text is None else text)
