import argparse
import subprocess
import sys

import pytest

from agentopt import SharingChoiceRequired, SharingOptions
from agentopt.sharing_preferences import _preference_path, add_sharing_arguments, choose_sharing, cli_sharing


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)


def test_interactive_choices_review_and_run_overrides(monkeypatch):
    monkeypatch.setenv("CI", "1")  # A readable terminal still accepts input.
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: True)
    prompts = []
    answers = iter(["", "?", "y", " ", "n"])

    def answer(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", answer)
    assert choose_sharing(port=8765) == SharingOptions(True, False)
    assert prompts[0] == prompts[1] == prompts[2] != prompts[3] == prompts[4]
    assert all("[y/n]" in prompt for prompt in prompts)
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: False)
    assert choose_sharing(port=8765) == SharingOptions(True, False)
    assert choose_sharing(port=8765, confirmed=True, text=True) == SharingOptions(False, True)
    assert choose_sharing(port=8765) == SharingOptions(True, False)
    with pytest.raises(SharingChoiceRequired):
        choose_sharing(port=8766)
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: True)
    answers = iter(["n", "y"])
    assert choose_sharing(port=8765, review=True) == SharingOptions(False, True)
    assert choose_sharing(port=8765) == SharingOptions(False, True)


@pytest.mark.parametrize("flag", ["--share-text", "--share-numerical-results"])
def test_interactive_review_decline_overrides_category_flags(monkeypatch, flag):
    parser = argparse.ArgumentParser()
    add_sharing_arguments(parser)
    args = parser.parse_args(["--review-sharing", flag])
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert cli_sharing(args, parser, port=8765) == SharingOptions(False, False)
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: False)
    assert choose_sharing(port=8765) == SharingOptions(False, False)


def test_eof_does_not_save_partial_consent(monkeypatch):
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: True)

    def eof(prompt):
        if "numerical" in prompt:
            return "y"
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    with pytest.raises(SharingChoiceRequired, match="incomplete"):
        choose_sharing(port=8765)
    assert not _preference_path(8765, None).exists()


@pytest.mark.parametrize("contents", ['{"numerical_results":false,', '{}',
                                      '{"numerical_results":true,"questions_and_responses":false,"questions_and_responses":true}',
                                      '{"numerical_results":true,"questions_and_responses":1}', None])
def test_invalid_or_unreadable_preference_is_not_consent(monkeypatch, contents):
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: False)
    url = "https://receiver.example/v1/submissions"
    path = _preference_path(None, url)
    path.parent.mkdir(parents=True)
    if contents is None:
        path.mkdir()  # Reading a directory as a file raises OSError.
    else:
        path.write_text(contents, encoding="utf-8")
    with pytest.raises(SharingChoiceRequired):
        choose_sharing(endpoint=url, confirmed=True)
    assert choose_sharing(endpoint=url, confirmed=True, numbers=True) == SharingOptions(True, False)
    if contents is None:
        assert path.is_dir()
    else:
        assert path.read_text(encoding="utf-8") == contents

@pytest.mark.parametrize("stdin", [subprocess.DEVNULL, subprocess.PIPE], ids=["null-device", "pipe"])
def test_redirected_process_input_is_not_a_terminal(stdin):
    result = subprocess.run([sys.executable, "-c", "from agentopt.sharing_preferences import _has_terminal_input; "
                            "print(_has_terminal_input())"], stdin=stdin, capture_output=True, text=True,
                            check=True, timeout=30)
    assert result.stdout.strip() == "False"


def test_saved_https_consent_is_scoped_to_the_full_receiver_url(monkeypatch):
    receiver = "https://example.invalid/v1/submissions"
    answers = iter(["y", "n"])
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert choose_sharing(endpoint=receiver) == SharingOptions(True, False)
    monkeypatch.setattr("agentopt.sharing_preferences._has_terminal_input", lambda: False)
    assert choose_sharing(endpoint=receiver) == SharingOptions(True, False)
    with pytest.raises(SharingChoiceRequired):
        choose_sharing(endpoint=receiver + "/other")
