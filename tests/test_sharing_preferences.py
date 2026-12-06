import sys

from agentopt import SharingOptions
from agentopt.sharing_preferences import choose_sharing


def test_remember_decline_review_and_honor_per_run_limits(tmp_path, monkeypatch):
    monkeypatch.setattr("agentopt.sharing_preferences.Path.home", lambda: tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    answers = iter(["?", "0", "2", "1,2", "1"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert choose_sharing(port=8765) == SharingOptions(False, False)
    assert choose_sharing(port=8765) == SharingOptions(False, False)
    assert choose_sharing(port=8765, review=True) == SharingOptions(False, True)
    assert choose_sharing(port=8765, text=False) == SharingOptions(False, False)
    assert choose_sharing(port=8765) == SharingOptions(False, True)
    # On review the flag is a hard limit. Typing both must prompt again.
    assert choose_sharing(port=8765, review=True, text=False) == SharingOptions(True, False)
    assert choose_sharing(port=8765) == SharingOptions(True, False)


def test_headless_eof_and_destinations(tmp_path, monkeypatch):
    monkeypatch.setattr("agentopt.sharing_preferences.Path.home", lambda: tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert choose_sharing() == SharingOptions()
    def eof(_):
        raise EOFError
    monkeypatch.setattr("builtins.input", eof)
    assert choose_sharing(port=8765) == SharingOptions(False, False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert choose_sharing(port=8765) == SharingOptions()
    assert choose_sharing(port=8765, confirmed=True, text=False) == SharingOptions(True, False)
    assert choose_sharing(port=8765) == SharingOptions()
    assert choose_sharing() == SharingOptions()


def test_https_receivers_do_not_inherit_other_destinations(tmp_path, monkeypatch):
    monkeypatch.setattr("agentopt.sharing_preferences.Path.home", lambda: tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert choose_sharing(port=8765) == SharingOptions()
    url = "https://team.example/v1/submissions"
    monkeypatch.setattr("builtins.input", lambda _: "1")
    assert choose_sharing(endpoint=url) == SharingOptions(True, False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert choose_sharing(endpoint=url) == SharingOptions(True, False)
    assert choose_sharing(endpoint=url + "/other") == SharingOptions()
    assert choose_sharing(endpoint=url + "/other", text=False) == SharingOptions(True, False)
