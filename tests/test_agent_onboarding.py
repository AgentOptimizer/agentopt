"""Offline checks for the one-prompt onboarding bundle."""
import gzip
import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.publish_agent_guides import on_config, on_post_build, verify_site
from scripts.configure_explorer import on_page_content, on_page_markdown


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".codex" / "skills" / "agentopt"


@pytest.mark.parametrize("directory_urls, feed, embedded", [
    (True, "", False),  # The local submission server overlays data.json on refresh.
    (True, "http://127.0.0.1:8040/runs", True),
    (False, "", True),  # A file:// preview cannot fetch data.json.
])
def test_explorer_data_source(monkeypatch, directory_urls, feed, embedded):
    monkeypatch.setenv("AGENTOPT_EXPLORER_FEED_URL", feed)
    page = SimpleNamespace(file=SimpleNamespace(src_uri="benchmark-results/frontiers.md"))
    config = SimpleNamespace(docs_dir=ROOT / "docs", use_directory_urls=directory_urls)
    source = (ROOT / "docs" / page.file.src_uri).read_text(encoding="utf-8")
    html = on_page_content(on_page_markdown(source, page), page, config)
    assert 'data-src="../../assets/frontiers/data.json"' in html
    assert ('id="ao-measurements"' in html) == embedded
    assert ('data-runs-src=' in html) == bool(feed)


def test_sharing_link_in_setup_works_in_both_builds():
    page = SimpleNamespace(file=SimpleNamespace(src_uri="getting-started/index.md"))
    source = (ROOT / "docs" / page.file.src_uri).read_text(encoding="utf-8")
    for directory_urls, target in [(True, "../data-sharing/"), (False, "../data-sharing.html")]:
        html = on_page_content(source, page, SimpleNamespace(use_directory_urls=directory_urls))
        assert f'href="{target}">See all fields</a>' in html


def test_build_includes_raw_agent_guides(tmp_path):
    config = SimpleNamespace(config_file_path=ROOT / "mkdocs.yml", site_dir=tmp_path)
    on_post_build(config)
    for name in ("start.md", "SKILL.md", "references/selection.md", "scripts/inspect_project.py",
                 "scripts/check_result.py"):
        assert (tmp_path / name).read_bytes() == (SKILL / name).read_bytes()


@pytest.mark.parametrize("site", ["pilot", "production"])
def test_public_result_check_is_read_only_and_receiver_specific(tmp_path, monkeypatch, site):
    import httpx

    monkeypatch.setenv("AGENTOPT_SITE", site)
    monkeypatch.delenv("AGENTOPT_EXPLORER_FEED_URL", raising=False)
    config = SimpleNamespace(config_file_path=ROOT / "mkdocs.yml", site_dir=tmp_path, extra={})
    on_config(config)
    host = "agentopt-submissions-test" if site == "pilot" else "agentopt-submissions"
    expected = f"https://{host}.agentopt-lab.workers.dev/v1/explorer/runs"
    assert config.extra["ao_feed"] == expected
    for path, html in (
        ("getting-started", config.site_url + "start.md"),
        ("benchmark-results/frontiers", f'data-runs-src="{expected}"'),
    ):
        (tmp_path / path).mkdir(parents=True)
        (tmp_path / path / "index.html").write_text(html, encoding="utf8")
    on_post_build(config)
    helper = tmp_path / "scripts/check_result.py"
    for name in ("SKILL.md", "scripts/check_result.py"):
        assert "--site" not in (tmp_path / name).read_text(encoding="utf8")
    check = runpy.run_path(str(helper))["check_result"]
    sid = "12345678-1111-4222-8333-123456789abc"
    replies = [
        (403, {}), (200, {"submitted_runs_unavailable": True, "benchmarks": []}),
        (200, {"benchmarks": [{"id": "run-" + sid + "0"}]}),
        (200, {"benchmarks": [{"id": "run-" + sid}]}),
    ]

    def get(url, **options):
        assert url == expected and not options["follow_redirects"]
        status, body = replies.pop(0)
        return httpx.Response(status, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    with pytest.raises(ValueError):
        check("bad-id")
    for status in ["unverified", "unverified", "pending", "visible"]:
        result = check(sid)
        assert result["status"] == status
        assert result["url"].endswith("benchmark-results/frontiers/#run-" + sid)
        assert ("agentopt-explorer-pilot." in result["url"]) == (site == "pilot")
    assert not replies


@pytest.mark.parametrize("site,wrong_host", [
    ("production", "agentopt-submissions-test.agentopt-lab.workers.dev"),
    ("pilot", "agentopt-submissions.agentopt-lab.workers.dev"),
])
def test_mixed_receiver_fails_before_build(monkeypatch, site, wrong_host):
    monkeypatch.setenv("AGENTOPT_SITE", site)
    monkeypatch.setenv("AGENTOPT_EXPLORER_FEED_URL", f"https://{wrong_host}/v1/explorer/runs")
    with pytest.raises(ValueError, match="feed does not match"):
        on_config(SimpleNamespace(extra={}))


@pytest.mark.parametrize("path", ["SKILL.md", "scripts/check_result.py", "search/search_index.json", "sitemap.xml.gz"])
def test_production_rejects_test_addresses_in_build_output(tmp_path, path):
    data = b"https://agentopt-explorer-pilot.agentopt-lab.workers.dev/"
    target = tmp_path / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(gzip.compress(data) if path.endswith(".gz") else data)
    with pytest.raises(ValueError, match="Cross-environment"):
        verify_site(tmp_path, pilot=False)


def test_inventory_is_read_only_and_omits_content(tmp_path):
    app = tmp_path / "workflow.py"
    app.write_text(
        "raise RuntimeError('must not import')\n"
        "client.responses.create(model='private-model', input='private-text')\n",
        encoding="utf8",
    )
    (tmp_path / "eval.jsonl").write_text(
        '{"input":"private-input","expected":"private-answer"}\n{}\n', encoding="utf8"
    )
    (tmp_path / "test_bad.jsonl").write_text("{", encoding="utf8")
    (tmp_path / ".env").write_text("private-secret", encoding="utf8")
    ignored = tmp_path / ".venv"
    ignored.mkdir()
    (ignored / "app.py").write_text("run(model='not-part-of-project')", encoding="utf8")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    data = subprocess.check_output(
        [sys.executable, "-I", "-B", str(SKILL / "scripts/inspect_project.py"), "."],
        cwd=tmp_path, text=True,
    )
    assert "private-" not in data
    result = json.loads(data)
    assert result["model_call_hints"] == [{"file": "workflow.py", "line": 2, "argument": "model"}]
    assert result["dataset_hints"] == [{"file": "eval.jsonl", "rows": 2, "input_expected_pairs": 1}]
    assert result["skipped"] == 1
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("has_data", [False, True])
@pytest.mark.parametrize("has_scorer", [False, True])
def test_inventory_detects_components_independently(tmp_path, has_data, has_scorer):
    source = "raise RuntimeError('must not import')\n"
    if has_scorer:
        source += "def eval_fn(expected, output): return float(expected == output)\n"
    (tmp_path / "workflow.py").write_text(source, encoding="utf8")
    if has_data:
        (tmp_path / "benchmark.jsonl").write_text(
            '{"input":"private-text","expected":"private-answer"}\n', encoding="utf8"
        )
    report = subprocess.check_output(
        [sys.executable, "-I", "-B", str(SKILL / "scripts/inspect_project.py"), "."],
        cwd=tmp_path, text=True,
    )
    assert "private-" not in report
    hints = json.loads(report)
    assert bool(hints["dataset_hints"]) == has_data
    assert hints["scorer_hints"] == (
        [{"file": "workflow.py", "line": 2, "function": "eval_fn"}] if has_scorer else []
    )
    assert not hints["skipped"] and not hints["truncated"]


def test_published_sharing_workflow_uses_the_export():
    guide = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    docs = ROOT / "docs"
    setup = (docs / "getting-started/index.md").read_text(encoding="utf-8")
    sharing = (docs / "data-sharing.md").read_text(encoding="utf-8")
    results = (docs / "api/results.md").read_text(encoding="utf-8")
    for page in (guide, setup, sharing, results):
        assert "upload-status" not in page and "explorer_url" not in page
    assert "agentopt-py==0.2.0" in guide and "agentopt-py==0.2.0" in setup
    for page in (guide, sharing):
        assert "submission_id" in page and "#run-" in page
