"""Publish one site's guides and validate the final MkDocs output before deploy."""
import gzip
import os
from pathlib import Path
from shutil import copyfile


PRODUCTION_SITE = "https://agentoptimizer.github.io/agentopt/"
PRODUCTION_HOST = "agentopt-submissions.agentopt-lab.workers.dev"
PILOT_SITE = "https://agentopt-explorer-pilot.agentopt-lab.workers.dev/"
PILOT_HOST = "agentopt-submissions-test.agentopt-lab.workers.dev"
PILOT_UPLOAD = f"https://{PILOT_HOST}/v1/submissions"

GUIDES = ("start.md", "SKILL.md", "scripts/inspect_project.py", "scripts/check_result.py",
          "references/selection.md")


def on_config(config, **kwargs):
    # Local and offline previews may supply their own feed. Deployed builds
    # pin all addresses together and reject ambient settings from another site.
    target = os.environ.get("AGENTOPT_SITE", "preview")
    if target not in ("production", "pilot", "preview"):
        raise ValueError("Unknown AGENTOPT_SITE")
    feed = os.environ.get("AGENTOPT_EXPLORER_FEED_URL", "")
    if target == "preview":
        if PILOT_HOST in feed:
            raise ValueError("Use AGENTOPT_SITE=pilot for the test receiver")
        return
    pilot = target == "pilot"
    expected = f"https://{PILOT_HOST if pilot else PRODUCTION_HOST}/v1/explorer/runs"
    if feed and feed != expected:
        raise ValueError(f"Explorer feed does not match {target}")
    config.site_url = PILOT_SITE if pilot else PRODUCTION_SITE
    config.extra["ao_feed"] = expected
    config.extra["ao_pilot"] = pilot


def pilot_guide(name, text):
    text = text.replace(PRODUCTION_SITE, PILOT_SITE).replace(PRODUCTION_HOST, PILOT_HOST)
    if name.endswith(".py"):
        return text
    notice = (
        f"**Isolated test site.** Use only synthetic inputs and the approved test receiver "
        f"`{PILOT_UPLOAD}`. Use a fresh test home with an empty upload queue. "
        "For approved uploads set `AGENTOPT_SUBMISSION_URL` for this process only and pass this exact "
        "URL as `submission_url` or `--submission-url`. Verify the effective URL before starting. "
        "Stop on a mismatch. Never use the package default or change persistent settings.\n\n"
    )
    # Preserve the SKILL front matter and the document title.
    title = next(line for line in text.splitlines() if line.startswith("# "))
    return text.replace(title + "\n", title + "\n\n" + notice, 1)


def pilot_html(html):
    return html.replace(PRODUCTION_SITE, PILOT_SITE).replace(
        "Use this AgentOpt guide", "Use only the test receiver for approved uploads and follow this test guide"
    )


def on_page_content(html, page, config, **kwargs):
    # Change the prompt before the search plugin indexes the page.
    if not config.extra.get("ao_pilot"):
        return html
    if page.file.src_uri in ("getting-started/index.md", "data-sharing.md", "submission-format.md"):
        warning = (f"<p><strong>Test site.</strong> Use synthetic data only. In an isolated test home, "
                   f"set <code>AGENTOPT_SUBMISSION_URL={PILOT_UPLOAD}</code> before sharing. "
                   "The package otherwise defaults to production.</p>")
        html = html.replace("</h1>", "</h1>" + warning, 1)
    return pilot_html(html)


def prepare_pilot(root):
    # Raw HTML redirects and the prompt snippet are also copied as static files.
    for path in root.rglob("*.html"):
        html = path.read_text(encoding="utf-8")
        updated = pilot_html(html)
        if updated != html:
            path.write_text(updated, encoding="utf-8")
    (root / "_headers").write_text(
        "/*\n  X-Robots-Tag: noindex, nofollow\n  Cache-Control: no-cache\n", encoding="utf-8"
    )


def verify_site(root, pilot):
    site, host = (PILOT_SITE, PILOT_HOST) if pilot else (PRODUCTION_SITE, PRODUCTION_HOST)
    forbidden = (PRODUCTION_HOST, "agentoptimizer.github.io/agentopt") if pilot else (
        "agentopt-explorer-pilot", "agentopt-submissions-test"
    )
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        data = data.lower()
        if any(value.encode() in data for value in forbidden):
            raise ValueError(f"Cross-environment address in {path.relative_to(root)}")

    feed = f"https://{host}/v1/explorer/runs"
    required = {
        "getting-started/index.html": (site + "start.md",),
        "benchmark-results/frontiers/index.html": (f'data-runs-src="{feed}"',),
        "SKILL.md": (f"https://{host}/v1/submissions", "check_result.py"),
        "scripts/check_result.py": (site, feed),
    }
    if pilot:
        required["start.md"] = (PILOT_UPLOAD,)
    for name, values in required.items():
        text = (root / name).read_text(encoding="utf-8")
        if not all(value in text for value in values):
            raise ValueError(f"Missing expected site address or guide in {name}")


def on_post_build(config, **kwargs):
    source = Path(config.config_file_path).parent / ".codex/skills/agentopt"
    root = Path(config.site_dir)
    extra = getattr(config, "extra", {})
    pilot = extra.get("ao_pilot", False)
    for name in GUIDES:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if pilot:
            text = pilot_guide(name, (source / name).read_text(encoding="utf-8"))
            target.write_text(text, encoding="utf-8")
        else:
            copyfile(source / name, target)
    if pilot:
        prepare_pilot(root)
    if "ao_feed" in extra:
        verify_site(root, pilot)
