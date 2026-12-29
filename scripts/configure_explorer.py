"""Inject the public (numeric-only) feed URL into the Explorer during a site build."""
import os
from html import escape
from urllib.parse import urlsplit


def explorer_feed(config):
    return getattr(config, "extra", {}).get("ao_feed", os.environ.get("AGENTOPT_EXPLORER_FEED_URL", ""))


def on_page_markdown(markdown, page, config=None, **kwargs):
    url = explorer_feed(config)
    if page.file.src_uri != "benchmark-results/frontiers.md" or not url:
        return markdown
    parts = urlsplit(url)
    local = parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")
    if (not (parts.scheme == "https" or local) or not parts.hostname or parts.username is not None
            or parts.password is not None or parts.query or parts.fragment):
        raise ValueError("Expected a public HTTPS Explorer feed URL or a loopback test address")
    return markdown.replace('id="fr-app"', f'id="fr-app" data-runs-src="{escape(url, quote=True)}"')


def on_files(files, config, **kwargs):
    config.extra["ao_urls"] = {f.src_uri: f.url for f in files if f.is_documentation_page()}


def on_page_content(html, page, config, **kwargs):
    if page.file.src_uri == "getting-started/index.md" and not config.use_directory_urls:
        html = html.replace('href="../benchmark-results/frontiers/"', 'href="../benchmark-results/frontiers.html"')
        return html.replace('href="../data-sharing/"', 'href="../data-sharing.html"')
    if page.file.src_uri == "index.md":
        html = html.replace('href="blog/"', f'href="{escape(config.extra["blog_url"], quote=True)}"')
        if not config.use_directory_urls:
            html = html.replace('href="getting-started/"', 'href="getting-started/index.html"')
            html = html.replace('href="benchmark-results/frontiers/"', 'href="benchmark-results/frontiers.html"')
        return html
    if page.file.src_uri != "benchmark-results/frontiers.md":
        return html
    # serve-submissions overlays the bundled benchmarks at data.json on each
    # request. Only embed a snapshot for file previews or a separate live feed.
    if config.use_directory_urls and not explorer_feed(config):
        return html
    import json
    from pathlib import Path
    data = json.loads((Path(config.docs_dir) / "assets/frontiers/data.json").read_text(encoding="utf-8"))
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    return html + '<script type="application/json" id="ao-measurements">' + payload + '</script>'


def on_post_build(config, **kwargs):
    """Keep local file previews navigable without a web server or external worker."""
    if config.use_directory_urls:
        return
    from pathlib import Path
    import re
    root = Path(config.site_dir)
    for page in root.rglob("*.html"):
        doc = page.read_text(encoding="utf-8")
        relative = os.path.relpath(root / "javascripts/vendor/iframe-worker/shim.js", page.parent)
        doc = doc.replace("https://unpkg.com/iframe-worker/shim", Path(relative).as_posix())
        if page == root / "demo.html":
            doc = doc.replace("../assets/video/", "assets/video/")
        if 'http-equiv="refresh"' in doc:
            def local_redirect(match):
                link = match.group(1)
                if (page.parent / (link + ".html")).is_file():
                    return link + ".html"
                return match.group(0)
            doc = re.sub(r'(\.\./[^"]+?)/(?=")', local_redirect, doc)
        page.write_text(doc, encoding="utf-8")
