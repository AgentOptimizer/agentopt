"""Inject the public (numeric-only) feed URL into the Explorer during a site build."""
import os
from html import escape
from urllib.parse import urlsplit


def on_page_markdown(markdown, page, **kwargs):
    url = os.environ.get("AGENTOPT_EXPLORER_FEED_URL", "")
    if page.file.src_uri != "benchmark-results/frontiers.md" or not url:
        return markdown
    parts = urlsplit(url)
    local = parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")
    if (not (parts.scheme == "https" or local) or not parts.hostname or parts.username is not None
            or parts.password is not None or parts.query or parts.fragment):
        raise ValueError("Expected a public HTTPS Explorer feed URL or a loopback test address")
    return markdown.replace('id="fr-app"', f'id="fr-app" data-runs-src="{escape(url, quote=True)}"')
