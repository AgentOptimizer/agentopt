"""Opt-in DOM regressions: install Playwright and set AGENTOPT_TEST_BROWSER=1."""
import json
import os
from pathlib import Path

import pytest


@pytest.mark.skipif(os.environ.get("AGENTOPT_TEST_BROWSER") != "1", reason="requires Playwright and Chromium")
def test_run_links_and_nearby_point_selection():
    from playwright.sync_api import sync_playwright

    root = Path(__file__).resolve().parents[1] / "docs"
    benchmark = {"id": "demo", "name": "Demo", "group": "Benchmarks", "questions": 1, "metric": "Quality",
                 "latency": False, "roles": ["solver"], "models": ["first", "neighbor", "last"],
                 "configs": [["1", [0], .5, 1], ["2", [1], .495, 1.001], ["3", [2], .9, 5]],
                 "frontier": [0, 2]}
    data = {"benchmarks": [benchmark]}
    origin = "http://explorer.test"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.environ.get("AGENTOPT_BROWSER_CHANNEL") or None)
        try:
            page = browser.new_page(viewport={"width": 1250, "height": 950})
            page.route(origin + "/page", lambda r: r.fulfill(content_type="text/html",
                       body='<div id="fr-app" data-src="/data"></div><script src="/app.js"></script>'))
            page.route(origin + "/app.js", lambda r: r.fulfill(content_type="application/javascript",
                       path=root / "javascripts/frontiers.js"))
            page.route(origin + "/data", lambda r: r.fulfill(content_type="application/json", body=json.dumps(data)))
            page.goto(origin + "/page#run-missing")
            notice = page.get_by_role("status")
            notice.wait_for()
            assert "unavailable" in notice.inner_text()
            assert page.locator("#plot").is_hidden()
            page.locator("#rail button").click()
            assert notice.is_hidden()
            chart = page.locator("#plot svg.chart")
            chart.wait_for()
            chart.scroll_into_view_if_needed()
            # Center of the only dominated marker in the SVG path, in browser pixels.
            xy = chart.evaluate("""svg => {
                const d = svg.querySelector('.dots').getAttribute('d');
                const [,x,y] = /M([-.0-9]+) ([-.0-9]+)h0/.exec(d);
                const p = new DOMPoint(+x, +y).matrixTransform(svg.getScreenCTM());
                return [p.x,p.y];
            }""")
            page.mouse.click(*xy)
            assert page.locator("#sel dd").inner_text() == "neighbor"
            data["submitted_runs_unavailable"] = True
            page.reload()
            notice.wait_for()
            assert "could not be loaded" in notice.inner_text()
            assert page.locator("#plot svg.chart").is_visible()
        finally:
            browser.close()
