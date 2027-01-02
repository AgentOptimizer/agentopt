"""Opt-in DOM regressions: install Playwright and set AGENTOPT_TEST_BROWSER=1."""
import json
import os
from pathlib import Path

import pytest


@pytest.mark.skipif(os.environ.get("AGENTOPT_TEST_BROWSER") != "1", reason="requires Playwright and Chromium")
def test_coincident_assignments_can_be_selected_without_merging_nearby_points():
    from playwright.sync_api import sync_playwright

    docs = Path(__file__).resolve().parents[1] / "docs"
    benchmark = dict(id="ties", name="Ties", group="Benchmarks", roles=["model"], questions=3,
                     models=["A", "B", "C", "D"], metric="Quality", latency=True, frontier=[0, 2, 3],
                     configs=[["1", [0], .6, 1, 3], ["2", [1], .6, 1, 2],
                              ["3", [2], .60001, 1.00001, 1], ["4", [3], .9, 3, 4]])
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.environ.get("AGENTOPT_BROWSER_CHANNEL") or None)
        try:
            p = browser.new_page()
            p.set_default_timeout(5000)
            p.set_content('<div id="fr-app"></div><script id="ao-measurements" type="application/json">'
                          + json.dumps({"benchmarks": [benchmark]}) + '</script>')
            p.add_style_tag(path=docs / "stylesheets/frontiers.css")
            p.add_script_tag(path=docs / "javascripts/vendor/delaunator/delaunator.js")
            p.add_script_tag(path=docs / "javascripts/frontiers.js")
            svg = p.locator("#plot svg.chart").first
            p.locator(".fi").first.click()
            choices = p.locator(".point-choices select")
            assert choices.locator("option").count() == 2
            choices.select_option("1")
            assert p.locator("#sel dd").inner_text() == "B"
            assert "Tied" in p.locator("#sel .chip").inner_text()
            svg.locator(".fp").first.click(position={"x": 3, "y": 7}, force=True)
            assert p.locator("#sel dd").inner_text() == "A"
            p.locator('[data-mode="3d"]').click()
            assert choices.count() == 0
            svg.locator(".fp").first.click(position={"x": 3, "y": 7}, force=True)
            assert choices.locator("option").count() == 2
            p.locator('[data-mode="2d"]').click()
            p.locator(".fi").last.click()
            assert choices.count() == 0
        finally:
            browser.close()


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
                       body='<meta charset="utf-8"><div id="fr-app" data-src="/data"></div><script src="/app.js"></script>'))
            page.add_init_script(path=root / "javascripts/vendor/delaunator/delaunator.js")
            page.route(origin + "/app.js", lambda r: r.fulfill(content_type="application/javascript",
                       path=root / "javascripts/frontiers.js"))
            page.route(origin + "/data", lambda r: r.fulfill(content_type="application/json", body=json.dumps(data)))
            page.goto(origin + "/page#run-missing")
            notice = page.get_by_role("status")
            notice.wait_for()
            assert "unavailable" in notice.inner_text()
            assert page.locator("#plot").is_hidden()
            picker = page.get_by_role("combobox", name="Benchmark")
            assert picker.is_visible()
            assert picker.input_value() == ""
            picker.select_option(label="Demo")
            assert notice.is_hidden()
            assert page.locator("#sel .kicker").inner_text() == "Selected configuration"
            assert not page.locator("#cost-cap, #time-cap, #rail, .ao-compare").count()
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
            def positions():
                return page.locator("#plot svg.chart").evaluate("""s => {
                    const line = s.querySelector('.dots').getAttribute('d');
                    const match = /M([-.0-9]+) ([-.0-9]+)h0/.exec(line);
                    const fp = s.querySelector('.fp');
                    return [[+match[1], +match[2]], [+fp.getAttribute('cx'), +fp.getAttribute('cy')]];
                }""")

            from math import dist
            near, front = positions()
            original_ticks = page.locator("#plot .tick").all_text_contents()
            reset = page.get_by_role("button", name="Reset zoom for this plot")
            assert reset.inner_text() == "↺"
            assert reset.get_attribute("title") == "Reset zoom for this plot"
            assert reset.is_disabled()
            # Convert the actual plot bounds into viewport pixels for native input.
            left, top, width, height = chart.evaluate("""s => {
                const r=s.querySelector('clipPath rect').getBBox();
                const point=(x,y)=>new DOMPoint(x,y).matrixTransform(s.getScreenCTM());
                const a=point(r.x,r.y), b=point(r.x+r.width,r.y+r.height);
                return [a.x,a.y,b.x-a.x,b.y-a.y];
            }""")
            page.mouse.move(left + width * .48, top + height * .42)
            page.mouse.down()
            page.mouse.move(left + width * .12, top + height * .88)
            assert page.locator(".zoom-box").is_visible()
            page.keyboard.press("Escape")
            page.mouse.up()
            assert reset.is_disabled() and positions() == [near, front]

            # Right to left; release beyond the plot edges to exercise clamping.
            page.mouse.move(left + width * .48, top + height * .42)
            page.mouse.down()
            page.mouse.move(left - 8, top + height + 8, steps=6)
            page.mouse.up()
            assert reset.is_enabled()
            zoomed, zoom_front = positions()
            assert dist(zoomed, zoom_front) > 1.5 * dist(near, front)
            assert page.locator("#plot .tick").all_text_contents() != original_ticks
            assert page.locator("#sel dd").inner_text() == "neighbor"
            coords = chart.evaluate("(s,xy)=>{let p=new DOMPoint(...xy).matrixTransform(s.getScreenCTM());return [p.x,p.y]}", zoomed)
            page.mouse.click(*coords)
            assert page.locator("#sel dd").inner_text() == "neighbor"
            assert chart.evaluate("""s => s.dispatchEvent(new WheelEvent('wheel',
                {bubbles:true,cancelable:true,deltaY:120}))""")
            reset.click()
            assert positions() == [near, front]
            assert reset.is_disabled()
            assert page.locator("#sel dd").inner_text() == "neighbor"

            # Selecting an off-screen frontier row after nested zooms reveals its marker.
            for _ in range(2):
                page.mouse.move(left + width * .2, top + height * .2)
                page.mouse.down()
                page.mouse.move(left + width * .7, top + height * .7, steps=5)
                page.mouse.up()
            assert reset.is_enabled() and page.locator("#fl .fi").count() == 2
            page.locator("#fl .fi").last.click()
            assert page.locator("#sel dd").inner_text() == "last"
            assert page.locator("#fl .fi").last.get_attribute("aria-current") == "true"
            assert positions() == [near, front]
            assert reset.is_disabled()
            assert chart.evaluate("s => s.dispatchEvent(new MouseEvent('contextmenu', {button:2,cancelable:true}))")
            assert page.locator("#plot .tick").all_text_contents() == original_ticks
            # Three linked projections: keep in-range views and reveal off-screen rows.
            benchmark["latency"] = True
            for config, seconds in zip(benchmark["configs"], (1, 2, 3)):
                config.append(seconds)
            page.reload()
            page.locator("button[data-mode='3d']").click()
            panels = page.locator("#plot .pw")
            assert panels.count() == 3 and reset.count() == 3

            def zoom_around(panel, marker):
                svg = panel.locator("svg.chart")
                svg.scroll_into_view_if_needed()
                area = svg.evaluate("""(s, i) => {
                    const r = s.querySelector('clipPath rect').getBBox();
                    const c = s.querySelectorAll('.fp')[i];
                    const x = +c.getAttribute('cx'), y = +c.getAttribute('cy');
                    const screen = (x,y) => new DOMPoint(x,y).matrixTransform(s.getScreenCTM());
                    const a=screen(Math.max(r.x+1,x-35),Math.max(r.y+1,y-30));
                    const b=screen(Math.min(r.x+r.width-1,x+35),Math.min(r.y+r.height-1,y+30));
                    return [a.x,a.y,b.x,b.y];
                }""", marker)
                page.mouse.move(*area[:2])
                page.mouse.down()
                page.mouse.move(*area[2:], steps=5)
                page.mouse.up()
                assert panel.locator(".full-view").is_enabled()

            zoom_around(panels.nth(0), 0)
            zoom_around(panels.nth(1), 1)
            kept = panels.nth(1).locator(".tick").all_text_contents()
            panels.nth(0).locator(".full-view").click()
            assert panels.nth(1).locator(".full-view").is_enabled()
            zoom_around(panels.nth(0), 0)
            page.locator("#fl .fi").last.click()
            assert page.locator("#sel dd").inner_text() == "last"
            assert panels.nth(0).locator(".full-view").is_disabled()
            assert panels.nth(1).locator(".full-view").is_enabled()
            assert kept == panels.nth(1).locator(".tick").all_text_contents()
            for panel in panels.all():
                assert panel.locator("svg.chart").evaluate("""s => {
                    const r=s.querySelector('clipPath rect').getBBox();
                    const ring=s.querySelector('.sel-ring');
                    const x=+ring.getAttribute('cx'), y=+ring.getAttribute('cy');
                    return x>=r.x && x<=r.x+r.width && y>=r.y && y<=r.y+r.height;
                }""")
            data["submitted_runs_unavailable"] = True
            page.reload()
            notice.wait_for()
            assert "could not be loaded" in notice.inner_text()
            assert page.locator("#plot svg.chart").first.is_visible()
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("AGENTOPT_TEST_BROWSER") != "1", reason="requires Playwright and Chromium")
def test_hotpotqa_list_scrolls_to_clicked_point_in_both_directions():
    from playwright.sync_api import sync_playwright

    docs = Path(__file__).resolve().parents[1] / "docs"
    origin = "http://explorer.test"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.environ.get("AGENTOPT_BROWSER_CHANNEL") or None)
        try:
            page = browser.new_page(viewport={"width": 1450, "height": 1000})
            page.route(origin + "/page", lambda r: r.fulfill(content_type="text/html",
                       body='<meta charset="utf-8"><link rel="stylesheet" href="/style.css"><main style="position:relative; padding-top:400px"><div id="fr-app" data-src="/data"></div></main><script src="/app.js"></script>'))
            page.add_init_script(path=docs / "javascripts/vendor/delaunator/delaunator.js")
            page.route(origin + "/style.css", lambda r: r.fulfill(content_type="text/css", path=docs / "stylesheets/frontiers.css"))
            page.route(origin + "/app.js", lambda r: r.fulfill(content_type="application/javascript", path=docs / "javascripts/frontiers.js"))
            page.route(origin + "/data", lambda r: r.fulfill(content_type="application/json", path=docs / "assets/frontiers/data.json"))
            page.goto(origin + "/page#hotpotqa")
            chart = page.locator("#plot svg.chart").first
            current = page.locator(".fi[aria-current=true] .n")
            current.wait_for()
            assert current.inner_text() == "#15" and page.evaluate("window.scrollY") == 0
            # Let Chromium finish keyboard scrolling before sending the reverse command.
            page.evaluate("""() => {
                window.scrollFinished = false;
                document.addEventListener("scrollend", () => { window.scrollFinished = true; }, {once: true});
            }""")
            page.keyboard.press("ArrowDown")
            page.wait_for_function("window.scrollFinished && window.scrollY > 0")
            assert current.inner_text() == "#15"
            page.keyboard.press("Control+Home")
            page.wait_for_function("window.scrollY === 0")
            chart.scroll_into_view_if_needed()
            scrolls = []
            page_y = page.evaluate("window.scrollY")
            for rank in (3, 14, 2, 15):
                marker = chart.locator(".fp").nth(rank - 1)
                marker.click(force=True)
                row = page.locator(".fi[aria-current=true]")
                assert row.locator(".n").inner_text() == f"#{rank}"
                visible, scroll = row.evaluate("""el => {
                    const list = el.parentElement, row = el.getBoundingClientRect();
                    const top = list.querySelector('.fi-h').getBoundingClientRect().bottom;
                    const bottom = list.getBoundingClientRect().top + list.clientTop + list.clientHeight;
                    return [row.top >= top - 1 && row.bottom <= bottom + 1, list.scrollTop];
                }""")
                assert visible and page.evaluate("window.scrollY") == page_y
                scrolls.append(scroll)
            assert scrolls[0] < scrolls[1] and scrolls[2] < scrolls[1]

            def assert_label_visible():
                assert chart.evaluate("""s => {
                    const clip = s.querySelector('clipPath rect').getBBox();
                    const t = s.querySelector('.sel-label').getBBox();
                    return t.x >= clip.x + 1 && t.y >= clip.y + 1 &&
                           t.x + t.width <= clip.x + clip.width - 1 &&
                           t.y + t.height <= clip.y + clip.height - 1;
                }""")

            assert chart.locator(".sel-label").text_content() == "#15"
            assert_label_visible()
            x, y = chart.locator(".fp").last.evaluate("""e => {
                const p = new DOMPoint(+e.getAttribute('cx'), +e.getAttribute('cy')).matrixTransform(e.getScreenCTM());
                return [p.x, p.y];
            }""")
            page.mouse.move(x - 80, y - 2)
            page.mouse.down()
            page.mouse.move(x + 12, y + 65, steps=6)
            page.mouse.up()
            assert page.locator(".full-view").is_enabled()
            assert chart.locator(".sel-label").text_content() == "#15"
            assert_label_visible()

            page.locator("button[data-mode='3d']").click()
            orbit = page.locator(".orbit-chart")
            assert orbit.is_visible() and page.locator(".projections svg.chart").count() == 3
            for height in (720, 900):
                page.set_viewport_size({"width": 1450, "height": height})
                page.wait_for_function("""() => {
                    const plots = document.querySelector('.panels.p3').getBoundingClientRect();
                    return plots.top >= 0 && plots.bottom <= innerHeight &&
                        [...document.querySelectorAll('.projections .pw')].every(panel =>
                            Math.abs(panel.clientHeight - panel.querySelector('svg.chart').getBoundingClientRect().height) <= 1);
                }""")
            assert orbit.evaluate("""svg => {
                const verts = new Set([...svg.querySelectorAll('.orbit-point')].map(p => p.getAttribute('cx') + ',' + p.getAttribute('cy')));
                const faces = [...svg.querySelectorAll('.orbit-faces polygon')];
                return faces.length > 0 && faces.every(f => {
                    const pts = f.getAttribute('points').split(' ');
                    return pts.length === 3 && pts.every(v => verts.has(v));
                });
            }""")
            mark = orbit.locator(".orbit-point").first
            stem = orbit.locator(".orbit-stem")
            selected_x = stem.get_attribute("x1")
            assert stem.get_attribute("x2") == selected_x
            assert float(stem.get_attribute("y2")) > float(stem.get_attribute("y1"))
            initial_x = mark.get_attribute("cx")
            orbit.focus()
            page.keyboard.press("ArrowLeft")
            assert mark.get_attribute("cx") != initial_x
            rotated_x = stem.get_attribute("x1")
            assert rotated_x != selected_x and stem.get_attribute("x2") == rotated_x
            def hover_center(marker):
                box = marker.bounding_box()
                page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)

            hover_center(mark)
            assert stem.get_attribute("x1") == mark.get_attribute("cx")
            assert stem.get_attribute("y1") == mark.get_attribute("cy")
            orbit_tip = page.locator(".orbit .tip")
            assert orbit_tip.is_visible()
            details = orbit_tip.inner_text()
            assert "Evaluated on" in details and orbit_tip.locator("b").count() > 0
            projection = page.locator(".projections svg.chart").first
            hover_center(projection.locator(".hov-ring"))
            assert not orbit_tip.is_visible()
            assert page.locator(".projections .tip").first.inner_text() == details
            assert stem.get_attribute("x1") == mark.get_attribute("cx")
            page.mouse.move(0, 0)
            assert stem.get_attribute("x1") == rotated_x
            page.keyboard.press("Home")
            assert mark.get_attribute("cx") == initial_x
            page.locator("button[data-sort='quality']").click()
            rows = page.locator("#fl .fi")
            rows.nth(1).click()
            for key in ("ArrowDown", "ArrowUp", "ArrowLeft", "ArrowRight"):
                page.keyboard.press(key)
                assert page.locator("#plot .sel-label").all_text_contents() == ["#2"] * 3
            page.keyboard.press("Tab")
            page.keyboard.press("Enter")
            assert page.locator("#plot .sel-label").all_text_contents() == ["#3"] * 3
            chart.first.focus()
            page.keyboard.press("ArrowDown")
            assert chart.first.evaluate("s => getComputedStyle(s).outlineStyle") == "none"
            assert page.locator("#plot .sel-label").all_text_contents() == ["#3"] * 3
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("AGENTOPT_TEST_BROWSER") != "1", reason="requires Playwright and Chromium")
def test_small_metrics_and_narrow_three_objective_plots():
    from playwright.sync_api import sync_playwright

    docs = Path(__file__).resolve().parents[1] / "docs"
    data = {"benchmarks": [{
        "id": "precision", "name": "Precision", "group": "Submitted runs", "questions": 100,
        "metric": "Quality", "latency": True, "roles": ["solver"], "models": ["zero", "small", "tied"],
        "configs": [["a", [0], 0, 0, 0, 4], ["b", [1], .0002, .0001, .01, 8], ["c", [2], .0002, .0001, .01, 8]],
        "frontier": [0, 1, 2],
    }]}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.environ.get("AGENTOPT_BROWSER_CHANNEL") or None)
        try:
            page = browser.new_page(viewport={"width": 320, "height": 900})
            page.route("http://explorer.test/page", lambda route: route.fulfill(content_type="text/html",
                       body='<meta charset="utf-8"><main style="padding:0 16px"><div id="fr-app" data-src="/data"></div></main>'))
            page.route("http://explorer.test/data", lambda route: route.fulfill(json=data))
            page.goto("http://explorer.test/page#precision")
            page.add_style_tag(path=docs / "stylesheets/frontiers.css")
            page.evaluate("""() => {
                const input = document.createElement('input');
                input.value = 'abc'; document.body.prepend(input); input.focus(); input.setSelectionRange(2,2);
            }""")
            page.add_script_tag(path=docs / "javascripts/vendor/delaunator/delaunator.js")
            page.add_script_tag(path=docs / "javascripts/frontiers.js")
            page.locator("#fl .fi").first.wait_for()
            assert "100 questions in this dataset" in page.locator("#bmeta").inner_text()
            zero = page.locator("#plot .fp").first
            assert zero.evaluate("""p => {
                const rect = p.ownerSVGElement.querySelector('clipPath rect');
                return p.cy.baseVal.value + p.r.baseVal.value <
                       rect.y.baseVal.value + rect.height.baseVal.value;
            }""")
            zero.scroll_into_view_if_needed()
            x, y = zero.evaluate("""p => {
                const point = new DOMPoint(p.cx.baseVal.value, p.cy.baseVal.value).matrixTransform(p.getScreenCTM());
                return [point.x, point.y];
            }""")
            page.mouse.move(x + 1, y + 3)
            assert "Evaluated on 4 of 100 questions." in page.locator("#plot .tip").inner_text()
            selected = page.locator(".fi[aria-current=true]").get_attribute("data-i")
            page.keyboard.press("ArrowLeft")
            assert page.evaluate("document.activeElement.tagName === 'INPUT' && document.activeElement.selectionStart === 1")
            assert page.locator(".fi[aria-current=true]").get_attribute("data-i") == selected
            page.locator("button[data-mode='3d']").click()
            for width in (320, 768, 375, 320):
                page.set_viewport_size({"width": width, "height": 900})
                page.wait_for_function("""() => {
                  const plot = document.querySelector('#plot');
                  // Wait for ResizeObserver to redraw, not just for CSS to shrink the previous SVG.
                  return plot.scrollWidth <= plot.clientWidth && [...plot.querySelectorAll('.pw')].every(
                    panel => {
                      const svg = panel.querySelector('svg.chart');
                      return Math.abs(svg.viewBox.baseVal.width - panel.clientWidth) <= 1 &&
                             svg.getBoundingClientRect().width <= panel.clientWidth + 1;
                    });
                }""", timeout=3000)
                assert page.locator(".projections .pw").evaluate_all("""panels =>
                    panels.length === 3 && panels.every(panel => {
                        const svg = panel.querySelector('svg.chart');
                        const rect = svg.querySelector('clipPath rect');
                        const right = new DOMPoint(rect.x.baseVal.value + rect.width.baseVal.value, 0)
                            .matrixTransform(svg.getScreenCTM()).x;
                        return right + 5 <= panel.querySelector('.full-view').getBoundingClientRect().left;
                    })""")
            for index, model in enumerate(("zero", "small", "tied")):
                page.locator("#fl .fi").nth(index).click()
                assert page.locator("#sel dd").inner_text() == model
                values = page.locator("#sel .stat .n").all_text_contents()
                assert values == (["0.000", "$0.000", "0.0 s"] if index == 0
                                  else ["0.0002", "$0.0001", "0.01 s"])
        finally:
            browser.close()


@pytest.mark.parametrize("link", ["#hotpotqa", "#run-pending", "#run-12345678-1111-4222-8333-123456789abc"])
def test_slow_feed_keeps_paper_usable_and_resolves_submission_link(link):
    if os.environ.get("AGENTOPT_TEST_BROWSER") != "1":
        pytest.skip("requires Playwright and Chromium")
    from playwright.sync_api import sync_playwright

    docs = Path(__file__).resolve().parents[1] / "docs"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.environ.get("AGENTOPT_BROWSER_CHANNEL") or None)
        try:
            page = browser.new_page()
            page.route("http://explorer.test/page", lambda r: r.fulfill(content_type="text/html",
                       body='<meta charset="utf-8"><div id="fr-app" data-src="/paper" data-runs-src="/runs"></div>'))
            page.route("http://explorer.test/paper", lambda r: r.fulfill(content_type="application/json",
                       path=docs / "assets/frontiers/data.json"))
            page.goto("http://explorer.test/page" + link)
            page.evaluate("""() => {
              const nativeFetch = window.fetch;
              window.fetch = (url, options) => url === '/runs'
                ? new Promise(resolve => { window.deliver = data => resolve(Response.json(data)); })
                : nativeFetch(url, options);
            }""")
            page.add_script_tag(path=docs / "javascripts/vendor/delaunator/delaunator.js")
            page.add_script_tag(path=docs / "javascripts/frontiers.js")
            picker = page.get_by_role("combobox", name="Benchmark")
            picker.locator("option").nth(7).wait_for(state="attached", timeout=4000)
            assert picker.locator("option").count() == 8
            if link == "#hotpotqa":
                picker.select_option(label="MathQA")
            run = json.loads((docs / "assets/frontiers/data.json").read_text())["benchmarks"][0]
            run.update(id="run-pending", name="Submitted QA", group="Submitted runs",
                       submission_id="01234567-test", evaluated_cells=8, total_cells=8)
            if link.startswith("#run-1234"):
                run.update(id=link[1:], submission_id=link[5:])
                page.evaluate("() => { window.deliver({benchmarks: []}); window.deliver = null; }")
                page.get_by_text("Checking again", exact=False).wait_for(timeout=3000)
                page.wait_for_function("() => !!window.deliver", timeout=5000)
            page.evaluate("data => window.deliver(data)", {"benchmarks": [run]})
            picker.locator("option").nth(8).wait_for(state="attached")
            expected = "MathQA" if link == "#hotpotqa" else "Submitted QA"
            assert picker.locator("option:checked").text_content() == expected
            picker.select_option(label="Submitted QA")
            assert picker.locator("option:checked").text_content() == "Submitted QA"
            assert "8/8 cells" in page.locator("#bmeta").inner_text()
            assert "01234567" not in page.locator("#fr-app").inner_text()
            assert "#" + run["id"] in page.url
            assert page.get_by_role("button", name="Copy result link").is_visible()
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("AGENTOPT_TEST_BROWSER") != "1", reason="requires Playwright and Chromium")
def test_setup_heading_links_and_manual_copy_fallback():
    from playwright.sync_api import sync_playwright

    docs = Path(__file__).resolve().parents[1] / "docs"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.environ.get("AGENTOPT_BROWSER_CHANNEL") or None)
        try:
            page = browser.new_page()
            page.set_default_timeout(5000)
            page.route("http://setup.test/**", lambda r: r.fulfill(content_type="text/html", body="""
                <div class="ao-tabs"><button data-route="agent">Agent</button></div>
                <section class="ao-route" id="agent"><a data-guide href="../start.md"></a>
                  <div class="ao-copybox"><p class="ao-instruction">See <span data-start-url></span></p>
                  <button class="ao-copy">Copy</button></div></section>
                <section class="ao-route" id="python"><h2 id="sample-python">Python</h2></section>
                <section class="ao-route" id="cli"><h2 id="sample-cli">CLI</h2></section>"""))
            page.goto("http://setup.test/agentopt/getting-started/#sample-python")
            page.add_script_tag(path=docs / "javascripts/selection.js")
            assert page.locator("#sample-python").is_visible()
            page.evaluate("location.hash = 'sample-cli'")
            page.wait_for_selector("#sample-cli")
            page.click("[data-route=agent]")
            page.evaluate("""() => {
              Object.defineProperty(navigator, 'clipboard', {value: undefined});
              document.execCommand = () => { throw new Error('disabled') };
            }""")
            page.click(".ao-copy")
            assert page.locator("textarea").input_value() == "See http://setup.test/agentopt/start.md"
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("AGENTOPT_TEST_BROWSER") != "1", reason="requires Playwright and Chromium")
def test_explorer_embedded_data_and_partial_feed():
    from playwright.sync_api import sync_playwright

    docs = Path(__file__).resolve().parents[1] / "docs"
    paper = json.loads((docs / "assets/frontiers/data.json").read_bytes())["benchmarks"]
    run = dict(paper[0], id="run-ok", group="Submitted runs", submission_id="ok",
               evaluated_cells=20000, total_cells=20000, results_kind="complete")
    bad = dict(run, id="run-partial", frontier=[0], configs=[["bad", [0, 1], .7, None, 1]])
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.environ.get("AGENTOPT_BROWSER_CHANNEL") or None)
        try:
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.set_default_timeout(5000)
            page.route("http://explorer.test/page", lambda r: r.fulfill(
                content_type="text/html", body='<meta charset="utf-8"><div id="fr-app" data-runs-src="/runs"></div>'
                '<script type="application/json" id="ao-measurements">' +
                json.dumps({"benchmarks": paper}) + '</script>'))
            page.route("http://explorer.test/runs", lambda r: r.fulfill(json={
                "benchmarks": [None, bad, run, run]}))
            page.goto("http://explorer.test/page#run-ok")
            page.evaluate("""() => {
                Object.defineProperty(navigator, 'clipboard', {
                    value: {writeText: text => { window.copied = JSON.parse(text); }}
                });
            }""")
            page.add_script_tag(path=docs / "javascripts/selection.js")
            page.add_script_tag(path=docs / "javascripts/frontiers.js")
            picker = page.get_by_role("combobox", name="Benchmark")
            picker.locator("option").nth(len(paper)).wait_for(state="attached")
            assert picker.locator("option").count() == len(paper) + 1
            assert "20,000/20,000" in picker.locator("option:checked").inner_text()
            assert "skipped" in page.get_by_role("status").inner_text()
            page.click("#sel .ao-small")
            assert set(page.evaluate("window.copied")) == {"planner", "solver"}
            picker.select_option(label="MathQA")
            assert picker.input_value() == "1"
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("AGENTOPT_TEST_BROWSER") != "1", reason="requires Playwright and Chromium")
def test_submitted_run_links_restore_selection_and_retry():
    from playwright.sync_api import sync_playwright

    docs = Path(__file__).resolve().parents[1] / "docs"
    paper = json.loads((docs / "assets/frontiers/data.json").read_bytes())["benchmarks"][0]
    ids = ["12345678-1111-4222-8333-123456789abc", "12345678-2111-4222-8333-123456789abc"]
    runs = [dict(paper, id="run-" + sid, name="Shared QA", group="Submitted runs", submission_id=sid,
                 evaluated_cells=20000, total_cells=20000, results_kind="complete") for sid in ids]
    url = "http://explorer.test/page#run-" + ids[0]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.environ.get("AGENTOPT_BROWSER_CHANNEL") or None)
        try:
            page = browser.new_page()
            page.set_default_timeout(5500)
            page.route("http://explorer.test/page", lambda r: r.fulfill(
                content_type="text/html", body='<div id="fr-app" data-runs-src="/runs"></div>'
                '<script type="application/json" id="ao-measurements">' +
                json.dumps({"benchmarks": [paper]}) + '</script>'))
            page.route("http://explorer.test/runs", lambda r: r.fulfill(json={"benchmarks": runs}))
            page.route("http://explorer.test/runs", lambda r: r.abort(), times=1)
            page.goto(url)
            page.evaluate("""() => Object.defineProperty(navigator, 'clipboard', {
                value: {writeText: value => { window.copied = value; }}
            })""")
            page.add_script_tag(path=docs / "javascripts/selection.js")
            page.add_script_tag(path=docs / "javascripts/frontiers.js")
            page.get_by_text("Check your connection", exact=False).first.wait_for()
            assert not page.locator("#sel").is_visible()
            page.get_by_role("button", name="Retry").click()
            copy = page.get_by_role("button", name="Copy result link")
            copy.wait_for()
            picker = page.locator("#dataset-picker")
            labels = picker.locator("option").all_text_contents()
            assert len(set(labels)) == len(labels) == 3
            assert ids[0][:10] in labels[1] and ids[1][:10] in labels[2]
            page.locator(".fi").first.click()
            selected = page.locator(".fi[aria-current]").get_attribute("data-i")
            page.locator('[data-sort="quality"]').click()
            copy.click()
            link = page.evaluate("window.copied")
            assert link.startswith(url + "?config=") and "sort=quality" in link
            picker.select_option("2")
            assert copy.is_visible()
            page.goto(link)
            page.wait_for_function("() => document.querySelector('#dataset-picker').value === '1'")
            assert page.locator(".fi[aria-current]").get_attribute("data-i") == selected
            assert page.locator('[data-sort="quality"]').get_attribute("aria-pressed") == "true"
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("AGENTOPT_TEST_BROWSER") != "1", reason="requires Playwright and Chromium")
def test_local_results_file_is_read_in_the_browser_and_bad_files_are_explained(tmp_path):
    from playwright.sync_api import sync_playwright

    root = Path(__file__).resolve().parents[1]
    docs = root / "docs"
    example = root / "examples/submission/submission.numbers-only.example.json"
    bad = tmp_path / "bad.json"
    bad.write_text('{"a": 1}')
    text_only = tmp_path / "text-only.json"
    doc = json.loads(example.read_text())
    doc["consent"]["numerical_results"] = False
    text_only.write_text(json.dumps(doc))
    benchmark = dict(id="demo", name="Demo", group="Benchmarks", roles=["model"], questions=1, models=["A"],
                     metric="Quality", latency=False, frontier=[0], configs=[["1", [0], .5, 1]])
    requests = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.environ.get("AGENTOPT_BROWSER_CHANNEL") or None)
        try:
            p = browser.new_page(viewport={"width": 1250, "height": 950})
            p.set_default_timeout(5000)
            p.on("request", lambda r: requests.append(r.url) if r.url.startswith("http") else None)
            p.set_content('<div id="fr-local"><input type="file"><p class="fr-local-msg"></p></div>'
                          '<div id="fr-app"></div><script id="ao-measurements" type="application/json">'
                          + json.dumps({"benchmarks": [benchmark]}) + '</script>')
            p.add_style_tag(path=docs / "stylesheets/frontiers.css")
            p.add_script_tag(path=docs / "javascripts/vendor/delaunator/delaunator.js")
            p.add_script_tag(path=docs / "javascripts/frontiers.js")
            p.add_script_tag(path=docs / "javascripts/frontiers-local.js")
            p.wait_for_selector("#fr-app[data-ready]")
            message = p.locator(".fr-local-msg")
            p.set_input_files("#fr-local input", bad)
            message.filter(has_text="does not look like an AgentOpt submission").wait_for()
            p.set_input_files("#fr-local input", text_only)
            message.filter(has_text="no numerical results").wait_for()
            p.set_input_files("#fr-local input", example)
            message.filter(has_text="Showing submission.numbers-only.example.json").wait_for()
            assert "Example QA benchmark" in p.locator("#dataset-picker option:checked").inner_text()
            assert "4 assignments" in p.locator("#bmeta").inner_text()
            assert p.locator(".fi").count() >= 1
            assert requests == []  # the file is never sent anywhere
        finally:
            browser.close()
