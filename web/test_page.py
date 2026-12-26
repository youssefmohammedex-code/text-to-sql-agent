"""Use the finished demo page like a visitor, in the engines of Chrome, Firefox and Safari, on a computer and on a phone.

    python web/build.py
    pip install pytest playwright && playwright install firefox webkit      # on Linux also chromium
    python -m pytest web

WebKit is Safari's engine, but not Safari itself: an iPhone can still behave differently.
"""

from __future__ import annotations

import functools
import json
import re
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from playwright.sync_api import Page, expect, sync_playwright

SITE = Path(__file__).resolve().parent.parent / "site"
VISITORS = {"chrome": ("chromium", None), "chrome-phone": ("chromium", "Pixel 7"), "firefox": ("firefox", None),
            "safari": ("webkit", None), "safari-phone": ("webkit", "iPhone SE")}
SECONDS = 1000


class Server(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}  # Windows may differ

    def log_message(self, *args) -> None:
        pass


@pytest.fixture(scope="module")
def data() -> dict:
    assert (SITE / "answers.json").exists(), "build the page first: python web/build.py"
    return json.loads((SITE / "answers.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def address():
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Server, directory=str(SITE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture(scope="module", params=VISITORS)
def context(request):
    engine, device = VISITORS[request.param]
    with sync_playwright() as p:
        edge = {"channel": "msedge"} if engine == "chromium" and sys.platform == "win32" else {}
        browser = getattr(p, engine).launch(**edge)
        yield browser.new_context(**(p.devices[device] if device else {}))
        browser.close()


@pytest.fixture
def page(context, address):
    page, errors = context.new_page(), []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
    page.goto(address)
    expect(page.locator(".shelf a")).to_have_count(12)
    yield page
    page.close()
    assert not errors


def fits(page: Page) -> bool:
    return page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")


def run(page: Page, sql: str) -> None:
    page.fill("textarea", sql)
    page.get_by_role("button", name="Run", exact=True).click()


def test_every_question_can_be_clicked_through(page, data):
    assert fits(page)
    for n, talk in enumerate(data["conversations"]):
        page.get_by_role("link", name=talk["label"], exact=True).click()
        for t, turn in enumerate(talk["turns"]):
            if t:
                page.locator(".onward button").click()
            expect(page.locator(".asked").nth(t)).to_have_text(turn["question"])
            shown = page.locator(".turn").nth(t)
            expect(shown.locator(".said")).to_contain_text(turn["missing"] or turn["answer"])
            expect(shown.locator(".verdict.wrong")).to_have_count(0 if turn["right"] else 1)
            expect(shown.locator(".back")).to_have_count(len(turn["failed"]))
            if turn["note"]:
                expect(shown.locator(".verdict")).to_have_text(turn["note"])
            if turn["chart"]:
                marks = shown.locator(".plot circle" if turn["chart"]["kind"] == "line" else ".bar")
                expect(marks).to_have_count(len(turn["rows"]))
        expect(page.locator(".turn")).to_have_count(len(talk["turns"]))
        assert "undefined" not in page.inner_text("body") and "NaN" not in page.inner_text("body")
        assert fits(page), talk["label"]
        page.get_by_role("link", name="All questions").click()
        expect(page.locator(".shelf a")).to_have_count(12)


def test_the_queries_find_the_same_here_as_in_python(page, data):
    """The answers were worked out in Python. The visitor's copy of SQLite must agree with them."""
    page.goto(page.url.split("#")[0] + "#1")
    turns = [t for talk in data["conversations"] for t in talk["turns"]]
    expected = [(t["sql"], t["rows"]) for t in turns] + [(t["works"]["sql"], t["works"]["rows"]) for t in turns if not t["right"]]
    found = page.evaluate("""async (queries) => {
        const worker = new Worker("queries.js");
        const next = () => new Promise((done) => { worker.onmessage = ({ data }) => done(data); });
        await next();
        const replies = [];
        for (const sql of queries) { const reply = next(); worker.postMessage({ id: 1, sql }); replies.push(await reply); }
        worker.terminate();
        return replies;
    }""", [sql for sql, _ in expected])
    assert len(expected) == 18
    for (sql, rows), reply in zip(expected, found, strict=True):
        assert "error" not in reply, (sql, reply)
        assert len(reply["rows"]) == len(rows), sql
        for here, there in zip(reply["rows"], rows, strict=True):
            assert here == pytest.approx(there) if all(isinstance(v, (int, float)) for v in there) else [
                pytest.approx(v) if isinstance(v, float) else v for v in there] == here, sql


def test_a_query_can_be_changed_run_and_put_back(page, data):
    page.locator(".shelf a").nth(8).click()
    page.get_by_role("button", name="Change it and run it").click()
    expect(page.locator("textarea")).to_be_focused()
    expect(page.locator("textarea")).to_have_value(data["conversations"][8]["turns"][0]["sql"])
    run(page, "SELECT name, price FROM products ORDER BY price DESC LIMIT 3")
    expect(page.locator(".found tbody tr")).to_have_count(3, timeout=20 * SECONDS)
    run(page, "SELECT * FROM orders")
    expect(page.locator(".found > p")).to_have_text("The first 500 rows")
    assert fits(page)
    run(page, "SELECT nmae FROM products")
    expect(page.locator(".problem")).to_have_text("SQLite says: no such column: nmae")
    run(page, "DELETE FROM products")
    expect(page.locator(".problem")).to_have_text(re.compile("read-only"))
    run(page, "SELECT COUNT(*) FROM products WHERE price < 0")
    expect(page.locator(".found td")).to_have_text("0")
    run(page, "SELECT name FROM products WHERE price < 0")
    expect(page.locator(".found")).to_have_text("It ran, but found no rows.")
    run(page, "  ")
    expect(page.locator(".found")).to_have_text("Write a query first.")
    page.get_by_role("button", name="Put the original back").click()
    expect(page.locator(".query pre")).to_have_text(data["conversations"][8]["turns"][0]["sql"])


def test_the_shop_cannot_be_changed(page):
    page.locator(".shelf a").nth(0).click()
    page.get_by_role("button", name="Change it and run it").click()
    for sql in ("PRAGMA query_only = OFF", "DROP TABLE reviews", "ATTACH 'other.db' AS other", "CREATE TEMP TABLE orders (x)",
                "DELETE FROM reviews RETURNING *"):
        run(page, "SELECT 'before'")
        expect(page.locator(".found td")).to_have_text("before", timeout=20 * SECONDS)
        run(page, sql)
        expect(page.locator(".problem")).to_have_text(re.compile("read-only"))
    run(page, "SELECT 1; DROP TABLE reviews")
    expect(page.locator(".problem")).to_have_text("Run one query at a time.")
    run(page, "-- nothing to run")
    expect(page.locator(".problem")).to_have_text("Write a query first.")
    run(page, "SELECT (SELECT COUNT(*) FROM orders), (SELECT COUNT(*) > 0 FROM reviews); -- done")
    expect(page.locator(".found td")).to_have_text(["1600", "1"])


def test_values_are_shown_as_they_are(page):
    page.locator(".shelf a").nth(0).click()
    page.get_by_role("button", name="Change it and run it").click()
    run(page, "SELECT 2024, 0.000001, 0.1 + 0.2, NULL, x'00ff', '<b>', printf('%.*c', 600, 'x')")
    expect(page.locator(".found td")).to_have_text(
        ["2024", "0.000001", "0.3", "empty", "binary data, 2 bytes", "<b>", "x" * 500 + "…"], timeout=20 * SECONDS)
    assert fits(page)


def test_leaving_a_slow_query_stops_it(page):
    endless = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n"
    page.locator(".shelf a").nth(0).click()
    change = page.get_by_role("button", name="Change it and run it")
    change.click()
    run(page, "SELECT 1")
    expect(page.locator(".found td")).to_have_text("1", timeout=20 * SECONDS)
    run(page, endless)
    page.get_by_role("button", name="Put the original back").click()
    change.click()
    run(page, "SELECT 2")
    expect(page.locator(".found td")).to_have_text("2", timeout=6 * SECONDS)  # not after the 10 seconds
    run(page, endless)
    page.get_by_role("link", name="All questions").click()
    page.locator(".shelf a").nth(7).click()
    change.first.click()
    change.click()  # the wrong query and the one that works, both open
    for n in (0, 1):
        page.locator("textarea").nth(n).fill(f"SELECT {n + 3}")
        page.locator("form .main").nth(n).click()
    expect(page.locator(".found td")).to_have_text(["3", "4"], timeout=6 * SECONDS)


def test_boxes_that_scroll_can_be_reached_with_the_keyboard(page):
    page.locator(".about summary").click()
    expect(page.locator(".about pre")).to_have_attribute("tabindex", "0")
    page.locator(".shelf a").nth(0).click()
    page.locator(".answer summary").click()
    expect(page.locator(".answer .table")).to_have_attribute("tabindex", "0")
    levels = page.evaluate("[...document.querySelectorAll('h1, h2, h3')].map((h) => Number(h.tagName[1]))")
    assert levels[0] == 1 and all(b - a <= 1 for a, b in zip(levels, levels[1:]))


def test_the_back_button_returns_to_the_same_place(page):
    page.locator(".shelf a").nth(11).scroll_into_view_if_needed()
    before = page.evaluate("scrollY")
    page.locator(".shelf a").nth(11).click()
    expect(page.locator("h1")).to_be_focused()
    assert page.evaluate("scrollY") == 0
    page.go_back()
    expect(page.locator(".shelf a")).to_have_count(12)
    page.wait_for_function("(y) => Math.abs(scrollY - y) < 3", arg=before)


def test_the_line_chart_names_the_month_under_the_pointer(page):
    page.locator(".shelf a").nth(0).click()
    page.locator(".plot svg").scroll_into_view_if_needed()
    page.locator(".plot circle").nth(10).hover(force=True)
    expect(page.locator(".tip")).to_have_text("181 in Nov 2024")


def test_a_direct_link_opens_its_question(context, address, data):
    page = context.new_page()
    page.goto(address + "#10")
    expect(page.locator("h1")).to_have_text(data["conversations"][9]["turns"][0]["question"])
    page.goto(address + "#99")
    expect(page.locator(".shelf a")).to_have_count(12)
    page.close()


@pytest.mark.parametrize("context", ["chrome", "firefox"], indirect=True)  # slow, and the same everywhere
def test_a_query_that_never_ends_is_stopped(page):
    page.locator(".shelf a").nth(0).click()
    page.get_by_role("button", name="Change it and run it").click()
    run(page, "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n")
    expect(page.locator(".problem")).to_have_text(re.compile("longer than 10 seconds"), timeout=20 * SECONDS)
    run(page, "SELECT COUNT(*) FROM customers")
    expect(page.locator(".found td")).to_have_text("220", timeout=20 * SECONDS)


def test_failed_downloads_are_explained(context, address):
    page = context.new_page()
    page.route("**/shop.db", lambda route: route.abort())
    page.goto(address + "#1")
    page.get_by_role("button", name="Change it and run it").click()
    run(page, "SELECT 1")
    expect(page.locator(".problem")).to_have_text(re.compile("^The database could not be loaded"), timeout=20 * SECONDS)
    page.unroute("**/shop.db")
    run(page, "SELECT 1")
    expect(page.locator(".found td")).to_have_text("1", timeout=20 * SECONDS)
    page.route("**/answers.json", lambda route: route.abort())
    page.goto(address)
    page.reload()
    expect(page.locator(".failed")).to_contain_text("Reload the page")
    page.close()
