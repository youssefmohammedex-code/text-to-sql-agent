"""Record docs/demo.gif from the running app, using the Microsoft Edge already installed on Windows.

    pip install playwright        # the Python package only: no browser download, it drives Edge
    streamlit run app.py --server.port 8503
    python docs/record_demo.py

It clicks an example question, asks a second one that gets a chart, waits for the real model's answers and stitches
screenshots into a GIF.
The model runs live, so the answer can differ between recordings: check the GIF before committing it.
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

URL = "http://localhost:8503"
QUESTION = "What is the most expensive cosmetics product? Return its name and price."
WARM_UP = "How many customers are there?"
SECOND = "How many orders were placed in each month of 2024?"
OUT = Path(__file__).resolve().parent / "demo.gif"
SIZE = (1200, 760)
GIF_WIDTH = 960


def shot(page) -> Image.Image:
    return Image.open(io.BytesIO(page.screenshot())).convert("RGB")


def main() -> int:
    frames: list[tuple[Image.Image, int]] = []  # (image, milliseconds on screen)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": SIZE[0], "height": SIZE[1]})
        # Asked twice in a row, the question usually gets a right first query (docs/experiments.md, "Is the fix repeatable?").
        # So something else is asked first, and the page is loaded again.
        page.goto(URL)
        page.get_by_test_id("stChatInputTextArea").fill(WARM_UP, timeout=30_000)
        page.get_by_test_id("stChatInputTextArea").press("Enter")
        page.get_by_text(re.compile(r"attempt\(s\) · ")).wait_for(timeout=180_000)
        page.goto(URL)
        page.get_by_role("button", name=QUESTION).wait_for(timeout=30_000)
        page.wait_for_timeout(1500)
        frames.append((shot(page), 2500))

        page.get_by_role("button", name=QUESTION).click()
        page.get_by_text("is writing SQL").wait_for(timeout=10_000)
        frames.append((shot(page), 2500))

        # the real model is working; every answer ends with "<model> · N attempt(s) · S s"
        page.get_by_text(re.compile(r"attempt\(s\) · ")).wait_for(timeout=180_000)
        page.wait_for_timeout(1500)
        if not page.get_by_text("How it got there").count():
            print("The model answered on its first try this time, so there's no retry to show. Run it again.")
            browser.close()
            return 1
        page.get_by_test_id("stChatMessage").first.scroll_into_view_if_needed()
        page.get_by_test_id("stChatMessage").first.evaluate("e => e.scrollIntoView({block: 'start'})")
        page.wait_for_timeout(500)
        frames.append((shot(page), 4500))

        page.get_by_text("How it got there").evaluate("e => e.scrollIntoView({block: 'start'})")
        page.wait_for_timeout(500)
        frames.append((shot(page), 6000))

        box = page.get_by_test_id("stChatInputTextArea")
        box.fill(SECOND)
        page.wait_for_timeout(500)
        frames.append((shot(page), 2000))
        box.press("Enter")
        page.get_by_test_id("stVegaLiteChart").wait_for(timeout=180_000)
        page.wait_for_timeout(2500)
        page.get_by_test_id("stChatMessage").nth(2).evaluate("e => e.scrollIntoView({block: 'start'})")
        page.wait_for_timeout(500)
        frames.append((shot(page), 6000))
        browser.close()

    height = round(SIZE[1] * GIF_WIDTH / SIZE[0])
    images = [img.resize((GIF_WIDTH, height), Image.LANCZOS).quantize(colors=128, dither=Image.NONE)
              for img, _ in frames]
    images[0].save(OUT, save_all=True, append_images=images[1:], duration=[ms for _, ms in frames],
                   loop=0, optimize=True)
    print(f"Wrote {OUT} ({OUT.stat().st_size // 1024} KB, {len(images)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
