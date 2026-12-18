"""Run on CI with Playwright and Chromium installed."""

from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch()
    for width in (375, 1280):
        page = browser.new_page(viewport={"width": width, "height": 800})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((Path(__file__).resolve().parents[1] / "docs/index.html").as_uri())
        assert page.locator(".brand img").evaluate("img => img.naturalWidth > 0")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.locator("#search").fill("training_job")
        assert page.locator("dt:visible").all_inner_texts() == ["training_job"]
        page.locator("#search").fill("")
        assert page.locator("dt:visible").count() == page.locator("dt").count()
        page.goto((Path(__file__).resolve().parents[1] / "docs/guide.html").as_uri())
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        buttons = page.locator("button.copy").count()
        if page.evaluate("!!navigator.clipboard?.writeText"):
            assert buttons == page.locator("pre.shell").count()
        assert page.locator("#connect .clients article").count() == 6
        assert not errors, errors
        page.close()
    browser.close()
