"""Capture dashboard screenshots from the running Streamlit app via Playwright.

Prereq: the app must be running at the URL below (default localhost:8502).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from playwright.async_api import async_playwright


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "reports" / "figures" / "screenshots"
URL = "http://localhost:8502"


async def _scroll_to_bottom(page) -> None:
    last_height = -1
    for _ in range(20):
        height = await page.evaluate("document.body.scrollHeight")
        if height == last_height:
            break
        last_height = height
        await page.evaluate(f"window.scrollTo(0, {height})")
        await page.wait_for_timeout(400)
    await page.evaluate("window.scrollTo(0, 0)")


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        context = await browser.new_context(viewport={"width": 1500, "height": 900})
        page = await context.new_page()
        await page.goto(URL, wait_until="networkidle")
        await page.wait_for_selector("h1", timeout=120_000)
        await page.wait_for_timeout(8_000)

        await _scroll_to_bottom(page)
        await page.wait_for_timeout(60_000)
        await page.evaluate("window.scrollTo(0, 0)")
        await page.wait_for_timeout(1_500)
        full_path = OUT_DIR / "01_full_dashboard.png"
        await page.screenshot(path=str(full_path), full_page=True)
        print(f"saved {full_path}")

        for subheader, slug in [
            ("Risk Summary", "02_risk_summary"),
            ("Cycles To Inspect First", "03_cycles_to_inspect"),
            ("Cycle Drill-down", "04_drilldown"),
            ("Operatör için Türkçe teşhis (local LLM)", "05_llm_diagnosis"),
        ]:
            handle = await page.query_selector(f"text='{subheader}'")
            if handle is None:
                print(f"WARN: '{subheader}' not found")
                continue
            await handle.scroll_into_view_if_needed()
            await page.wait_for_timeout(800)
            out_path = OUT_DIR / f"{slug}.png"
            await handle.evaluate(
                "el => { el.scrollIntoView({block: 'start'}); window.scrollBy(0, -40); }"
            )
            await page.wait_for_timeout(400)
            await page.screenshot(path=str(out_path), full_page=False)
            print(f"saved {out_path}")

        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
