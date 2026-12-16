"""Drive the running dashboard in a real browser and save screenshots (M6 documentation).

    python scripts/take_screenshots.py --images outputs/demo_images [--out docs/screenshots]
        [--url http://localhost:8501] [--no-blur] [--channel chrome]

Needs the API and the dashboard running, and Playwright (dev-only, not in requirements.txt):
    pip install playwright      # uses the installed Chrome/Edge via --channel; no browser download
Faces are blurred by default, because the screenshots may be shared.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def shot(page: Page, out: Path, name: str) -> None:
    """Wait until Streamlit has finished the script run and images are loaded, then save."""
    page.wait_for_timeout(500)
    page.locator("[data-testid='stStatusWidget']").wait_for(state="hidden")
    page.wait_for_load_state("networkidle")
    page.wait_for_function("Array.from(document.images).every(i => i.complete)")
    page.wait_for_timeout(1000)
    path = out / name
    page.screenshot(path=str(path), full_page=True)
    print("saved", path)


def open_tab(page: Page, label_start: str) -> None:
    """Click the Streamlit tab whose label starts with `label_start`."""
    page.get_by_role("tab").filter(has_text=label_start).first.click()
    page.wait_for_timeout(800)


def run(url: str, images: list[Path], out: Path, blur: bool, channel: str, timeout_s: int) -> None:
    """Landing (light + dark) -> upload -> analyse -> board, review queue, detail with Grad-CAM, summary."""
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel, headless=True)
        page = browser.new_page(viewport={"width": 1500, "height": 3400})
        page.set_default_timeout(timeout_s * 1000)
        page.goto(url)
        page.get_by_text("Drop disaster images here").wait_for()
        shot(page, out, "00_landing.png")
        page.get_by_text("Dark mode").click()
        page.wait_for_timeout(2500)  # let the re-run finish (Streamlit dims the page while it runs)
        shot(page, out, "00_landing_dark.png")
        page.get_by_text("Dark mode").click()
        page.wait_for_timeout(800)
        page.locator("input[type=file]").set_input_files([str(i) for i in images])
        page.get_by_role("button", name=f"Analyse {len(images)} image(s)").click()
        page.get_by_role("tab").filter(has_text="Triage board").wait_for()
        if blur:  # the toggle lives in the results top bar
            page.get_by_text("Blur faces").click()
            page.wait_for_timeout(800)
        shot(page, out, "01_triage_board.png")
        open_tab(page, "Review queue")
        shot(page, out, "02_review_queue.png")
        open_tab(page, "Triage board")
        page.get_by_role("button", name="Details").first.click()
        dialog = page.get_by_role("dialog")
        dialog.get_by_text("Show Grad-CAM").click()
        dialog.get_by_text("Grad-CAM opacity").wait_for()
        shot(page, out, "03_detail_gradcam.png")
        page.keyboard.press("Escape")
        page.wait_for_timeout(800)
        open_tab(page, "Summary")
        shot(page, out, "04_summary.png")
        browser.close()


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", required=True, help="folder of demo images")
    ap.add_argument("--out", default="docs/screenshots")
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--no-blur", action="store_true")
    ap.add_argument("--channel", default="chrome", help="installed browser: chrome or msedge")
    ap.add_argument("--timeout-s", type=int, default=180)
    a = ap.parse_args()
    images = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in EXTS)
    run(a.url, images, Path(a.out), not a.no_blur, a.channel, a.timeout_s)


if __name__ == "__main__":
    main()
