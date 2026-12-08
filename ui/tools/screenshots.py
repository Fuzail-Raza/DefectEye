r"""Front-end test with Playwright: open every tab at three screen sizes, in both themes and in Presenter mode, and save screenshots.

    set PLAYWRIGHT_BROWSERS_PATH=H:\ML-DL Project\defecteye\cache\pw-browsers
    .venv\Scripts\python -m ui.tools.screenshots [base url] [quick]

The server must be running. Also reports JavaScript errors, failed requests, requests to other hosts and horizontal page scroll.
'quick' = only 1366x768 dark. Screenshots go to ui/screenshots/.
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = next((a for a in sys.argv[1:] if a.startswith("http")), "http://127.0.0.1:8000")
QUICK = "quick" in sys.argv
OUT = Path(__file__).resolve().parent.parent / "screenshots"
OUT.mkdir(exist_ok=True)
SIZES = [(1366, 768)] if QUICK else [(1366, 768), (1920, 1080), (1280, 720)]
TABS = ["inspect", "compare", "dashboard", "how", "mlvsdl", "about"]
problems = []


def prepare(page, tab):
    """Put real content on the tab before the screenshot."""
    if tab == "inspect":
        page.wait_for_selector(".gallery .thumb", timeout=20000)
        page.locator(".gallery .thumb .tag.def").first.click()
        page.wait_for_selector(".verdict.good, .verdict.defect", timeout=60000)
    elif tab == "compare":
        if page.locator("#cmp-run").count():
            page.locator("#cmp-run").click()
            page.wait_for_selector(".cmp .verdict-line", timeout=120000)
    elif tab == "dashboard":
        page.wait_for_selector("#d-fail", timeout=30000)
    elif tab == "how":
        page.wait_for_selector(".stepview img", timeout=30000)
    elif tab == "mlvsdl":
        page.wait_for_selector("#tab-mlvsdl .kpi", timeout=30000)
    elif tab == "about":
        page.wait_for_selector("#tab-about .md", timeout=30000)
    page.wait_for_timeout(900)


def shoot(page, name, full=False):
    page.screenshot(path=str(OUT / f"{name}.png"), full_page=full)
    sw = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    if sw > 1:
        problems.append(f"{name}: horizontal page scroll of {sw} px")


with sync_playwright() as pw:
    browser = pw.chromium.launch(args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"])
    for w, h in SIZES:
        for theme, presenter in ([("dark", 0)] if QUICK else [("dark", 0), ("light", 0), ("dark", 1)]):
            if (w, h) != (1366, 768) and (theme, presenter) != ("dark", 0):
                continue                                        # themes and presenter mode are checked at the laptop size
            ctx = browser.new_context(viewport=dict(width=w, height=h), permissions=["camera"])
            page = ctx.new_page()
            page.on("pageerror", lambda e: problems.append(f"JS error: {e}"))
            page.on("console", lambda m: m.type == "error" and problems.append(f"console error: {m.text[:200]}"))
            page.on("requestfailed", lambda r: problems.append(f"request failed: {r.url}"))
            page.on("request", lambda r: r.url.startswith(("http://", "https://")) and not r.url.startswith(BASE) and problems.append(f"request to another host: {r.url}"))
            page.goto(f"{BASE}/?theme={theme}&presenter={presenter}")
            page.wait_for_selector("#tabs button")
            for i, tab in enumerate(TABS):
                page.keyboard.press(str(i + 1))                 # keyboard shortcuts 1-6
                page.wait_for_selector(f"#tab-{tab}:not([hidden])")
                prepare(page, tab)
                tag = f"{w}x{h}_{theme}{'_presenter' if presenter else ''}_{i + 1}_{tab}"
                shoot(page, tag)
                if tab in ("dashboard", "mlvsdl", "about", "how") and (w, h) == (1366, 768) and theme == "dark" and not presenter:
                    shoot(page, tag + "_full", full=True)
            ctx.close()
    # webcam path with Chromium's fake video device
    ctx = browser.new_context(viewport=dict(width=1366, height=768), permissions=["camera"])
    page = ctx.new_page()
    page.goto(BASE); page.wait_for_selector(".source-tabs button")
    page.locator('.source-tabs button[data-s="camera"]').click()
    try:
        page.wait_for_function("document.querySelector('video.cam') && document.querySelector('video.cam').videoWidth > 0", timeout=15000)
        page.get_by_text("Capture and inspect").click()
        page.wait_for_selector(".verdict.good, .verdict.defect", timeout=60000)
        page.wait_for_timeout(500)
        shoot(page, "1366x768_dark_webcam_fake_device")
        print("webcam path: capture from Chromium's FAKE video device was inspected:", page.locator(".verdict .v-text").inner_text())
    except Exception as e:
        problems.append(f"webcam path failed: {e}")
    browser.close()

print(f"{len(list(OUT.glob('*.png')))} screenshots in {OUT}")
print("problems:", *(problems or ["none"]), sep="\n  ")
