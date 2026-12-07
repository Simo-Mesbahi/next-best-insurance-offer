import argparse
from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import urlopen
import json
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright, expect


def exercise_browser(root: str, executable: str | None, screenshot: Path) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=executable)
        page = browser.new_page(viewport={"width": 1400, "height": 1000}, device_scale_factor=1)
        issues = []
        page.on("pageerror", lambda error: issues.append(str(error)))
        assert page.goto(root).status == 200
        expect(page.locator("#offers > li").first).to_be_visible(timeout=12_000)
        expect(page.locator("#metrics-table tr")).to_have_count(4)
        expect(page.locator("#stat-ndcg")).to_have_text("0.608")
        screenshot.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=screenshot, type="jpeg", quality=83, full_page=True, animations="disabled")
        initial = page.locator("#offers > li").count()

        page.get_by_label("Custom", exact=True).check()
        page.get_by_label("Product already held").select_option("home")
        with page.expect_response(lambda response: response.url == root + "/recommend") as pending:
            page.get_by_role("button", name="Rank offers").click()
        assert pending.value.ok
        expect(page.locator("#offers > li")).to_have_count(2)
        assert not any("Home" in node.inner_text() for node in page.locator("#offers h3").all())
        page.get_by_text("Inspect any plan").click()
        page.get_by_label("Plan", exact=True).select_option("home-2")
        page.get_by_role("button", name="Explain").click()
        expect(page.get_by_text("This product is already held.")).to_be_visible()
        page.get_by_label("Monthly budget in euros").fill("1")
        page.get_by_role("button", name="Rank offers").click()
        expect(page.get_by_text("No plans match this profile, budget and offer history.")).to_be_visible()
        page.get_by_label("Cohort").select_option("cold")
        expect(page.locator("#benchmark-meta")).to_contain_text("245 observed acceptances")

        mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=1,
                                  is_mobile=True, has_touch=True)
        mobile.on("pageerror", lambda error: issues.append(str(error)))
        assert mobile.goto(root).status == 200
        expect(mobile.locator("#offers > li").first).to_be_visible()
        expect(mobile.locator("#metrics-table tr")).to_have_count(4)
        assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert not issues, issues
        browser.close()
        return {"desktop_initial_offers": initial, "mobile_width_px": 390, "browser_errors": len(issues)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Exercise the desktop and mobile workbench.")
    parser.add_argument("--executable")
    parser.add_argument("--screenshot", type=Path, default=Path("artifacts/workbench.jpg"))
    args = parser.parse_args()
    root = "http://127.0.0.1:8795"
    with TemporaryFile() as logs:
        server = subprocess.Popen([sys.executable, "-m", "nbio", "serve", "--port", "8795"],
                                  stdout=logs, stderr=logs)
        try:
            for _ in range(50):
                try:
                    with urlopen(root + "/health", timeout=0.4) as response:
                        assert json.load(response)["status"] == "ready"
                    break
                except OSError:
                    if server.poll() is not None:
                        raise
                    time.sleep(0.10)
            else:
                raise RuntimeError("The local API did not become ready.")
            exercise_browser(root, args.executable, args.screenshot)
            print("Desktop and 390 px mobile workbench, ranking, exclusions and benchmarks verified.")
        finally:
            server.terminate()
            try:
                server.wait(timeout=4)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=4)
            if sys.exc_info()[0]:
                logs.seek(0)
                print(logs.read().decode()[-4000:])


if __name__ == "__main__":
    main()
