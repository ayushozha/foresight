"""Exercise the local studio in Chrome without calling Reactor."""

import hashlib
import json
import sys

from playwright.sync_api import sync_playwright


def check(page, url):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url + "?sport=football&model=impact&pause=1")
    page.wait_for_function(
        'document.getElementById("state").textContent==="Development sample"'
    )
    page.click("#go")
    page.wait_for_function("!!commit || !job", timeout=150000)
    receipt = page.evaluate("latest.lock")
    assert hashlib.sha256(receipt["payload"].encode()).hexdigest() == receipt["sha256"]
    for scenario in page.locator("#scenario option").evaluate_all(
        "os=>os.map(o=>o.value)"
    ):
        page.select_option("#scenario", scenario)
        assert page.evaluate("latest.lock") == receipt
    page.click("#advance")
    page.wait_for_function("!!commit.result")
    assert page.evaluate("latest.frame") == json.loads(receipt["payload"])["due"]
    print(page.inner_text("#decision"), flush=True)
    page.click("#stop")
    page.click('a[href="#secondChance"]')
    page.wait_for_function("!playPair.disabled && replay.currentTime>1")
    for i, way in enumerate(page.locator("[data-way]").all()):
        (way if i else page.locator("#playPair")).click()
        page.wait_for_function(
            "item=>sim.src.endsWith(item)&&playingPair&&sim.currentTime>1",
            arg=way.get_attribute("data-way"),
        )
        page.click("#playPair")
        assert (
            page.evaluate("Math.abs(replay.currentTime-pairStart-sim.currentTime)")
            < 0.35
        )
    page.click('a[href="#externalCheck"]')
    page.wait_for_selector(".benchrow")
    checks = page.request.get(url + "/unified").json()["checks"]
    for sport, report in checks.items():
        page.select_option("#benchSport", sport)
        data = report["after"]
        for ms in ("100", "250", "500", "1000", "2000"):
            page.select_option("#benchHorizon", ms)
            actual = page.locator(".benchrow span:last-child").all_inner_texts()
            assert actual == [
                f"{data.get(k + ms, 0):,} / {data.get('n' + ms, 0):,}"
                for k in ("linear", "physics", "real", "fastpan2", "pan2", "both")
            ]
    for width in (390, 800, 1440, 1600):
        page.set_viewport_size({"width": width, "height": 900})
        assert page.evaluate("document.documentElement.scrollWidth") == width
    assert not errors, errors
    print("Forecast, replays, all benchmark counts and viewport widths passed.")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        try:
            check(browser.new_page(), sys.argv[1])
        finally:
            browser.close()
