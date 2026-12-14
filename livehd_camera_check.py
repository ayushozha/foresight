"""Measure the camera code path in a real browser with a 30 Hz file-backed capture device."""

import json
import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from livehd_web import SAMPLES


def measure_capture(source, browser, folder, model="base", duration=5200, port=7841):
    fixture = Path(folder) / "capture.y4m"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(SAMPLES[source]),
            "-frames:v",
            "180",
            "-an",
            "-filter:v",
            "scale=1280:720,fps=30",
            "-pix_fmt",
            "yuv420p",
            str(fixture),
        ],
        check=True,
    )
    client = browser.chromium.launch(
        channel="chrome",
        headless=True,
        args=[
            "--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream",
            "--use-file-for-fake-video-capture=" + str(fixture),
        ],
    )
    try:
        page = client.new_page(viewport={"width": 1440, "height": 990})
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto(f"http://127.0.0.1:{port}/live?model=" + model)
        page.wait_for_function("model => $('model').value === model", arg=model)
        page.evaluate("""() => {
          window.presentations = [];
          let seen = -1;
          function onPaint() {
            if (latest && latest.frame !== seen) {
              const now = performance.now();
              seen = latest.frame;
              presentations.push([seen, now, performance.timeOrigin + now - latest.start]);
            }
            requestAnimationFrame(onPaint);
          }
          requestAnimationFrame(onPaint);
        }""")
        started = time.perf_counter()
        page.click("#camera")
        page.wait_for_function("delays.length>=1", timeout=90000)
        startup_ms = (time.perf_counter() - started) * 1000
        page.wait_for_timeout(duration)
        data = page.evaluate(
            """() => {
              const waits = presentations.map(v=>v[2]);
              return {name:$('status').textContent,frames:delays.length,elapsed:last-first,
                source:rate,processed:(delays.length-1)*1000/(last-first),
                p50:percentile(delays,.5),p95:percentile(delays,.95),
                tracked:count,latencies:delays,sourceFrames:latest.frame+1,
                paintCallbacks:waits.length,
                callbackFps:waits.length>1?(waits.length-1)*1000/(presentations.at(-1)[1]-presentations[0][1]):null,
                callbackP50:waits.length?percentile(waits,.5):null,
                callbackP95:waits.length?percentile(waits,.95):null,
                inferenceP50:percentile(calc,.5),inferenceP95:percentile(calc,.95),
                presentations};
            }"""
        )
        data["startup_ms"] = startup_ms
        data["model"] = model
        data["duration_ms"] = duration
        with page.expect_response(lambda res: "?stop=1" in res.url) as cleanup:
            page.click("#stop")
        assert cleanup.value.status == 204
        assert not errors, errors
        assert data["source"] == 30
        print(
            source,
            data["name"],
            data["frames"],
            round(data["processed"], 1),
            round(data["p95"], 1),
            flush=True,
        )
        return data
    finally:
        client.close()


if __name__ == "__main__":
    with sync_playwright() as browser, tempfile.TemporaryDirectory() as folder:
        results = {
            s: measure_capture(s, browser, folder)
            for s in ["cricket-6", "football", "basketball", "tennis"]
        }
        Path("results/livehd/camera.json").write_text(json.dumps(results))
