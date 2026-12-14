"""Keep throughput tests separate from any accuracy evidence."""

import argparse
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from livehd_audit import save
from livehd_camera_check import measure_capture

PAIRS = [
    ("football", "broadcast"),
    ("cricket-6", "accelerated"),
    ("football", "base"),
    ("basketball", "base"),
    ("tennis", "base"),
    ("cricket-6", "base"),
    *(
        (s, model)
        for model in ("court", "multi", "fastmulti", "realtime", "rush")
        for s in ("football", "basketball", "tennis", "cricket-6")
    ),
]
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7841)
    parser.add_argument("--model", choices=sorted({m for _, m in PAIRS}))
    options = parser.parse_args()
    dst = Path("results/livehd/sustained")
    dst.mkdir(exist_ok=True)
    with sync_playwright() as browser, tempfile.TemporaryDirectory() as folder:
        for source, model in PAIRS:
            if options.model and options.model != model:
                continue
            target = dst / f"{source}-{model}.json"
            if target.exists():
                continue
            result = measure_capture(
                source, browser, folder, model, 30000, port=options.port
            )
            save(target, result)
