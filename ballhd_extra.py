"""Supplementary human-reviewed amateur match photos, only the training split.

Source CC BY 4.0 https://huggingface.co/datasets/Totorotibo84/box2boxcam-football-ball-detection-dataset
Resize and augment training examples only. No third-party clips or labels.
"""

import csv
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from ballhd_data import ROOT

REPO = "Totorotibo84/box2boxcam-football-ball-detection-dataset"
REV = "c05935cde371b2aa19f078c70852cfcca1d3764f"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
DEST = ROOT / "amateur"


def get(name):
    dest = DEST / Path(name).name
    if dest.exists():
        return
    for attempt in range(4):
        try:
            r = requests.get(BASE + name, timeout=25)
            r.raise_for_status()
            if name.endswith(".jpg") and not r.content.startswith(b"\xff\xd8"):
                raise ValueError("Invalid image")
            dest.write_bytes(r.content)
            return
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def select():
    DEST.mkdir(exist_ok=True)
    get("metadata.csv")
    with (DEST / "metadata.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["split"] == "train"
            and r["label_method"] == "human_review"
            and r["origin"] == "club_match"
        ]
    rng = random.Random(724)
    samples = []
    for count, n in [("1", 180), ("0", 30)]:
        candidates = sorted(r["file_name"] for r in rows if r["n_balls"] == count)
        samples += rng.sample(candidates, min(n, len(candidates)))
    print(samples[:3], len(samples), flush=True)
    assert all(p.startswith("images/train/club_") for p in samples)
    (DEST / "manifest.json").write_text(
        json.dumps(
            {"source": BASE, "license": "CC BY 4.0", "images": samples}, indent=1
        )
    )
    return samples


if __name__ == "__main__":
    samples = select()
    with ThreadPoolExecutor(5) as pool:
        list(
            pool.map(
                get,
                [
                    p
                    for n in samples
                    for p in (
                        n.replace("images/", "labels/").replace(".jpg", ".txt"),
                        n,
                    )
                ],
            )
        )
