"""Fetch train-only CC BY 4.0 landmark coordinates and an optional AGPL ONNX."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent / "results/groundplane"
DATA = "martinjolif/football-pitch-detection"
REV = "73488ede6158cbfe05aa7a8e471fc5041eceba8b"
MODEL = "SzymonKulpinski/football-pitch-detection-onnx"
MREV = "43bbb4cae8fd525e4dbdc91f456262c7c67dbe45"


def fetch(pair):
    url, dest = pair
    if not dest.exists():
        for i in range(4):
            r = requests.get(url, timeout=75)
            if r.ok:
                break
            time.sleep(2**i)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return (url, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    (ROOT / "labels").mkdir(parents=True, exist_ok=True)
    data = requests.get(
        f"https://huggingface.co/api/datasets/{DATA}/revision/{REV}", timeout=30
    ).json()
    paths = sorted(
        f["rfilename"]
        for f in data["siblings"]
        if f["rfilename"].startswith("data/train/labels/")
        and f["rfilename"].endswith(".txt")
    )
    assert len(paths) == 255
    jobs = [
        (
            f"https://huggingface.co/datasets/{DATA}/resolve/{REV}/{p}",
            ROOT / "labels" / Path(p).name,
        )
        for p in paths
    ]
    jobs.append(
        (
            f"https://huggingface.co/{MODEL}/resolve/{MREV}/football-pitch-detection.onnx",
            ROOT / "pitch.onnx",
        )
    )
    with ThreadPoolExecutor(4) as pool:
        manifest = dict(pool.map(fetch, jobs))
    (ROOT / "sources.json").write_text(json.dumps(manifest, indent=2))
