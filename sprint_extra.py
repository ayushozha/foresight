import csv
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import requests

from sprint_data import ROOT, D

E = ROOT / "extra"
E.mkdir(exist_ok=True)
local = threading.local()


def fetch(path):
    f = E / Path(path).name
    if f.exists():
        return
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for i in range(3):
        try:
            r = local.session.get(
                "https://huggingface.co/datasets/infactory-ai/ball-tracking/resolve/main/"
                + path,
                timeout=15,
            )
            if r.ok:
                f.write_bytes(r.content)
                return
            if r.status_code == 429:
                break
        except requests.RequestException:
            pass
    raise ValueError(path)


def run():
    known = {r["video_source"] for r in csv.DictReader(open(D / "soccer.csv"))}
    a = requests.get(
        "https://huggingface.co/api/datasets/infactory-ai/ball-tracking"
    ).json()["siblings"]
    files = {x["rfilename"] for x in a}
    grouped = defaultdict(dict)
    for p in files:
        if not p.startswith("data/") or not p.endswith(".jpg"):
            continue
        key, j = Path(p).stem.split("_")
        if key in known:
            continue
        grouped[key][int(j)] = p
    print(len(grouped), flush=True)
    with ThreadPoolExecutor(8) as pool:
        for i, k in enumerate(sorted(grouped)):
            split = "train" if i % 2 == 0 else "test"
            out = E / f"{split}-soccer-{k[:6]}-1.npz"
            if out.exists():
                continue
            seq = grouped[k]
            start = min(seq)
            paths = []
            while start in seq and len(paths) < 36:
                paths.append(seq[start])
                start += 1
            if len(paths) < 4:
                print("too short", k, len(paths), flush=True)
                continue
            tasks = paths + [
                p[:-3] + "txt" for p in paths if p.startswith("data/visible/")
            ]
            assert all(p in files for p in tasks)
            list(pool.map(fetch, tasks))
            frames = []
            pts = []
            for p in paths:
                f = E / Path(p).name
                frames.append(
                    cv.resize(
                        cv.imread(str(f)), (512, 288), interpolation=cv.INTER_AREA
                    )
                )
                if p.startswith("data/visible/"):
                    label = f.with_suffix(".txt").read_text().split()
                    pts.append([float(label[1]) * 512, float(label[2]) * 288])
                else:
                    pts.append([-1, -1])
            np.savez(out, frames=frames, pts=pts, url=k)
            print(i, out.name, len(paths), flush=True)


if __name__ == "__main__":
    run()
