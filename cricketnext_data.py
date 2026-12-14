"""Source-disjoint file groups for a cricket detector trained without previous test data.
All videos named N_mp4 (numbered practice) reserved by source. Other datasets
and Frame*.jpg files never enter the plan. Remove horizontal augmentation variants
by keeping the lexicographically first path for each original numeric ID.
"""

import hashlib
import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent / "results/cricketnext"
REPO = "redhammer000/Ball_Tracking"
SHA = "1bfb59251b9a35e71ed3b2b5c101210644531d81"
MANIFEST = ROOT / "plan.json"
LOCAL = threading.local()


def group(source):
    if source == "img_":
        return "test"
    if source == "ball_img_" or source == "sidearm3_mp4-":
        return "train"
    k = int(source.split("_")[0])
    if k <= 11:
        return "train"
    if k <= 18:
        return "dev"
    return "test"


def plan():
    tree = json.loads((ROOT / "redhammer000.json").read_text())
    if tree["sha"] != SHA or tree["truncated"]:
        raise ValueError("Invalid Git tree")
    files = {k["path"]: k for k in tree["tree"]}
    selected = {}
    for name in sorted(files):
        if "/images/" not in name:
            continue
        m = re.fullmatch(
            r"((?:sidearm3|\d+)_mp4-|ball_img_|img_)(\d+)_jpg\.rf\.[a-f0-9]+\.jpg",
            Path(name).name,
        )
        if not m:
            continue
        source = m[1]
        idx = int(m[2])
        label = name.replace("/images/", "/labels/")[:-3] + "txt"
        if not files[label]["size"]:
            raise ValueError("Empty label")
        selected.setdefault(
            (source, idx),
            {
                "source": source,
                "index": idx,
                "split": group(source),
                "paths": [
                    {"path": p, "sha": files[p]["sha"], "size": files[p]["size"]}
                    for p in (name, label)
                ],
            },
        )
    rows = [selected[k] for k in sorted(selected)]
    if len(rows) != sum(
        len({r["index"] for r in rows if r["source"] == s})
        for s in {r["source"] for r in rows}
    ):
        raise ValueError("Duplicate")
    d = {
        "repo": REPO,
        "revision": SHA,
        "label_class": 0,
        "policy": "All unique numbered drill source frames. Training 1,4,5,9,10,11, sidearm3 and ball_img. Validation 12,18. Holdout 19,20,23,28 and img. Numeric frame indices can have gaps and augmentations are flipped. Evaluate each as independent detection and no temporal inference. Every eligible source and all labeled locations retained. Wrong estimates and missing outputs count as misses. No labels available for unseen generator pretraining or match identity.",
        "hit_radius_720p": 32,
        "source": "https://universe.roboflow.com/cricket-ball-tracking-dataset/cricket-dataset-z2wkt/dataset/4",
        "rows": rows,
    }
    if MANIFEST.exists():
        if d != json.loads(MANIFEST.read_text()):
            raise ValueError("Frozen plan changed")
    else:
        with MANIFEST.open("x") as f:
            json.dump(d, f, indent=1)
    return rows


def paths(r):
    return [
        ROOT / r["split"] / f"{r['source']}{r['index']}.{ext}" for ext in ("jpg", "txt")
    ]


def valid(data, record):
    return (
        len(data) == record["size"]
        and hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        == record["sha"]
    )


def get(args):
    dest, entry = args
    if dest.exists() and valid(dest.read_bytes(), entry):
        return
    if not hasattr(LOCAL, "s"):
        LOCAL.s = requests.Session()
    for i in range(4):
        try:
            url = f"https://raw.githubusercontent.com/{REPO}/{SHA}/" + entry["path"]
            r = LOCAL.s.get(url, timeout=20)
            r.raise_for_status()
            if not valid(r.content, entry):
                raise ValueError(f"Upstream file changed {dest.name}")
            dest.write_bytes(r.content)
            return
        except Exception:
            if i == 3:
                raise
            time.sleep(2**i)


def fetch():
    tasks = plan()
    print(
        Counter(r["split"] for r in tasks),
        sum(p["size"] for r in tasks for p in r["paths"]),
        flush=True,
    )
    with ThreadPoolExecutor(8) as pool:
        for split in ("train", "dev", "test"):
            (ROOT / split).mkdir(exist_ok=True)
            records = [r for r in tasks if r["split"] == split]
            for n, _ in enumerate(
                pool.map(
                    get,
                    [
                        pair
                        for r in records
                        for pair in zip(paths(r), r["paths"], strict=True)
                    ],
                )
            ):
                if n % 200 == 0:
                    print(split, n, flush=True)
            print(split, "complete", flush=True)


if __name__ == "__main__":
    fetch()
