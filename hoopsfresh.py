"""Blind replay on the LaSOT basketball category. No target hints or state sharing."""

import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from hoopsfresh_data import COUNT, FPS, PLAN, ROOT, SPLIT
from live_unified import Unified
from livehd import SIZE, Stream
from livehd_audit import digest, measure, save
from unified_audit import DEST, verify

MODELS = (Stream, Unified)
LOCK = ROOT / "lock.json"


def folder(i):
    return ROOT / f"basketball-{i}"


def imgs(i):
    return [folder(i) / "img" / f"{j:08d}.jpg" for j in range(1, COUNT + 1)]


def seal():
    verify()
    assert json.loads((ROOT / "selection.json").read_text()) == json.loads(
        json.dumps(PLAN)
    )
    files = [
        DEST / "freeze.json",
        ROOT / "selection.json",
        ROOT / "index.bin",
        ROOT / "overlap.json",
        Path(__file__),
        Path("hoopsfresh_overlap.py"),
        Path("hoopsfresh_data.py"),
    ]
    for i in SPLIT:
        files.extend(imgs(i))
        files.extend(sorted(folder(i).glob("*.txt")))
    hashes = {str(p): digest(p) for p in files}
    if not LOCK.exists():
        save(LOCK, hashes)
    assert hashes == json.loads(LOCK.read_text())


def truth(i):
    d = folder(i)
    b = np.loadtxt(d / "groundtruth.txt", delimiter=",")
    o, v = (
        np.loadtxt(d / name, delimiter=",").ravel()
        for name in ["full_occlusion.txt", "out_of_view.txt"]
    )
    assert len(b) == len(o) == len(v) >= COUNT
    labels = []
    for j, p in enumerate(imgs(i)):
        height, width = cv.imread(str(p)).shape[:2]
        x, y, w, h = b[j]
        labels.append(
            {}
            if o[j] or v[j] or w <= 0 or h <= 0
            else {
                "target": [
                    (x + w * 0.5) * SIZE[0] / width,
                    (y + h * 0.5) * SIZE[1] / height,
                ]
            }
        )
    return labels


def pred(cls, i):
    return ROOT / f"{cls.__name__}-{i}.json"


def run():
    seal()
    outputs = {}
    for cls in MODELS:
        for i in SPLIT:
            path = pred(cls, i)
            if not path.exists():
                stream = cls(FPS)
                rows = []
                for p in imgs(i):
                    out = stream.step(cv.imread(str(p)))
                    row = {
                        k: out[k] for k in ("ball", "score", "source", "ms", "frame")
                    }
                    row["variants"] = (
                        out["forecast"]["variants"] if out["forecast"] else {}
                    )
                    rows.append(row)
                save(path, rows)
                print(path, len(rows), flush=True)
            outputs[str(path)] = digest(path)
    seal()
    commit = ROOT / "commit.json"
    record = {"lock": digest(LOCK), "outputs": outputs}
    if not commit.exists():
        save(commit, record)
    assert json.loads(commit.read_text()) == record
    return score()


def score():
    report = {}
    for cls in MODELS:
        by = {}
        total = Counter()
        routes = Counter()
        for i in SPLIT:
            rows = json.loads(pred(cls, i).read_text())
            assert len(rows) == COUNT
            by[str(i)] = measure(rows, truth(i), FPS, 32)
            total.update(by[str(i)])
            routes.update(r["source"] for r in rows)
        report[cls.__name__] = {"total": total, "clips": by, "routes": routes}
        print(cls.__name__, total, flush=True)
    return report


if __name__ == "__main__":
    result = run()
    save(ROOT / "report.json", result)
