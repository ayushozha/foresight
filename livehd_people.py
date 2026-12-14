"""Supplementary tracking audit on the exact same football windows and frozen weights."""

import configparser
import csv
import json
from collections import Counter, defaultdict
from math import dist

import numpy as np
from scipy.optimize import linear_sum_assignment

import ballhd_data
import football_source
from livehd import HORIZONS, Stream, offsets
from livehd_audit import LOCK, ROOT, digest, frames, manifest, save, sources, windows

OUT = ROOT / "people"
RUN = ROOT / "run-football"
MIN_IOU = 0.5
RADIUS = 32


def matches(boxes, truth):
    """Assign each detected box at most once. Maximize matches then total IoU."""
    if not boxes or not truth:
        return {}

    def corners(a):
        p = a[:, :2]
        d = a[:, 2:] * 0.5
        return p - d, p + d, np.prod(a[:, 2:], axis=1)

    p, q, area = corners(
        np.array([[r[k] for k in ("x", "y", "w", "h")] for r in boxes])
    )
    x, y, size = corners(np.array(list(truth.values())))
    inter = np.maximum(0, np.minimum(y[:, None], q) - np.maximum(x[:, None], p)).prod(
        axis=2
    )
    iou = inter / (size[:, None] + area - inter + 1.0e-9)
    good = iou >= MIN_IOU
    ids = list(truth)
    ii, jj = linear_sum_assignment(good * (len(boxes) + 1 + iou), maximize=True)
    return {ids[i]: boxes[j] for i, j in zip(ii, jj, strict=True) if good[i, j]}


def compare(rows, labels, fps):
    c = Counter()
    prev = {}
    for i, (people, truth) in enumerate(zip(rows, labels, strict=True)):
        linked = matches(people, truth)
        c["frames"] += 1
        c["predicted"] += len(people)
        c["labeled"] += len(truth)
        c["matched"] += len(linked)
        for k in prev.keys() & linked.keys():
            c["consecutive"] += 1
            c["switch"] += int(prev[k]["id"] != linked[k]["id"])
        prev = linked
        for j, (h, step) in enumerate(zip(HORIZONS, offsets(fps), strict=True)):
            if i + step >= len(labels):
                continue
            end = labels[i + step]
            for k in truth.keys() & end.keys():
                c[f"n{h}"] += 1
                if k not in linked:
                    continue
                a = linked[k]
                p = a["x"], a["y"]
                target = end[k][:2]
                linear = [
                    u + v * h / 1000 for u, v in zip(p, a["velocity"], strict=True)
                ]
                c[f"linear{h}"] += int(dist(linear, target) <= RADIUS)
                c[f"hit{h}"] += int(dist(a["pred"][j], target) <= RADIUS)
    return c


def labels(r, z):
    clip = r["key"]
    path = OUT / (clip + ".txt")
    if not path.exists():
        path.write_bytes(football_source.files(z, [f"train/{clip}/gt/gt.txt"])[0])
    conf = configparser.ConfigParser(interpolation=None)
    conf.read([ballhd_data.ROOT / clip / f for f in ["gameinfo.ini", "seqinfo.ini"]])
    meta = conf["Sequence"]
    ids = {
        int(k.split("_")[-1])
        for k, v in meta.items()
        if k.startswith("trackletid_")
        and v.strip().startswith(("player ", "goalkeeper"))
    }
    sx = 1280 / int(meta["imwidth"])
    sy = 720 / int(meta["imheight"])
    out = defaultdict(dict)
    with path.open() as f:
        for line in csv.reader(f):
            i, k = map(int, line[:2])
            if k in ids:
                x, y, w, h = map(float, line[2:6])
                out[i][k] = [(x + w / 2) * sx, (y + h / 2) * sy, w * sx, h * sy]
    return [out[j] for j in range(r["start"], r["start"] + r["count"])]


def verify():
    assert manifest() == json.loads(LOCK.read_text())
    assert sources("football") == json.loads((RUN / "inputs.json").read_text())
    return dict(
        freeze=digest(LOCK),
        script=digest(__file__),
        inputs=digest(RUN / "inputs.json"),
        iou=MIN_IOU,
        radius=RADIUS,
        roles=["player", "goalkeeper"],
    )


def run():
    OUT.mkdir(exist_ok=True)
    file = OUT / "plan.json"
    if not file.exists():
        save(file, verify())
    assert verify() == json.loads(file.read_text())
    games = windows("football")
    for r in games:
        path = OUT / (r["key"] + ".json")
        if path.exists():
            continue
        engine = Stream(r["fps"])
        rows = [engine.step(im)["players"] for im in frames(r)]
        assert len(rows) == r["count"]
        save(path, rows)
        print("Players", r["key"], flush=True)
    assert verify() == json.loads(file.read_text())
    hashes = {r["key"]: digest(OUT / (r["key"] + ".json")) for r in games}
    commit = OUT / "predictions.json"
    if not commit.exists():
        save(commit, hashes)
    assert json.loads(commit.read_text()) == hashes
    z = ballhd_data.setup()
    total = Counter()
    per = defaultdict(Counter)
    for r in games:
        counts = compare(
            json.loads((OUT / (r["key"] + ".json")).read_text()), labels(r, z), r["fps"]
        )
        total.update(counts)
        per[r["game"]].update(counts)
    save(OUT / "report.json", dict(total=total, by_game=per))
    print(total)


if __name__ == "__main__":
    run()
