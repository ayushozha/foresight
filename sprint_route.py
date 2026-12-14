"""Automatic view routing. Never use filenames or user-supplied sport at inference."""

import json
from functools import lru_cache
from time import perf_counter_ns

import cv2 as cv
import numpy as np

from sprint_ball import find
from sprint_compare import digest
from sprint_data import ROOT, D, sequence
from sprint_eval import score
from sprint_heat import detect
from sprint_motion import forecast, movement


def descriptor(im):
    small = cv.resize(im, (160, 90), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray, 45, 115)
    h = cv.cvtColor(small, cv.COLOR_BGR2HSV)
    # General court texture, line orientation, symmetry and color.
    gx = cv.Sobel(gray, cv.CV_32F, 1, 0)
    gy = cv.Sobel(gray, cv.CV_32F, 0, 1)
    theta = (np.arctan2(gy, gx) % np.pi * (18 / np.pi)).astype(int)
    bins = np.bincount(theta[edges > 0], minlength=19)
    patches = cv.resize(edges, (8, 6), interpolation=cv.INTER_AREA).ravel()
    color = cv.calcHist([h], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
    bright = cv.resize(
        cv.inRange(h, (0, 0, 170), (179, 65, 255)), (8, 6), interpolation=cv.INTER_AREA
    )
    return np.r_[
        patches,
        bins / 10,
        np.sqrt(color),
        bright.ravel(),
        np.mean(cv.absdiff(small, small[:, ::-1]), axis=(0, 1)),
    ]


def train():
    import joblib
    from sklearn.ensemble import ExtraTreesClassifier

    X = []
    y = []
    for p in [
        *sorted(D.glob("train*.npz")),
        *sorted((ROOT / "extra").glob("train*.npz")),
    ]:
        frames, _ = sequence(p)
        for im in frames[::3]:
            for f in (im, im[:, ::-1]):
                X.append(descriptor(f))
                y.append("soccer" in p.name)
    model = ExtraTreesClassifier(
        n_estimators=120, random_state=182, class_weight="balanced"
    ).fit(X, y)
    joblib.dump(model, ROOT / "view.joblib")


@lru_cache
def gate():
    import joblib

    return joblib.load(ROOT / "view.joblib")


def court(im):
    # Tennis has multiple long near-horizontal stripes and slanted sidelines on both sides.
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    stripes = cv.morphologyEx(g, cv.MORPH_TOPHAT, np.ones((7, 7), np.uint8))
    lines = cv.HoughLinesP(
        (stripes > 32).astype("uint8"),
        1,
        np.pi / 180,
        32,
        minLineLength=60,
        maxLineGap=9,
    )
    if lines is None:
        return False
    sides = set()
    levels = set()
    for x, y, u, v in lines.reshape(-1, 4):
        if abs(v - y) < 4 and u - x > 105 and 40 < y < 260:
            levels.add(round(y / 10))
        if abs(v - y) > 60 and 0.12 < abs((u - x) / (v - y)) < 0.85:
            if x < 230 and v < y:
                sides.add(-1)
            if x > 280 and v > y:
                sides.add(1)
    return len(sides) == 2 and len(levels) >= 2


def route(im, old, prior):
    field = not court(im) and bool(gate().predict([descriptor(im)])[0])
    p, c = (detect if field else find)(im, old, prior)
    return p, c, "Heatmap" if field else "Tree"


def run():
    train()
    report = json.loads((ROOT / "compare.json").read_text())
    m = json.loads((ROOT / "joint.json").read_text())
    times = []
    for row in report["results"]:
        p = (ROOT / "extra" if row["fresh"] else D) / (row["name"] + ".npz")
        assert digest(p) == row["digest"]
        frames, labels = sequence(p)
        hist = []
        shifts = []
        preds = []
        for i, x in enumerate(frames):
            start = perf_counter_ns()
            old = frames[max(i - 1, 0)]
            shifts.append(movement(old, x))
            point, c, source = route(x, old, hist[-1] if hist else None)
            if (
                point is None
                or hist
                and np.linalg.norm(np.subtract(hist[-1], point)) > 75
            ):
                hist = []
            if point is not None:
                hist.append(point)
            pred = (
                forecast(hist[-3:], shifts[-2:], m).tolist() if len(hist) >= 3 else None
            )
            times.append((perf_counter_ns() - start) / 1e6)
            preds.append(dict(p=point, pred=pred, camera=shifts[-1], source=source))
        row["auto"] = score(preds, labels, m)
        row["heatFrames"] = sum(q["source"] == "Heatmap" for q in preds)
    report["autoMs"] = np.percentile(times, [50, 95]).tolist()
    (ROOT / "routed.json").write_text(json.dumps(report))
    for sport in ["soccer", "basket", "tennis", "all"]:
        g = [r["auto"] for r in report["results"] if sport in ("all", r["sport"])]
        print(
            sport,
            sum(r["found"] for r in g),
            sum(r["wrong"] for r in g),
            [
                sum(r["errors"][h]["hits"] for r in g)
                for h in ["1", "3", "6", "12", "24"]
            ],
        )


if __name__ == "__main__":
    run()
