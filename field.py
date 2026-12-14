"""Train four scalar coefficients on simulated positions. Forecast without seeing reference frames."""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from horizon import ROOT as TEACHER
from horizon import TIMES
from scene_rollouts import CUT, ROOT

# Start and end torso markers at frames 5 and 10 of each tennis clip.
TENNIS = {
    50: ([[107, 166], [221, 40]], [[109, 166], [222, 40]]),
    51: ([[218, 145], [146, 35]], [[219, 145], [145, 35]]),
    52: ([[164, 137], [257, 43]], [[165, 139], [257, 44]]),
    53: ([[256, 165], [197, 45]], [[244, 166], [199, 45]]),
    54: ([[285, 162], [183, 58]], [[294, 161], [191, 58]]),
    55: ([[122, 168], [195, 39]], [[108, 171], [192, 38]]),
}
POINTS = [
    [827, 599],
    [894, 575],
    [809, 509],
    [807, 490],
    [1082, 445],
    [634, 452],
    [375, 488],
    [247, 516],
    [435, 423],
    [165, 367],
    [240, 354],
    [528, 302],
    [606, 264],
    [685, 328],
    [744, 220],
    [801, 257],
    [870, 289],
    [908, 318],
    [844, 311],
    [258, 222],
    [643, 166],
    [524, 267],
    [1250, 565],
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fit():
    ratios = [[] for _ in TIMES]
    hashes = []
    for n in [
        *(f"sport{i}" for i in range(2, 9)),
        "sport22",
        "sport23",
        "new140",
        "sport38",
    ]:
        d = TEACHER / n
        s = json.loads((d / "seed.json").read_text())
        hashes.append(s["sha256"])
        for i, r in enumerate(json.loads((d / "locked.json").read_text())):
            if r["pan"] is None:
                continue
            step = np.array(s["velocity"]) * r["t"]
            ratios[i].append(
                float((np.array(r["pan"]) - s["center"]) @ step / max(1.0, step @ step))
            )
    return dict(gains=[float(np.median(x)) for x in ratios], train=hashes, times=TIMES)


def freeze():
    model = fit()
    test = {}
    for n, (a, b) in TENNIS.items():
        path = Path(f"clips/sport{n}.mp4")
        fps = cv.VideoCapture(str(path)).get(5)
        b = np.array(b)
        v = (b - a) * fps / 5
        calls = []
        for i, t in enumerate(TIMES):
            if t < 0.25:
                continue
            calls.append(
                dict(
                    t=t,
                    frame=CUT + round(t * fps),
                    velocity=(b + v * t).tolist(),
                    hold=b.tolist(),
                    student=(b + v * t * model["gains"][i]).tolist(),
                )
            )
        test[n] = dict(
            sha=sha(path), calls=calls, source=path.with_suffix(".url").read_text()
        )
    assert not set(model["train"]) & {r["sha"] for r in test.values()}
    assert len(set(r["sha"] for r in test.values())) == len(test)
    with (ROOT / "locked.json").open("x") as f:
        json.dump(
            dict(
                model=model,
                test=test,
                tolerance=8,
                unit="400 x 224",
                source=sha(Path(__file__)),
            ),
            f,
            indent=2,
        )


def track(old, new, points):
    # Pyramidal Lucas-Kanade with forward/backward consistency and patch error gates.
    a = np.asarray(points, np.float32).reshape(-1, 1, 2)
    opts = dict(winSize=(21, 21), maxLevel=3)
    b, ok, cost = cv.calcOpticalFlowPyrLK(old, new, a, None, **opts)
    back, rev, _ = cv.calcOpticalFlowPyrLK(new, old, b, None, **opts)
    good = (
        (ok * rev).ravel().astype(bool)
        & (np.linalg.norm(a - back, axis=2).ravel() < 2.5)
        & (cost.ravel() < 40)
    )
    return [p.tolist() if keep else None for p, keep in zip(b[:, 0], good, strict=True)]


def paths(video):
    v = cv.VideoCapture(str(video))
    rows = []
    points = POINTS
    old = None
    for _ in range(49):
        ok, f = v.read()
        if not ok:
            break
        f = cv.resize(f, (1280, 720))
        g = cv.cvtColor(f, cv.COLOR_BGR2GRAY)
        if old is not None:
            active = [p for p in points if p is not None]
            if active:
                new = iter(track(old, g, active))
                points = [next(new) if p is not None else None for p in points]
        old = g
        rows.append(points)
    return rows


if __name__ == "__main__":
    freeze()
