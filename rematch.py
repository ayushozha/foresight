"""Post-train on training folds only. Freeze trajectories before human annotation."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from detect import boxes
from sprint_ball import find
from sprint_data import ROOT, D, sequence
from sprint_fit import HORIZONS, design, physics, samples
from sprint_heat import detect
from sprint_motion import forecast, movement
from sprint_route import court, route

OUT = ROOT.parent / "rematch"
MATCHES = {
    "soccer": [2, 117, 120],
    "basketball": [52, 230, 193],
    "tennis": [84, 206, 189],
}


def fit():
    real = [
        sequence(p)[1]
        for folder in (D, ROOT / "extra")
        for p in sorted(folder.glob("train-*.npz"))
    ]
    fast = [
        np.asarray(row["positions"])
        for row in json.loads((ROOT / "fast.json").read_text())
    ]
    demo = np.load(ROOT / "demo.npz")["tracks"]
    tracks, _ = physics(500000)
    rng = np.random.default_rng(24)
    m = json.loads((ROOT / "joint.json").read_text())
    params = []
    counts = []
    for h in HORIZONS:
        groups = [
            samples(real, h),
            samples(fast, h),
            samples(demo, h),
            tracks[:, [0, 1, 2, h + 2]],
        ]
        counts.append(list(map(len, groups)))
        z = np.concatenate(groups).astype(float)
        # Model localization jitter and occasional larger errors on measured inputs.
        z[:, :3] += rng.normal(size=z[:, :3].shape) * rng.choice(
            [0.4, 1.5, 3], (len(z), 1, 1), p=[0.5, 0.4, 0.1]
        )
        x = design(z[:, :3])
        y = z[:, 3] - z[:, 2]
        base = np.concatenate(
            [
                np.full(len(g), w / len(g))
                for g, w in zip(groups, [0.38, 0.17, 0.1, 0.35], strict=True)
            ]
        )
        w = base
        for _ in range(6):
            a = x.T * w
            beta = np.linalg.solve(a @ x + 0.005 * np.eye(x.shape[1]), a @ y)
            w = base / np.maximum(1, np.linalg.norm(y - x @ beta, axis=1) / (4 + h))
        params.append(beta.tolist())
    m.update(coef=params, train_counts=counts)
    for k in ("sensitivity", "bands"):
        m.pop(k, None)
    (OUT / "motion.json").write_text(json.dumps(m))
    print(counts, flush=True)


def locate(im, old, prior, objects):
    balls = [
        o
        for o in objects
        if o["kind"] == "ball" and o["conf"] >= 0.22 and max(o["w"], o["h"]) < 95
    ]
    if balls:
        o = max(balls, key=lambda o: o["conf"])
        return [o["x"] / 2.5, o["y"] / 2.5], o["conf"], "YOLO"
    p, c = detect(im, old, prior, "../rematch/balanced")
    if c < 0.16 or court(im):
        q, s = find(im, old, prior)
        if q is not None and (s > 0.38 or c < 0.10):
            return q, s, "Tree"
    return p, c, "Balanced"


FRESH = {
    "basketball": [46, 48, 49, 50, 259],
    "tennis": [240, 246, 269],
    "soccer": [301, 302, 303, 304],
}


def run(matches=FRESH, output="fresh.json", specialized=True):
    from rematch_specialist import specialist

    models = [
        json.loads(p.read_text()) for p in (ROOT / "joint.json", OUT / "motion.json")
    ]
    paths = [
        Path("rematch.py"),
        OUT / "motion.json",
        OUT / "balanced.onnx",
        ROOT / "heat.onnx",
        ROOT / "joint.json",
        ROOT / "ball.joblib",
        ROOT / "view.joblib",
        ROOT / "demo.npz",
        ROOT / "fast.json",
    ]
    if specialized:
        paths.extend([OUT / "hoop.onnx", Path("rematch_specialist.py")])
    data = {
        "freeze": {str(p): sha256(p.read_bytes()).hexdigest() for p in paths},
        "games": {},
    }
    for sport, ids in matches.items():
        for i in ids:
            f = OUT / f"m{i}.mp4"
            v = cv.VideoCapture(str(f))
            fps = v.get(5)
            start = min(round(2 * fps), int(v.get(7)) // 2)
            v.set(1, start - 5)
            rows = [[], []]
            past = None
            last = None
            hist = [[], []]
            camera = []
            pics = []
            for j in range(-5, 10):
                ok, x = v.read()
                assert ok, (i, j)
                frame = cv.resize(x, (1280, 720))
                im = cv.resize(frame, (512, 288), interpolation=cv.INTER_AREA)
                if past is None:
                    past = im
                t = perf_counter()
                objects = boxes(frame)
                camera.append(movement(past, im))
                common = perf_counter() - t
                for k, m in enumerate(models):
                    t = perf_counter()
                    prev = hist[k][-1] if hist[k] else None
                    point, conf, source = (
                        (
                            specialist(
                                frame,
                                last if last is not None else frame,
                                im,
                                past,
                                prev,
                                objects,
                            )
                            if specialized
                            else locate(im, past, prev, objects)
                        )
                        if k
                        else route(im, past, prev)
                    )
                    if (
                        point is None
                        or prev is not None
                        and np.linalg.norm(np.subtract(prev, point)) > 75
                    ):
                        hist[k].clear()
                    if point is not None:
                        hist[k].append(point)
                    pred = (
                        forecast(hist[k][-3:], camera[-2:], m).tolist()
                        if len(hist[k]) >= 3
                        else None
                    )
                    if j >= 0:
                        rows[k].append(
                            dict(
                                p=point,
                                pred=pred,
                                camera=camera[-1],
                                source=source,
                                ms=(perf_counter() - t + common) * 1000,
                            )
                        )
                last = frame
                past = im
                if j >= 0:
                    pics.append(cv.resize(x, (384, 216), interpolation=cv.INTER_AREA))
            v.release()
            data["games"][str(i)] = dict(
                sport=sport,
                url=f.with_suffix(".url").read_text().strip(),
                start=start,
                fps=fps,
                rows=rows,
                sha=sha256(f.read_bytes()).hexdigest(),
            )
            cv.imwrite(
                str(OUT / f"frames{i}.png"),
                np.vstack([np.hstack(pics[j : j + 2]) for j in range(0, 10, 2)]),
            )
    with (OUT / output).open("x") as f:
        json.dump(data, f)


if __name__ == "__main__":
    run()
