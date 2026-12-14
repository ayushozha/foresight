"""Whole-window detector benchmark on held back development clips of training game 4."""

import itertools
import json
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from ballfinal import detector
from ballhd_data import DEV, ROOT, WINDOWS
from ballhd_train import H, W, labels
from ballscale import Refined

DEST = Path("results/balltime")


def model(key):
    if key == "guarded":
        return Refined(True)
    if key.startswith("distilled"):
        from balltime import Staggered

        return Staggered(guarded=key.endswith("guarded"), distilled=True)
    if key.startswith("stagger"):
        from balltime import Staggered

        return Staggered(guarded=key.endswith("guarded"))
    if key.startswith("adaptive"):
        from balltime import Adaptive

        return Adaptive(guarded=key.endswith("guarded"))
    return detector(key)


def run(key):
    tracker = model(key)
    rows = []
    for clip in DEV:
        truth = labels(clip)
        for start in WINDOWS:
            tracker.reset()
            for n in range(start, start + 16):
                im = cv.imread(str(ROOT / clip / f"{n:06d}.jpg"))
                assert im.shape[:2] == (1080, 1920)
                t = time.perf_counter()
                r = tracker.update(im)
                dt = (time.perf_counter() - t) * 1000
                pts = truth[n]
                pts = pts[pts[:, 0] >= 0] * [1280 / W, 720 / H]
                point = (
                    np.array(r[:2]) * [1280 / im.shape[1], 720 / im.shape[0]]
                    if r
                    else None
                )
                dist = (
                    float(np.linalg.norm(pts - point, axis=1).min())
                    if len(pts) and r
                    else None
                )
                rows.append(
                    {
                        "clip": clip,
                        "n": n,
                        "start": start,
                        "ms": dt,
                        "labeled": bool(len(pts)),
                        "point": point.tolist() if r else None,
                        "err": dist,
                        "score": r[2] if r else None,
                        "mode": getattr(tracker, "mode", "full"),
                    }
                )
    summary = summarize(rows)
    print(key, summary, flush=True)
    (DEST / (key.replace(":", "-") + ".json")).write_text(
        json.dumps({"summary": summary, "rows": rows})
    )


def summarize(rows):
    times = np.array([r["ms"] for r in rows])
    complete = [r for r in rows if r["labeled"]]
    labeled = len(complete)
    misses = sum(r["point"] is None for r in complete)
    counts = [
        sum(r["err"] is not None and r["err"] <= tol for r in complete)
        for tol in (8, 16, 32)
    ]
    pairs = [
        (r, s)
        for r, s in itertools.pairwise(complete)
        if s["n"] == r["n"] + 1 and s["start"] == r["start"] and s["clip"] == r["clip"]
    ]
    consistent = sum(
        all(a["err"] is not None and a["err"] <= 32 for a in pair) for pair in pairs
    )
    summary = {
        "frames": len(rows),
        "labeled": labeled,
        "hit8": counts[0],
        "hit16": counts[1],
        "hit32": counts[2],
        "missing": misses,
        "wrong": labeled - misses - counts[-1],
        "unverified": sum(not r["labeled"] and r["point"] is not None for r in rows),
        "pairs": len(pairs),
        "consistent": consistent,
        "mean_ms": np.mean(times),
        "p50p95": np.percentile(times, [50, 95]).tolist(),
        "fps": 1000 / np.mean(times),
        "deadline": int(np.sum(times <= 1000 / 30)),
        "full": sum(r["mode"] != "motion" for r in rows),
    }
    return summary


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key)
