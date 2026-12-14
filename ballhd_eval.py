"""Measure all configured development frames, including cold starts."""

import json
import sys
import time

import cv2 as cv
import numpy as np

from ballhd import BallDetector
from ballhd_data import DEV, ROOT, WINDOWS
from ballhd_light import EnsembleDetector, ExposureDetector
from ballhd_train import H, W, labels


def evaluate(name, calibrated=False):
    tracker = (
        EnsembleDetector()
        if name == "ensemble"
        else (ExposureDetector if calibrated else BallDetector)(ROOT / (name + ".onnx"))
    )
    if calibrated:
        name += "-lit"
    stats = []
    for clip in DEV:
        truth = labels(clip)
        rows = []
        for start in WINDOWS:
            tracker.reset()
            for n in range(start, start + 16):
                im = cv.imread(str(ROOT / clip / f"{n:06d}.jpg"))
                t = time.perf_counter()
                r = tracker.update(im)
                dt = (time.perf_counter() - t) * 1000
                pts = truth[n]
                pts = pts[pts[:, 0] >= 0] * [1280 / W, 720 / H]
                err = None
                if len(pts):
                    err = (
                        1e5
                        if r is None
                        else float(
                            np.linalg.norm(
                                pts
                                - np.array(r[:2])
                                * [1280 / im.shape[1], 720 / im.shape[0]],
                                axis=1,
                            ).min()
                        )
                    )
                rows.append((n, dt, r[2] if r else 0, err))
        stats.extend(rows)
        print(
            clip,
            sum(e is not None and e <= 32 for _, _, _, e in rows),
            sum(e is not None for _, _, _, e in rows),
            flush=True,
        )
    print("latency ms", np.percentile([r[1] for r in stats], [50, 90, 95, 99]))
    errors = [e for _, _, _, e in stats if e is not None]
    print(
        "at 8,16,32",
        [(t, sum(e <= t for e in errors), len(errors)) for t in [8, 16, 32]],
        flush=True,
    )
    print(
        "confidence correct / incorrect / unlabeled",
        [
            [round(float(np.mean(g)), 3), len(g)]
            for g in (
                [p for _, _, p, e in stats if e is not None and e <= 32],
                [p for _, _, p, e in stats if e is not None and e > 32],
                [p for _, _, p, e in stats if e is None],
            )
        ],
    )
    (ROOT / (name + ".dev.json")).write_text(json.dumps(stats))


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
