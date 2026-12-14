"""Benchmark automatic ball detection only using the original training dev shard."""

import hashlib
import json
import time

import cv2 as cv
import numpy as np

from hoopsfast import GENERAL, HOOP, ROOT, AcceleratedBasketballDetector
from hoopsnext import MODEL, BasketballDetector
from sprint_data import D, sequence

DEV = D / "train-basket-5-1.npz"
OUTPUT = ROOT.parent / "hoopsfast"


def summarize(rows):
    ms = np.array([r["ms"] for r in rows])
    return dict(
        frames=len(rows),
        visible=sum(r["visible"] for r in rows),
        hits=sum(r["hit"] for r in rows),
        outputs=sum(r["point"] is not None for r in rows),
        fps=1000 / ms.mean(),
        median_ms=np.median(ms),
        p95_ms=np.percentile(ms, 95),
        within_budget=int((ms <= 1000 / 30).sum()),
    )


def measure(model, frames, points):
    model.reset()
    rows = []
    for im, t in zip(frames, points, strict=True):
        start = time.perf_counter()
        p = model.update(im)
        ms = 1000 * (time.perf_counter() - start)
        visible = bool(t[0] >= 0)
        err = (
            float(np.linalg.norm(np.array(p[:2]) * 512 / im.shape[1] - t))
            if visible and p
            else None
        )
        rows.append(
            dict(
                ms=ms,
                point=p,
                visible=visible,
                error=err,
                hit=err is not None and err <= 12.8,
            )
        )
    return rows


def run():
    OUTPUT.mkdir(exist_ok=True)
    cv.setNumThreads(1)
    frames, points = sequence(DEV)
    frames = frames[..., ::-1].copy()
    report = dict(
        files={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [DEV, MODEL, HOOP, GENERAL]
        },
        cold_ms={},
        runs={},
    )
    models = {}
    for key, ctor in [
        ("cpu", BasketballDetector),
        ("coreml", AcceleratedBasketballDetector),
    ]:
        t = time.perf_counter()
        model = ctor()
        model.update(frames[0])
        report["cold_ms"][key] = (time.perf_counter() - t) * 1000
        models[key] = model
    if not models["coreml"].accelerated:
        raise RuntimeError("CoreML unavailable")
    for label, images in [
        ("native", frames),
        ("upscaled1080", [cv.resize(f, (1920, 1080)) for f in frames]),
    ]:
        trials = {k: [] for k in models}
        for i in range(4):
            for k in list(models)[:: 1 if i % 2 == 0 else -1]:
                trials[k].append(measure(models[k], images, points))
        stats = {
            k: dict(
                first_run=summarize(rows[0]),
                all_passes=summarize(sum(rows, [])),
                runs=rows,
            )
            for k, rows in trials.items()
        }
        report["runs"][label] = stats
        for k, v in stats.items():
            print(label, k, v["first_run"], v["all_passes"], flush=True)
    (OUTPUT / "timing.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    run()
