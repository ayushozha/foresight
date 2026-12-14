"""Alternating-order head-to-head run, accounting for every detector update."""

import json
import sys
from math import dist
from time import perf_counter

import cv2 as cv
import numpy as np

from ballfinal_data import ROOT as V3
from ballfinal_data import path_of
from ballhd_data import DEV, WINDOWS
from ballhd_data import ROOT as HD
from ballhd_train import H, W, labels
from ballrush_bench import OUT, build
from balltime_bench import summarize


def inputs(group):
    if group == "sequential":
        for clip in DEV:
            truth = labels(clip)
            for start in WINDOWS:
                for n in range(start, start + 16):
                    pts = truth[n]
                    yield (
                        clip,
                        n,
                        start,
                        HD / clip / f"{n:06d}.jpg",
                        (pts[pts[:, 0] >= 0] * [1280 / W, 720 / H]).tolist(),
                    )
    else:
        for n, r in enumerate(
            json.loads((V3 / "development.json").read_text())["rows"]
        ):
            yield r["game"], n, n, path_of(r["path"]), r["centers"]


def compare(winner):
    cv.setNumThreads(1)
    models = {m: build(m) for m in ["paths", winner]}
    for group in ("sequential", "stills"):
        collected = {m: [] for m in models}
        for i, (key, n, start, path, centers) in enumerate(inputs(group)):
            frame = cv.imread(str(path))
            h, w = frame.shape[:2]
            for name in list(models)[:: 1 if i % 2 else -1]:
                tracker = models[name]
                if n == start:
                    tracker.reset()
                t = perf_counter()
                r = tracker.update(frame)
                ms = (perf_counter() - t) * 1000
                point = [r[0] * 1280 / w, r[1] * 720 / h] if r else None
                err = (
                    min(dist(point, p) for p in centers) if centers and point else None
                )
                collected[name].append(
                    {
                        "clip": key,
                        "n": n,
                        "start": start,
                        "point": point,
                        "labeled": bool(centers),
                        "err": err,
                        "score": r[2] if r else None,
                        "ms": ms,
                        "mode": tracker.mode,
                    }
                )
        stats = {}
        for name, rows in collected.items():
            summary = summarize(rows)
            modes = sorted({r["mode"] for r in rows})
            summary["modes"] = {
                m: np.percentile(
                    [r["ms"] for r in rows if r["mode"] == m], [50, 95]
                ).tolist()
                for m in modes
            }
            summary["within20"] = sum(r["ms"] < 20 for r in rows)
            print(group, name, summary, flush=True)
            stats[name] = summary
        (OUT / f"paired-{winner}-{group}.json").write_text(
            json.dumps({"summary": stats, "rows": collected}, allow_nan=False)
        )


if __name__ == "__main__":
    compare(sys.argv[1])
