import json
from collections import Counter
from math import dist
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from cricketnext_eval import get_image, labels, measure, paths, split
from livehd_accel import LiveAdaptive


def verify():
    cv.setNumThreads(2)
    a = LiveAdaptive(30)
    stats = [Counter(), Counter()]
    d = []
    t = []
    changes = 0
    pred = json.loads(Path("results/cricketnext/predictions.json").read_text())["rows"]
    for row, p in zip(split("test"), pred, strict=True):
        im = get_image(row)
        a.kind = a.prev = a.last = a.cache = None
        a.index = 0
        a.detector.reset()
        a.cricket.reset()
        assert paths(row)[0].name == p["key"]
        now = perf_counter()
        q = a.locate(cv.resize(im, (1280, 720)), cv.resize(im, (512, 288)), im, [0, 0])[
            0
        ]
        t.append((perf_counter() - now) * 1000)
        old = p["adaptive"]["point"]
        if q is not None and old is not None:
            d.append(dist(q, old))
        if (q is None) != (old is None):
            changes += 1
        for v, x in zip(stats, [old, q]):
            v.update(measure(x, labels(row), 32))
    result = dict(
        scores=stats,
        detection_changes=changes,
        errors=np.percentile(d, [50, 95, 100]).tolist(),
        times_ms=np.percentile(t, [50, 95]).tolist(),
    )
    print(result)
    Path("results/livehd/accelerator.json").write_text(json.dumps(result))


if __name__ == "__main__":
    verify()
