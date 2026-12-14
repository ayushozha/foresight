"""Estimate short-term appearance and displacement statistics on game 4 train only."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from ballhd_data import DEV, EXTRA, ROOT, TRAIN, WINDOWS
from ballhd_train import H, W, labels

OUT = Path("results/ballpaths")
SIDES = (19, 39)


def fit():
    assert set(TRAIN).isdisjoint(DEV)
    pairs = []
    for clip in TRAIN:
        truth = labels(clip)
        for start, length in [(n, 16) for n in WINDOWS] + [(n, 6) for n in EXTRA]:
            history = []
            for n in range(start, start + length):
                pts = truth[n]
                pts = pts[pts[:, 0] >= 0]
                if len(pts) != 1:
                    history = []
                    continue
                center = pts[0]
                image = cv.imread(
                    str(ROOT / clip / f"{n:06d}.jpg"), cv.IMREAD_REDUCED_GRAYSCALE_2
                )
                assert image.shape == (H, W)
                patches = [
                    cv.getRectSubPix(image, (s, s), tuple(center)) for s in SIDES
                ]
                if history:
                    delta = center - history[-1][0]
                    accel = (
                        np.linalg.norm(delta - history[-1][1])
                        if len(history) >= 2
                        else None
                    )
                    corr = [
                        cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED).item()
                        for a, b in zip(patches, history[-1][2], strict=True)
                    ]
                    pairs.append([np.linalg.norm(delta), accel, *corr])
                else:
                    delta = np.zeros(2)
                history.append((center, delta, patches))
    metrics = {
        k: np.percentile(
            [r[i] for r in pairs if r[i] is not None], [5, 25, 50, 75, 95, 99]
        ).tolist()
        for i, k in enumerate(("travel", "change", "inner", "outer"))
    }
    data = {
        "clips": TRAIN,
        "pairs": len(pairs),
        "percentiles": [5, 25, 50, 75, 95, 99],
        **metrics,
    }
    print(data)
    (OUT / "fit.json").write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    fit()
