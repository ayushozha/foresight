"""Single-frame HD basketball detector. No remembered target or input scale."""

import json

import cv2 as cv
import numpy as np

from basketflow_data import ROOT
from hoopsfast import (
    SIDE,
    AcceleratedBasketballDetector,
    _infer,
    _keep,
    candidates,
    proposals,
)
from sprint_heat import net

MODEL = ROOT / "model.json"
MINIMUM = 0.015


def extra(im, specialist):
    """Two overlapping crops at higher scale preserve round balls and the center seam."""
    h, w = im.shape[:2]
    side = max(h, round(0.56 * w))
    data = []
    for offset in (0, max(0, w - side)):
        cut = im[:, offset : offset + side]
        sq = cv.copyMakeBorder(
            cut,
            0,
            side - h,
            0,
            side - cut.shape[1],
            cv.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        pred = _infer(specialist, cv.resize(sq, (SIDE, SIDE)))
        raw = pred[:5, pred[4] > MINIMUM].T
        for i in _keep(raw, MINIMUM)[:8]:
            x, y, bw, bh = raw[i, :4] * side / SIDE
            if x < cut.shape[1] and y < h:
                data.append([x + offset, y, bw, bh, raw[i, 4], -1])
    return np.asarray(data, float).reshape(-1, 6)


def appearance(im, rows):
    if not len(rows):
        return []
    h, w = im.shape[:2]
    features = []
    for x, y, bw, bh, c, s in rows:
        radius = max(2.0, 0.5 * (bw + bh))
        near = np.hypot(rows[:, 0] - x, rows[:, 1] - y) < 0.75 * radius
        support = rows[near & (rows[:, 5] != s), 4]
        size = min(max(h, w), max(4, round(1.6 * radius)))
        patch = cv.resize(cv.getRectSubPix(im, (size, size), (x, y)), (12, 12))
        core = patch[3:9, 3:9].reshape(-1, 3).astype(float) / 255
        b, g, r = core.mean(0)
        features.append(
            [
                c,
                np.log(max(0.001, c)),
                s == -1,
                s == 0,
                min(bw, bh) / max(1.0, bw, bh),
                support.max(initial=0),
                min(3, len(support)),
                np.log(radius / h),
                r - g,
                r - b,
                r,
                core.std(0).mean(),
            ]
        )
    return np.asarray(features, float)


def score(rows, attrs, fit):
    if not len(rows):
        return None
    if fit is None:
        values = rows[:, 4]
        threshold = 0.06
    else:
        values = 1 / (
            1 + np.exp(-np.clip(attrs @ np.asarray(fit["coef"]) + fit["bias"], -50, 50))
        )
        threshold = fit["threshold"]
    j = int(values.argmax())
    return (
        [float(rows[j, 0]), float(rows[j, 1]), float(values[j])]
        if values[j] >= threshold
        else None
    )


class Detector(AcceleratedBasketballDetector):
    """BGR input, original pixel coordinates out. Scores are not calibrated probabilities."""

    def __init__(self):
        super().__init__()
        self.model = json.loads(MODEL.read_text())

    def update(self, original, shift=(0, 0)):
        rows = (
            candidates(original, self.specialist, self.general)
            if self.accelerated
            else proposals(original)
        )
        if self.model["tiles"]:
            rows = np.vstack(
                [
                    rows,
                    extra(
                        original,
                        self.specialist if self.accelerated else net("../rematch/hoop"),
                    ),
                ]
            )
        fit = self.model["fit"]
        return score(rows, appearance(original, rows) if fit else None, fit)
