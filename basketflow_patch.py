"""One prespecified appearance challenger before any external images or labels."""

import json

import cv2 as cv
import numpy as np
from scipy.special import expit

from basketflow import Detector, appearance, extra
from basketflow_data import ROOT
from hoopsfast import candidates, proposals
from sprint_heat import net

PATCH = ROOT / "patch.json"
Y, X = np.mgrid[-11.5:12, -11.5:12].astype("f")
RAD = np.hypot(X, Y)
CORE = RAD <= 3.5
RING = (RAD > 5) & (RAD <= 9)
EDGE = (RAD > 3.5) & (RAD <= 6.5)


def describe(im, rows, attrs):
    data = []
    for row, base in zip(rows, attrs, strict=True):
        x, y, w, h = row[:4]
        diameter = max(3, (w + h) * 0.5)
        size = min(max(im.shape[:2]), round(diameter * 2.4))
        crop = cv.getRectSubPix(im, (size, size), (x, y))
        pic = cv.resize(crop, (24, 24), interpolation=cv.INTER_AREA).astype("f") / 255
        lum = cv.cvtColor(pic, cv.COLOR_BGR2GRAY)
        dx = cv.Sobel(lum, cv.CV_32F, 1, 0)
        dy = cv.Sobel(lum, cv.CV_32F, 0, 1)
        gradient = np.hypot(dx, dy)
        radial = np.abs(dx * X + dy * Y) / (RAD + 0.01)
        rgb = pic[CORE]
        outer = pic[RING]
        b, g, r = cv.split(pic)
        orange = (r - g) * 0.7 + (g - b) * 0.3
        contrast = rgb.mean(0) - outer.mean(0)
        data.append(
            [
                *base,
                *rgb.mean(0),
                *rgb.std(0),
                *contrast,
                *outer.std(0),
                gradient[CORE].mean(),
                gradient[RING].mean(),
                radial[EDGE].mean(),
                (radial[EDGE] / (gradient[EDGE] + 0.02)).mean(),
                orange[CORE].mean() - orange[RING].mean(),
                (orange[CORE] > 0.09).mean(),
                (orange[RING] > 0.09).mean(),
                np.log(max(1.0, diameter) / im.shape[0]),
                np.log(max(1.0, diameter) / im.shape[0]) ** 2,
            ]
        )
    return np.array(data, dtype="f")


def encode(model, X):
    forest = []
    for item in model.estimators_[:, 0]:
        t = item.tree_
        forest.append(
            [
                [
                    int(t.feature[i]),
                    float(t.threshold[i]),
                    int(t.children_left[i]),
                    int(t.children_right[i]),
                    float(t.value[i, 0, 0]) * model.learning_rate,
                ]
                for i in range(t.node_count)
            ]
        )
    return {
        "trees": forest,
        "intercept": float(model.init_.predict_log_proba(X[:1])[0] @ [-1, 1]),
    }


def probability(model, X):
    scores = []
    for row in X:
        value = model["intercept"]
        for tree in model["trees"]:
            i = 0
            while tree[i][0] >= 0:
                k, th, a, b, _ = tree[i]
                i = a if float(row[k]) <= th else b
            value += tree[i][-1]
        scores.append(value)
    return expit(scores)


def pick(rows, features, model):
    if not len(rows):
        return None
    scores = probability(model, features)
    i = int(np.argmax(scores))
    return (
        [float(rows[i][0]), float(rows[i][1]), float(scores[i])]
        if scores[i] >= 0.10
        else None
    )


class PatchDetector(Detector):
    def __init__(self):
        super().__init__()
        self.patch = json.loads(PATCH.read_text())

    def update(self, original, shift=(0, 0)):
        rows = (
            candidates(original, self.specialist, self.general)
            if self.accelerated
            else proposals(original)
        )
        tiles = extra(
            original, self.specialist if self.accelerated else net("../rematch/hoop")
        )
        rows = np.vstack((rows, tiles))
        return pick(
            rows, describe(original, rows, appearance(original, rows)), self.patch
        )
