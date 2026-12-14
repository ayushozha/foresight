"""Basketball proposals from YOLO11 sports ball and YOLOv8 basketball heads."""

import json
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from detect import boxes
from sprint_heat import net

ROOT = Path("results/hoopsnext")
MODEL = ROOT / "final.json"
SIDE = 640
VIEWS = ((0, 0, SIDE, 360), (96, 378, 448, 252))


def proposals(im):
    """Pack two independent scales in one forward pass. Recover original pixels."""
    h, w = im.shape[:2]
    data = np.full((SIDE, SIDE, 3), 114, np.uint8)
    for x, y, a, b in VIEWS:
        data[y : y + b, x : x + a] = cv.resize(im, (a, b))
    m = net("../rematch/hoop")
    out = m.run(
        None, {m.get_inputs()[0].name: cv.dnn.blobFromImage(data, 1 / 255, swapRB=True)}
    )[0][0]
    records = []
    for x, y, a, b in VIEWS:
        ok = (
            (out[4] > 0.015)
            & (out[0] >= x)
            & (out[0] < x + a)
            & (out[1] >= y)
            & (out[1] < y + b)
        )
        raw = out[:5, ok].T
        if not len(raw):
            continue
        rect = raw[:, :4].copy()
        rect[:, :2] -= 0.5 * rect[:, 2:]
        for i in cv.dnn.NMSBoxes(rect.tolist(), raw[:, 4].tolist(), 0.015, 0.45)[:5]:
            u, v, bw, bh, c = raw[i].tolist()
            records.append(
                [(u - x) * w / a, (v - y) * h / b, bw * w / a, bh * h / b, c, a]
            )
    # Retain large nearby balls rather than using a fixed maximum diameter.
    records.extend(
        [o["x"], o["y"], o["w"], o["h"], o["conf"], 0]
        for o in boxes(im, 512)
        if o["kind"] == "ball" and o["x"] < w and o["y"] < h
    )
    return np.array(records, dtype=float).reshape(-1, 6)


def features(im, candidates):
    data = []
    for x, y, bw, bh, c, s in candidates:
        agree = 0.0
        for u, v, _, _, q, t in candidates:
            if t != s and np.hypot(u - x, v - y) < 0.6 * max(bw, bh):
                agree = max(agree, q)
        patch = cv.getRectSubPix(
            im, (max(1, round(0.48 * bw)), max(1, round(0.48 * bh))), (x, y)
        )
        b, g, r = cv.mean(patch)[:3]
        data.append([c, agree, min(bw, bh) / max(bw, bh), (r - b) / 255, (r - g) / 255])
    return np.array(data).reshape(-1, 5)


@lru_cache
def weights():
    return np.array(json.loads(MODEL.read_text())["weights"])


class BasketballDetector:
    def __init__(self, coef=None):
        self.coef = weights() if coef is None else coef
        self.reset()

    def reset(self):
        self.point = None
        self.velocity = np.zeros(2)
        self.prev = None
        self.misses = 0
        self.quality = 0.0

    def update(self, original, shift=(0, 0)):
        return self.choose(original, proposals(original), np.asarray(shift))

    def choose(self, im, candidates, shift):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        if self.prev is not None and self.prev.shape != gray.shape:
            self.reset()
        p = None
        quality = 0.0
        if len(candidates):
            score = candidates[:, 4]
            refinement = features(im, candidates) @ self.coef[:-1] + self.coef[-1]
            priority = score * np.exp(0.7 * np.tanh(refinement))
            if self.point is not None:
                predicted = self.point + shift + self.velocity
                dist = np.linalg.norm(candidates[:, :2] - predicted, axis=1)
                priority *= 1 + 2 * np.exp(
                    -0.5 * (dist / (0.044 * im.shape[1] + 0.3 * candidates[:, 2])) ** 2
                )
            k = priority.argmax()
            if score[k] >= 0.06:
                p = candidates[k, :2]
                quality = float(score[k])
        if p is None and self.point is not None and self.misses < 2:
            # Track briefly through low confidence, checking the inverse flow.
            start = self.point.astype(np.float32).reshape(1, 1, 2)
            end, ok, err = cv.calcOpticalFlowPyrLK(self.prev, gray, start, None)
            if ok.item() and err.item() < 24:
                back, valid, _ = cv.calcOpticalFlowPyrLK(gray, self.prev, end, None)
                if (
                    valid.item()
                    and np.linalg.norm(back - start) < 1.25
                    and (end >= 0).all()
                    and (end.ravel() < gray.shape[::-1]).all()
                ):
                    p = end.ravel()
                    quality = self.quality * 0.65
                    self.misses += 1
        else:
            self.misses = 0
        if p is None:
            self.reset()
            return None
        if self.point is not None:
            self.velocity = 0.55 * (p - self.point - shift) + 0.2 * self.velocity
        self.prev, self.point, self.quality = gray, p, quality
        return float(p[0]), float(p[1]), quality
