"""Advisory current-position warnings only. Leaves the detector and predictor untouched."""

import json
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path("results/tracktrust")
MODEL = ROOT / "weights.json"
LIMIT = 0.7
KEYS = (
    "score",
    "scene",
    "margin",
    "certainty",
    "prior",
    "drift",
    "change",
    "distance",
    "fixed",
    "flat",
    "contrast",
    "appearance",
    "foreground",
)


@lru_cache
def weights():
    w = json.loads(MODEL.read_text())
    if tuple(w["features"]) != KEYS:
        raise ValueError("Incompatible calibration")
    return np.asarray(w["coef"]), w["bias"], w["blend"]


def patch(im, p):
    h, w = im.shape[:2]
    x, y = p * [w / 1280, h / 720]
    crop = cv.getRectSubPix(
        im,
        (max(7, round(35 * w / 1280)), max(7, round(35 * h / 720))),
        (float(x), float(y)),
    )
    return cv.resize(cv.cvtColor(crop, cv.COLOR_BGR2GRAY), (17, 17)).astype("float32")


class TrackTrust:
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = self.velocity = self.tile = self.last = None
        self.fixed = 0
        self.route = None

    def features(self, frame, row):
        ball = row.get("ball")
        scene = row.get("scene") or {}
        key = scene.get("label")
        if ball is None or not np.isfinite(ball).all() or key is None:
            self.reset()
            return None
        if row.get("frame") != self.last or self.route != key:
            self.reset()
        p = np.asarray(ball, dtype=float)
        shift = np.asarray(row.get("shift", [0.0, 0.0]))
        prior = self.previous is not None
        if prior:
            velocity = p - self.previous - shift
            change = (
                np.linalg.norm(velocity - self.velocity)
                if self.velocity is not None
                else 0.0
            )
            self.fixed = self.fixed + 1 if np.linalg.norm(p - self.previous) < 2 else 0
        else:
            velocity = None
            change = 0.0
        v = np.linalg.norm(velocity) if prior else 0.0
        tile = patch(frame, p)
        contrast = abs(float(tile[6:11, 6:11].mean() - tile.mean()))
        likeness = 0.0
        if prior:
            a = tile - tile.mean()
            b = self.tile - self.tile.mean()
            likeness = float((a * b).mean() / (1 + a.std() * b.std()))
        probs = np.asarray(sorted(scene["probabilities"].values()))
        entropy = -np.sum(probs * np.log(np.maximum(1e-8, probs))) / np.log(len(probs))
        self.previous, self.velocity, self.tile = p.copy(), velocity, tile
        self.last = row.get("frame", 0) + 1
        self.route = key
        return np.array(
            [
                np.clip(row["score"], 0, 1),
                probs[-1],
                probs[-1] - probs[-2],
                1 - entropy,
                float(prior),
                min(1, v / 50),
                min(1, change / 60),
                min(1, np.linalg.norm(shift) / 40),
                min(1, self.fixed / 5),
                min(1, tile.std() / 65),
                min(1, contrast / 65),
                likeness,
                min(1, float(np.mean(np.abs(tile - tile.mean()) > 40)) * 3),
            ],
            dtype=float,
        )

    def update(self, frame, row):
        x = self.features(frame, row)
        if x is None:
            why = (
                "No ball estimate"
                if row.get("ball") is None
                else "Missing scene evidence"
            )
            return dict(
                probability=None, warning=why, reasons=[why], status="unavailable"
            )
        coef, bias, blend = weights()
        p = float(1 / (1 + np.exp(-np.clip(x @ coef + bias, -30, 30))))
        return warning(x, float(x[0] + blend * (p - x[0])))


def warning(x, p):
    cues = dict(zip(KEYS, x, strict=True))
    reasons = []
    if cues["scene"] < 0.65 or cues["margin"] < 0.25:
        reasons.append("Sport uncertain")
    if cues["fixed"] >= 0.8 and p < LIMIT:
        reasons.append("Stationary candidate")
    if cues["change"] >= 0.8:
        reasons.append("Abrupt motion change")
    if cues["score"] < 0.3:
        reasons.append("Weak object score")
    warn = p < LIMIT or bool(reasons)
    if warn and not reasons:
        reasons.append("Low position reliability")
    return dict(
        probability=p,
        warning=" · ".join(reasons) or None,
        reasons=reasons,
        status="review" if warn else "ok",
    )
