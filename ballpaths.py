"""Causal candidate association using local image measurements and global motion cues."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from ballhd import ROOT as HD
from ballhd_light import ExposureDetector
from ballscale_patches import peaks
from balltime import Staggered

OUT = Path(__file__).resolve().parent / "results" / "ballpaths"
SIZES = (19, 39)
VARIANTS = ("paths", "dual", "large")


def correspondence(previous, current, origin, target, radius, sigma):
    """Require both an object and its local surroundings to move consistently."""
    surfaces = []
    for side in SIZES:
        search = side + 2 * radius
        patch = cv.getRectSubPix(previous, (side, side), tuple(origin))
        if patch.std() < 3:
            return None
        region = cv.getRectSubPix(current, (search, search), tuple(target))
        surfaces.append(cv.matchTemplate(region, patch, cv.TM_CCOEFF_NORMED))
    evidence = np.minimum(*surfaces)
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    prior = (xx**2 + yy**2) / (2 * sigma**2)
    y, x = np.unravel_index(np.argmax(evidence - 0.08 * prior), evidence.shape)
    point = target + np.array([x - radius, y - radius])
    if np.any(point < 0) or np.any(point >= current.shape[::-1]):
        return None
    return point, float(evidence[y, x])


class Paths(Staggered):
    def __init__(self, variant="paths"):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__(guarded=True)
        self.variant = variant
        self.second = (
            None
            if variant == "paths"
            else ExposureDetector(
                HD / "diverse.onnx" if variant == "dual" else OUT / "diverse720.onnx"
            )
        )
        fit = json.loads((OUT / "fit.json").read_text())
        self.radius = int(np.ceil(fit["travel"][-1]))
        self.sigma = fit["change"][-2]
        self.low = min(fit["inner"][1], fit["outer"][1])
        self.strong = min(fit["inner"][3], fit["outer"][3])

    def reset(self):
        super().reset()
        self.paths = []
        self.candidate = None
        if getattr(self, "second", None) is not None:
            self.second.reset()

    def logits(self, frame):
        z = super().logits(frame)
        if self.second is not None:
            extra = self.second.logits(frame)
            if extra.shape != z.shape:
                extra = cv.resize(extra, z.shape[::-1])
            z = (z + extra) * 0.5
        # Cache independent current-frame alternatives before injecting any temporal evidence.
        xy, values = peaks(z, 4)
        self.candidate = [
            (p * 4 + 1.5, float(value)) for p, value in zip(xy, values, strict=True)
        ]
        for origin, velocity, prob, age in self.paths:
            match = correspondence(
                self.older,
                self.previous,
                origin,
                origin + velocity,
                self.radius,
                self.sigma,
            )
            if match is None:
                continue
            point, similarity = match
            weight = (
                float(np.clip((similarity - self.low) / (self.strong - self.low), 0, 1))
                * prob
            )
            if weight <= 0:
                continue
            px, py = (point - 1.5) / 4
            u, v = round(px), round(py)
            x0, x1 = max(0, u - 3), min(z.shape[1], u + 4)
            y0, y1 = max(0, v - 3), min(z.shape[0], v + 4)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            d2 = (xx - px) ** 2 + (yy - py) ** 2
            patch = z[y0:y1, x0:x1]
            patch += 4 * weight * np.exp(-d2 / 3)
            # A short-lived visual match may bridge ambiguous heatmaps. Never coast on velocity.
            if age < 5 and weight > 0.65:
                np.maximum(patch, 9 + 4 * weight - d2 / 2, out=patch)
        return z

    def update(self, frame, shift=None):
        result = super().update(frame, shift)
        new = []
        if result is not None:
            position = self.point.copy()
            previous = self.paths[0] if self.paths else None
            linked = (
                previous is not None
                and np.linalg.norm(position - previous[0] - previous[1]) < self.radius
            )
            vel = (
                (position - previous[0]) * 0.7 + previous[1] * 0.3
                if linked
                else np.zeros(2)
            )
            observed = any(
                np.linalg.norm(p - position) < self.sigma and s >= 9
                for p, s in self.candidate
            )
            age = previous[3] + 1 if linked and not observed else 0
            new.append((position, vel, self.strength, age))
        for p, score in self.candidate:
            if not new or np.linalg.norm(p - new[0][0]) >= self.sigma:
                new.append((p, np.zeros(2), 0.6 / (1 + np.exp(9 - score)), 0))
        self.paths = new
        return result
