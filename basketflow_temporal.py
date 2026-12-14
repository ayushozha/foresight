"""Independent per-stream causal basketball detector; no manual or player inputs."""

import json

import numpy as np

from basketflow import appearance, extra
from basketflow_patch import PatchDetector, describe, probability
from basketflow_video_data import VIDEO
from hoopsfast import candidates, proposals
from sprint_heat import net

CONFIG = VIDEO / "choice.json"


def observe(detector, im):
    """Identical underlying outputs for base tracking and both appearance variants."""
    rows = (
        candidates(im, detector.specialist, detector.general)
        if detector.accelerated
        else proposals(im)
    )
    count = len(rows)
    high = extra(
        im, detector.specialist if detector.accelerated else net("../rematch/hoop")
    )
    rows = np.vstack((rows, high))
    desc = describe(im, rows, appearance(im, rows))
    p = probability(detector.patch, desc)
    return rows, count, p


class TemporalDetector(PatchDetector):
    """Blend visual and generic evidence before bounded optical flow association."""

    def __init__(self, strength=None):
        super().__init__()
        self.strength = (
            json.loads(CONFIG.read_text())["strength"] if strength is None else strength
        )

    def reset(self):
        super().reset()
        self.previous_rows = None

    def track(self, im, rows, n, p, shift):
        shift = np.asarray(shift, float)
        if self.prev is not None and self.prev.shape != im.shape[:2]:
            self.reset()
        ranked = rows.copy()
        if len(rows):
            # Prefer independent patch evidence while retaining the original
            # full-frame scores when the HD crop contains too little texture.
            original = np.where(np.arange(len(rows)) < n, rows[:, 4], 0)
            g = self.strength
            scores = (1 - g) * original + g * p
            # Causal, short-lived support from *all* last-frame detections.
            # Use the source-frame camera shift before comparing centres.
            if self.previous_rows is not None:
                old = self.previous_rows
                delta = rows[:, None, :2] - old[None, :, :2] - shift
                scale = im.shape[1] * 0.018 + rows[:, None, 2] * 0.7
                support = (
                    np.exp(-0.5 * np.sum(delta**2, axis=2) / (scale**2))
                    * old[None, :, 2]
                )
                scores *= 1 + support.max(axis=1)
            self.previous_rows = np.column_stack([rows[:, :2], np.maximum(p, original)])
            ranked[:, 4] = np.clip(scores, 0, 1)
        else:
            self.previous_rows = None
        # Parent applies velocity consistency, then at most two LK flow frames.
        return self.choose(im, ranked, shift)

    def update(self, original, shift=(0, 0)):
        return self.track(original, *observe(self, original), shift)
