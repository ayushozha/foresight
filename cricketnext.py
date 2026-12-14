"""Cricket-specific single-frame detector. Motion forecasting remains separate."""

from pathlib import Path

import cv2 as cv
import numpy as np

from ballhd import BallDetector

ROOT = Path(__file__).resolve().parent / "results/cricketnext"
MIN_SCORE = 0.08


class CricketDetector(BallDetector):
    def __init__(self, model=ROOT / "model.onnx", threads=4):
        super().__init__(model=model, threads=threads, tracking=False)

    def logits(self, frame):
        x = cv.resize(frame, (self.w, self.h)).transpose(2, 0, 1).astype(np.float32)
        return self.infer((x / 127.5 - 1)[None])

    def update(self, frame, shift=None):
        """Return x,y,uncalibrated spatial confidence in the source image, or None."""
        p = super().update(frame)
        return p if p is not None and p[2] >= MIN_SCORE else None
