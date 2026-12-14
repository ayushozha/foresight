"""Cricket specialist with causal, translation-corrected motion evidence.
The detector never emits an extrapolated point during a missed observation.
"""

import cv2 as cv
import numpy as np

from cricketfinal_data import ROOT
from cricketnext import MIN_SCORE
from cricketnext import CricketDetector as SingleFrame


class CricketDetector(SingleFrame):
    def __init__(self, model=ROOT / "model.onnx", threads=4):
        super().__init__(model=model, threads=threads)

    def reset(self):
        super().reset()
        self.gray = None
        self.last = None
        self.velocity = np.zeros(2)
        self.last_quality = 0.0

    def update(self, frame, shift=None):
        scores = self.logits(frame)
        scale = np.array([frame.shape[1] / self.w, frame.shape[0] / self.h])
        gray = cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (self.w, self.h))
        translation = np.zeros(2) if shift is None else np.asarray(shift) / scale
        if self.gray is not None:
            matrix = np.float32([[1, 0, translation[0]], [0, 1, translation[1]]])
            aligned = cv.warpAffine(
                self.gray, matrix, (self.w, self.h), borderMode=cv.BORDER_REPLICATE
            )
            delta = cv.absdiff(gray, aligned)
            if cv.mean(delta)[0] < 30:
                # Reward motion only where the local response exceeds the background.
                shape = (scores.shape[1], scores.shape[0])
                motion = cv.resize(delta, shape, interpolation=cv.INTER_AREA).astype(
                    np.float32
                )
                contrast = cv.GaussianBlur(motion, (3, 3), 0) - cv.blur(
                    motion, (13, 13)
                )
                scores = scores + np.clip(contrast / 25, 0, 1.6)
                if self.last is not None:
                    prior = self.last + self.velocity + translation
                    y, x = np.ogrid[: scores.shape[0], : scores.shape[1]]
                    d2 = (4 * x + 1.5 - prior[0]) ** 2 + (4 * y + 1.5 - prior[1]) ** 2
                    scores = scores + 3 * self.last_quality * np.exp(
                        -d2.astype(np.float32) / (2 * 21**2)
                    )
            else:
                self.last = None
        self.gray = gray
        x, y, confidence = self.locate(scores)
        if confidence < MIN_SCORE:
            self.last = None
            return None
        p = np.array([x, y])
        if self.last is not None and np.linalg.norm(p - self.last - translation) < 65:
            self.velocity = 0.6 * (p - self.last - translation) + 0.4 * self.velocity
        else:
            self.velocity = np.zeros(2)
        self.last = p
        self.last_quality = confidence
        return (*map(float, p * scale), confidence)
