"""Causal ball localization on a rolling three-frame stack via ONNX Runtime."""

from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent / "results" / "ballhd"


class BallDetector:
    def __init__(
        self, model=ROOT / "model.onnx", threads=4, tracking=True, providers=None
    ):
        self.tracking = tracking
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(model), opts, providers=providers or ["CPUExecutionProvider"]
        )
        _, _, self.h, self.w = self.model.get_inputs()[0].shape
        self.reset()

    def reset(self):
        self.previous = None
        self.older = None
        self.point = None
        self.velocity = np.zeros(2)
        self.strength = 0.0
        self.gap = 0

    def logits(self, frame):
        image = cv.resize(frame, (self.w, self.h))
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        prev = self.previous if self.previous is not None else gray
        old = self.older if self.older is not None else prev
        self.older, self.previous = prev, gray
        planes = cv.split(image) + (prev, old)
        x = np.stack(planes).astype(np.float32)
        x *= 1 / 127.5
        x -= 1
        return self.infer(x[None])

    def infer(self, batch):
        return self.model.run(None, {"clip": batch})[0][0, 0]

    def locate(self, logits):
        peak = logits.max()
        weights = np.exp(logits - peak)
        y, x = divmod(int(logits.argmax()), logits.shape[1])
        i, j = max(y - 2, 0), max(x - 2, 0)
        patch = weights[i : y + 3, j : x + 3]
        mass = patch.sum()
        confidence = mass / (weights.sum() + np.exp(9.0 - float(peak)))
        px = j + np.dot(patch.sum(0), np.arange(patch.shape[1])) / mass
        py = i + np.dot(patch.sum(1), np.arange(patch.shape[0])) / mass
        return px * 4 + 1.5, py * 4 + 1.5, float(confidence)

    def update(self, frame, shift=None):
        """Estimate the ball in input pixels. Optional camera shift is in the same units."""
        scores = self.logits(frame)
        scale = np.array((frame.shape[1] / self.w, frame.shape[0] / self.h))
        pending = None
        if self.tracking and self.point is not None:
            if shift is None:
                small = [
                    cv.resize(g, (240, 135)).astype(np.float32)
                    for g in (self.older, self.previous)
                ]
                delta, quality = cv.phaseCorrelate(*small)
                shift = (
                    np.array(delta) * 4
                    if quality > 0.22 and np.linalg.norm(delta) < 15
                    else np.zeros(2)
                )
            else:
                shift = np.asarray(shift) / scale
            pending = self.point + self.velocity + shift
            # Bias a nearby measurement. Never report an extrapolation as a detection.
            y, x = np.ogrid[: scores.shape[0], : scores.shape[1]]
            d2 = (4 * x + 1.5 - pending[0]) ** 2 + (4 * y + 1.5 - pending[1]) ** 2
            radius = 15 + 7 * self.gap
            scores = scores + 4.0 * self.strength * np.exp(
                -d2.astype(np.float32) / (2 * radius * radius)
            )
        x, y, confidence = self.locate(scores)
        point = np.array([x, y])
        if self.tracking:
            if confidence < 0.08:
                if pending is not None and self.gap < 2:
                    self.point = pending
                    self.strength *= 0.6
                    self.gap += 1
                else:
                    self.point = None
                return None
            if pending is not None and np.linalg.norm(point - pending) < 40:
                self.velocity = 0.3 * self.velocity + 0.7 * (point - self.point - shift)
            else:
                self.velocity = np.zeros(2)
            self.point = point
            self.strength = min(1.0, 1.5 * confidence)
            self.gap = 0
        return (*map(float, point * scale), confidence)
