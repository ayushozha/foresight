"""Candidate reranking and center refinement at the current frame."""

import cv2 as cv
import numpy as np
import onnxruntime as ort

from ballfinal import Joint
from ballscale_patches import COUNT, REF, ROOT, crop, peaks, tensor


class Refined(Joint):
    def __init__(self, guarded=False):
        super().__init__("expanded")
        self.guarded = guarded
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self.ranker = ort.InferenceSession(
            str(ROOT / "ranker.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.current = None

    def update(self, frame, shift=None):
        self.current = frame
        try:
            return super().update(frame, shift)
        finally:
            self.current = None

    def locate(self, logits):
        baseline = super().locate(logits)
        if self.guarded and baseline[2] >= 0.8:
            return baseline
        xy, primary = peaks(logits, COUNT)
        if not len(xy):
            return baseline
        scale = REF / [self.w, self.h]
        coords = (xy * 4 + 1.5) * scale
        frame = cv.resize(self.current, (1280, 720))
        views = [crop(frame, point) for point in coords]
        views.extend([views[-1]] * (COUNT - len(views)))
        secondary = self.ranker.run(None, {"patches": tensor(views)})[0][: len(xy)]
        # Correct the sampling odds (24 positive, 40 negative per training batch).
        # Temper likelihoods because both models see the same image.
        fused = primary + 0.5 * (secondary[:, 0] + np.log(40 / 24))
        best = int(np.argmax(fused))
        strength = np.exp(fused - fused[best])
        confidence = 1.0 / (strength.sum() + np.exp(9.0 - fused[best]))
        correction = 12 * np.clip(secondary[best, 1:], -1.0, 1.0)
        x, y = np.clip((coords[best] + correction) / scale, 0, [self.w - 1, self.h - 1])
        return float(x), float(y), float(confidence)
