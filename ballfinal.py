"""Local ball detection with a single-class model and an optional motion heatmap."""

from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort

from ballhd_light import ExposureDetector

ROOT = Path(__file__).resolve().parent / "results"
BASE = ROOT / "ballnext" / "complete_packed.onnx"
WEIGHTS = ROOT / "ballfinal" / "runs"
MIN_SCORE = 0.08
STRONG = 0.25


class BallBoxes:
    def __init__(self, name, accelerate=True):
        providers = ["CPUExecutionProvider"]
        if accelerate and "CoreMLExecutionProvider" in ort.get_available_providers():
            providers.insert(
                0,
                (
                    "CoreMLExecutionProvider",
                    {
                        "ModelFormat": "NeuralNetwork",
                        "MLComputeUnits": "CPUAndNeuralEngine",
                    },
                ),
            )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(WEIGHTS / name / "weights" / "best.onnx"), opts, providers=providers
        )
        spec = self.model.get_inputs()[0]
        self.input = spec.name
        _, _, self.h, self.w = spec.shape
        assert self.model.get_outputs()[0].shape[1] == 5

    def reset(self):
        pass

    def scores(self, frame):
        blob = cv.dnn.blobFromImage(frame, 1 / 255, (self.w, self.h), swapRB=True)
        return self.model.run(None, {self.input: blob})[0][0]

    def update(self, frame, shift=None):
        values = self.scores(frame)
        index = int(np.argmax(values[4]))
        x, y, _, _, confidence = map(float, values[:, index])
        if confidence < MIN_SCORE:
            return None
        return (x * frame.shape[1] / self.w, y * frame.shape[0] / self.h, confidence)


class Hybrid:
    """Use a high-confidence box or defer to the motion model for weak observations."""

    def __init__(self, name):
        self.box = BallBoxes(name)
        self.tracker = ExposureDetector(BASE)

    def reset(self):
        self.tracker.reset()

    def update(self, frame, shift=None):
        detection = self.box.update(frame)
        if detection is not None and detection[2] >= STRONG:
            # Carry real previous frame intensities into the next temporal heatmap.
            gray = cv.cvtColor(
                cv.resize(frame, (self.tracker.w, self.tracker.h)), cv.COLOR_BGR2GRAY
            )
            self.tracker.older = self.tracker.previous
            self.tracker.previous = gray
            self.tracker.point = np.array(detection[:2]) * [
                self.tracker.w / frame.shape[1],
                self.tracker.h / frame.shape[0],
            ]
            self.tracker.velocity = np.zeros(2)
            self.tracker.strength = detection[2]
            self.tracker.gap = 0
            return detection
        candidate = self.tracker.update(frame, shift)
        return candidate if candidate is not None else detection


class Joint(ExposureDetector):
    """Boost local motion evidence with overlapping object proposals before picking a peak."""

    def __init__(self, name):
        super().__init__(BASE)
        self.box = BallBoxes(name)

    def logits(self, frame):
        values = self.box.scores(frame)
        logits = super().logits(frame)
        rows = values[:, values[4] > 0.01].T.copy()
        if not len(rows):
            return logits
        rect = rows[:, :4].copy()
        rect[:, :2] -= rect[:, 2:] * 0.5
        keep = cv.dnn.NMSBoxes(rect.tolist(), rows[:, 4].tolist(), 0.01, 0.5)
        evidence = np.zeros_like(logits)
        h, w = logits.shape
        for j in keep[:24]:
            cx, cy, bw, bh, p = map(float, rows[j])
            x, y = cx * w / self.box.w - 0.5, cy * h / self.box.h - 0.5
            sigma = max(1.25, 0.25 * max(bw * w / self.box.w, bh * h / self.box.h))
            radius = int(np.ceil(3 * sigma))
            u, v = round(x), round(y)
            x0, x1 = max(0, u - radius), min(w, u + radius + 1)
            y0, y1 = max(0, v - radius), min(h, v + radius + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            likelihood = np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma**2) / (
                2 * np.pi * sigma**2
            )
            # Equal-area prior over possible centers. Temper correlated visual evidence.
            evidence[y0:y1, x0:x1] += likelihood * (p / max(1e-6, 1.0 - p))
        return logits + 0.5 * np.log1p(evidence * logits.size)


def detector(key):
    if key == "base":
        return ExposureDetector(BASE)
    kind, name = key.split(":")
    if kind == "boxes":
        return BallBoxes(name)
    if kind == "hybrid":
        return Hybrid(name)
    if kind == "joint":
        return Joint(name)
    raise ValueError(key)
