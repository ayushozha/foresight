"""One compact temporal CNN and small appearance checks, with no full box detector."""

import json

import cv2 as cv
import numpy as np
import onnxruntime as ort

from ballhd import ROOT as HD
from ballhd_light import ExposureDetector
from ballpaths import OUT as TRACK
from ballpaths import correspondence
from ballscale_patches import crop, peaks, tensor

ROOT = HD.parent / "ballrush"


class Rush(ExposureDetector):
    def __init__(self, variant="causal"):
        self.initial_only = variant == "causal"
        self.wide = variant in ("adaptive", "tempered", "causal")
        self.blend = variant == "blend"
        self.temperature = 0.5 if variant == "tempered" else 0.7
        if self.wide or self.blend:
            variant = "native-student8"
        self.conditional = variant.startswith("conditional-")
        self.native = variant.startswith("native-")
        variant = variant.split("-")[-1]
        models = {
            "regular": HD / "model.onnx",
            "diverse": HD / "diverse.onnx",
            "student": HD.parent / "balltime" / "distilled.onnx",
        }
        backbone = variant.rstrip("0123456789")
        self.count = int(variant[len(backbone) :])
        super().__init__(models[backbone], threads=1)
        providers = ["CPUExecutionProvider"]
        if "CoreMLExecutionProvider" in ort.get_available_providers():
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
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.verifier = ort.InferenceSession(
            str(
                HD.parent / "ballscale" / "ranker.onnx"
                if self.count == 16
                else ROOT / f"verifier{self.count}.onnx"
            ),
            opts,
            providers=providers,
        )
        self.acquire = (
            ort.InferenceSession(
                str(HD.parent / "ballscale" / "ranker.onnx"), opts, providers=providers
            )
            if self.wide
            else None
        )
        self.paired = (
            ExposureDetector(HD / "diverse.onnx", threads=1).model
            if self.blend
            else None
        )
        fit = json.loads((TRACK / "fit.json").read_text())
        self.radius = int(np.ceil(fit["travel"][-1]))
        self.sigma = fit["change"][-2]
        self.low = min(fit["inner"][1], fit["outer"][1])
        self.strong = min(fit["inner"][3], fit["outer"][3])

    def reset(self):
        super().reset()
        self.pixels = None
        self.flow = np.zeros(2)
        self.age = 0
        self.mode = "motion"

    def logits(self, frame):
        image = cv.resize(frame, (self.w, self.h))
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        sample = gray[::2, ::2]
        hist = cv.calcHist([sample], [0], None, [256], [0, 256]).cumsum()
        levels = np.searchsorted(hist, sample.size * np.array([0.5, 0.95, 0.998]))
        if np.count_nonzero(levels < self.dark) >= 2:
            gain = min(2.5, np.median(self.nominal / np.maximum(levels, 1)))
            image = cv.convertScaleAbs(image, alpha=gain)
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        self.pixels = frame if self.native else image
        prev = self.previous if self.previous is not None else gray
        old = self.older if self.older is not None else prev
        self.older, self.previous = prev, gray
        stacked = np.vstack((*cv.split(image), prev, old))
        batch = cv.addWeighted(stacked, 1 / 127.5, stacked, 0, -1, dtype=cv.CV_32F)
        batch = batch.reshape(1, 5, self.h, self.w)
        logits = self.infer(batch)
        if self.paired is not None and self.point is None:
            logits = 0.5 * (logits + self.paired.run(None, {"clip": batch})[0][0, 0])
        if self.point is None or self.gap:
            return logits
        match = correspondence(
            prev, gray, self.point, self.point + self.flow, self.radius, self.sigma
        )
        if match is not None:
            point, quality = match
            confidence = self.strength * np.clip(
                (quality - self.low) / (self.strong - self.low), 0, 1
            )
            if confidence > 0:
                x, y = (point - 1.5) / 4
                u, v = round(x), round(y)
                y0, x0 = max(v - 3, 0), max(u - 3, 0)
                patch = logits[y0 : v + 4, x0 : u + 4]
                yy, xx = np.ogrid[y0 : y0 + patch.shape[0], x0 : x0 + patch.shape[1]]
                d2 = (xx - x) ** 2 + (yy - y) ** 2
                self.age = 0 if patch.max() >= 9 else self.age + 1
                patch += 4 * confidence * np.exp(-d2 / 3)
                if self.age <= 5 and confidence > 0.65:
                    np.maximum(patch, 9 + 4 * confidence - d2 / 2, out=patch)
        return logits

    def locate(self, logits):
        self.mode = "motion"
        if self.point is not None and self.gap == 0 and logits.max() > 14:
            return super().locate(logits)
        self.mode = "verified"
        wide = self.wide and (
            self.older is self.previous if self.initial_only else self.point is None
        )
        count = 16 if wide else self.count
        verifier = self.acquire if wide else self.verifier
        xy, primary = peaks(logits, count)
        positions = xy * 4 + 1.5
        if self.native:
            normalized = cv.resize(self.pixels, (1280, 720))
            views = [crop(normalized, point * 4 / 3) for point in positions]
        else:
            views = [crop(self.pixels, point, 0.75) for point in positions]
        views.extend([views[-1]] * (count - len(views)))
        evidence = verifier.run(None, {"patches": tensor(views)})[0][: len(xy)]
        fused = primary + self.temperature * (evidence[:, 0] + np.log(40 / 24))
        if self.conditional or self.native:
            # Rank among ball locations while retaining the original prior on absence.
            fused += np.logaddexp.reduce(primary) - np.logaddexp.reduce(fused)
        best = fused.argmax()
        strength = np.exp(fused - fused[best])
        confidence = 1 / (strength.sum() + np.exp(9 - fused[best]))
        position = positions[best] + 9 * np.clip(evidence[best, 1:], -1, 1)
        x, y = position.clip(0, [self.w - 1, self.h - 1])
        return float(x), float(y), float(confidence)

    def update(self, frame, shift=None):
        origin = self.point
        try:
            result = super().update(frame, shift)
        finally:
            self.pixels = None
        if (
            result is not None
            and origin is not None
            and np.linalg.norm(self.point - origin - self.flow) < self.radius
        ):
            self.flow = 0.3 * self.flow + 0.7 * (self.point - origin)
        else:
            self.age = 0
            self.flow = np.zeros(2)
        return result
