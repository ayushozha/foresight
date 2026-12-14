"""White-point normalization using HD training clip luminance quantiles."""

import json

import cv2 as cv
import numpy as np
import onnxruntime as ort

from ballhd import ROOT, BallDetector

CALIBRATION = ROOT / "exposure.json"


def levels(frame):
    gray = cv.cvtColor(
        cv.resize(frame, (480, 270), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
    )
    histogram = cv.calcHist([gray], [0], None, [256], [0, 256]).cumsum()
    return np.searchsorted(histogram, gray.size * np.array([0.5, 0.95, 0.998]))


def fit():
    from ballhd_data import EXTRA, TRAIN, WINDOWS

    samples = np.array(
        [
            levels(cv.imread(str(ROOT / clip / f"{n:06d}.jpg")))
            for clip in TRAIN
            for n in WINDOWS + EXTRA
        ]
    )
    q = np.percentile(samples, [5, 50, 95], axis=0)
    stats = {
        "source": TRAIN,
        "samples": len(samples),
        "q05": q[0].tolist(),
        "median": q[1].tolist(),
        "q95": q[2].tolist(),
    }
    CALIBRATION.write_text(json.dumps(stats, indent=1))
    print(stats)


class ExposureDetector(BallDetector):
    def __init__(self, *args, **kwargs):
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
        kwargs.setdefault("providers", providers)
        super().__init__(*args, **kwargs)
        settings = json.loads(CALIBRATION.read_text())
        self.nominal = np.array(settings["median"])
        self.dark = np.array(settings["q05"])

    def logits(self, frame):
        observed = levels(frame)
        if np.count_nonzero(observed < self.dark) >= 2:
            gain = np.median(self.nominal / np.maximum(observed, 1))
            frame = cv.convertScaleAbs(frame, alpha=min(2.5, gain))
        return super().logits(frame)


class EnsembleDetector(ExposureDetector):
    """Average the regular and diverse heatmaps before temporal association."""

    def __init__(self):
        super().__init__()
        self.other = ExposureDetector(ROOT / "diverse.onnx")

    def infer(self, batch):
        return (super().infer(batch) + self.other.infer(batch)) * 0.5


if __name__ == "__main__":
    fit()
