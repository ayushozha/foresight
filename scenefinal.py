"""Current-frame four-way sports routing. The scores are not calibrated odds."""

from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort

ROOT = Path("results/scenefinal")
SIZE = (224, 224)
MEAN = np.float32([0.485, 0.456, 0.406]) * 255
SCALE = 1 / (np.float32([0.229, 0.224, 0.225]) * 255)


@lru_cache
def backbone():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(ROOT / "backbone.onnx"), options, providers=["CPUExecutionProvider"]
    )


def encode(frame):
    image = cv.resize(frame, SIZE, interpolation=cv.INTER_LINEAR)
    x = (image[..., ::-1] - MEAN) * SCALE
    v = backbone().run(
        None, {"frame": np.ascontiguousarray(x.transpose(2, 0, 1)[None])}
    )[0][0]
    return v / max(1e-8, np.linalg.norm(v))


@lru_cache
def head():
    with np.load(ROOT / "head.npz", allow_pickle=False) as d:
        return d["weights"], d["bias"], d["classes"].tolist()


def predict(frame):
    w, b, names = head()
    logits = w @ encode(frame) + b
    p = np.exp(logits - logits.max())
    p /= p.sum()
    best = int(p.argmax())
    high = float(p[best])
    return dict(
        label=names[best],
        probabilities=dict(zip(names, p.tolist())),
        confidence=high,
        uncertain=bool(high < 0.65 or high - np.sort(p)[-2] < 0.25),
    )


def route(frame):
    return predict(frame)["label"]
