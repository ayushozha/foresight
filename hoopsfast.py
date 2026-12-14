"""Opt-in accelerated two-head inference with the original basketball ranker."""

from functools import lru_cache

import cv2 as cv
import numpy as np
import onnxruntime as ort

from detect import ROOT as DETECTION
from detect import boxes
from hoopsnext import ROOT, SIDE, VIEWS, BasketballDetector, proposals

HOOP = ROOT.parent / "rematch" / "hoop.onnx"
GENERAL = DETECTION / "yolo11n.onnx"
WIDTH, HEIGHT = 512, 288
PROVIDER = "CoreMLExecutionProvider"


@lru_cache(maxsize=2)
def _session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    if path == GENERAL:
        for dim, n in dict(batch=1, width=WIDTH, height=HEIGHT).items():
            opts.add_free_dimension_override_by_name(dim, n)
    return ort.InferenceSession(
        str(path),
        opts,
        providers=[
            (
                PROVIDER,
                dict(ModelFormat="NeuralNetwork", MLComputeUnits="CPUAndNeuralEngine"),
            ),
            "CPUExecutionProvider",
        ],
    )


def _infer(model, image):
    blob = cv.dnn.blobFromImage(image, 1 / 255, swapRB=True)
    return model.run(None, {model.get_inputs()[0].name: blob})[0][0]


def _keep(raw, threshold):
    if len(raw):
        boxes = raw[:, :4].copy()
        boxes[:, :2] -= 0.5 * boxes[:, 2:]
        return cv.dnn.NMSBoxes(boxes.tolist(), raw[:, 4].tolist(), threshold, 0.45)
    return []


def _general(im, model):
    h, w = im.shape[:2]
    scale = WIDTH / max(w, h)
    a, b = round(w * scale), round(h * scale)
    if a != WIDTH or not HEIGHT - 32 < b <= HEIGHT:
        # Preserve the original network's aspect ratio on other input layouts.
        return [
            [o["x"], o["y"], o["w"], o["h"], o["conf"], 0]
            for o in boxes(im, WIDTH)
            if o["kind"] == "ball" and o["x"] < w and o["y"] < h
        ]
    data = cv.copyMakeBorder(
        cv.resize(im, (a, b)),
        0,
        HEIGHT - b,
        0,
        0,
        cv.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    pred = _infer(model, data)
    scores = pred[4 + 32]
    keep = scores >= 0.07
    raw = np.column_stack((pred[:4, keep].T / scale, scores[keep]))
    result = []
    for i in _keep(raw, 0.07):
        x, y, bw, bh, c = raw[i].tolist()
        if x < w and y < h:
            result.append([x, y, bw, bh, round(c, 3), 0])
    return result


def candidates(im, specialist, general):
    h, w = im.shape[:2]
    data = np.full((SIDE, SIDE, 3), 114, np.uint8)
    for x, y, a, b in VIEWS:
        cv.resize(im, (a, b), dst=data[y : y + b, x : x + a])
    out = _infer(specialist, data)
    rows = []
    for x, y, a, b in VIEWS:
        mask = (
            (out[4] > 0.015)
            & (out[0] >= x)
            & (out[0] < x + a)
            & (out[1] >= y)
            & (out[1] < y + b)
        )
        raw = out[:5, mask].T
        for i in _keep(raw, 0.015)[:5]:
            u, v, bw, bh, c = raw[i].tolist()
            rows.append(
                [(u - x) * w / a, (v - y) * h / b, bw * w / a, bh * h / b, c, a]
            )
    rows.extend(_general(im, general))
    return np.asarray(rows, dtype=float).reshape(-1, 6)


class AcceleratedBasketballDetector(BasketballDetector):
    def __init__(self, coef=None):
        super().__init__(coef)
        self.accelerated = False
        if PROVIDER in ort.get_available_providers():
            self.specialist = _session(HOOP)
            self.general = _session(GENERAL)
            self.accelerated = all(
                PROVIDER in m.get_providers() for m in (self.specialist, self.general)
            )

    def update(self, original, shift=(0, 0)):
        rows = (
            candidates(original, self.specialist, self.general)
            if self.accelerated
            else proposals(original)
        )
        return self.choose(original, rows, np.asarray(shift))
