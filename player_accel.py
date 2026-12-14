"""Stateless 720p person boxes and optional 512x288 optical-flow updates."""

from functools import lru_cache

import cv2 as cv
import numpy as np
import onnxruntime as ort

from detect import ROOT, boxes

WIDTH, HEIGHT = 608, 352
SCALE = WIDTH / 1280
THRESHOLD = 0.31
PROVIDER = "CoreMLExecutionProvider"


@lru_cache(maxsize=1)
def _session():
    if PROVIDER not in ort.get_available_providers():
        return None
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    for dim, n in {"batch": 1, "width": WIDTH, "height": HEIGHT}.items():
        opts.add_free_dimension_override_by_name(dim, n)
    return ort.InferenceSession(
        str(ROOT / "yolo11n.onnx"),
        opts,
        providers=[
            (
                PROVIDER,
                {
                    "ModelFormat": "NeuralNetwork",
                    "MLComputeUnits": "CPUAndNeuralEngine",
                },
            ),
            "CPUExecutionProvider",
        ],
    )


def people(frame720_bgr, *, cpu=False):
    """Return centre boxes matching livehd.Stream.step, already corrected in y."""
    if frame720_bgr.shape != (720, 1280, 3):
        raise ValueError("expected 1280x720 BGR")
    net = None if cpu else _session()
    if net is None:
        return [
            {**o, "y": o["y"] + 0.08 * o["h"]}
            for o in boxes(frame720_bgr, WIDTH)
            if o["kind"] == "person"
        ]
    image = cv.resize(frame720_bgr, (WIDTH, round(720 * SCALE)))
    image = cv.copyMakeBorder(
        image,
        0,
        HEIGHT - image.shape[0],
        0,
        0,
        cv.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    blob = cv.dnn.blobFromImage(image, 1 / 255, swapRB=True)
    raw = net.run(None, {"images": blob})[0][0]
    ids = np.flatnonzero(raw[4] >= THRESHOLD)
    if not len(ids):
        return []
    rect = raw[:4, ids].T / SCALE
    rect[:, :2] -= rect[:, 2:] / 2
    scores = raw[4, ids].tolist()
    result = []
    for i in cv.dnn.NMSBoxes(rect.tolist(), scores, THRESHOLD, 0.45):
        x, y, w, h = rect[i].tolist()
        result.append(
            {
                "kind": "person",
                "x": x + w / 2,
                "y": y + h / 2,
                "w": w,
                "h": h,
                "conf": round(scores[i], 3),
            }
        )
    return result


def flow(previous, current, players):
    """Propagate centres between consecutive 512x288 BGR frames, without mutation."""
    if not players:
        return []
    if previous.shape != current.shape or current.shape != (288, 512, 3):
        raise ValueError("expected two 512x288 BGR frames")
    scale = 1280 / current.shape[1]
    pts = np.float32([[o["x"], o["y"]] for o in players]).reshape(-1, 1, 2) / scale
    a, b = (cv.cvtColor(img, cv.COLOR_BGR2GRAY) for img in (previous, current))
    q, ok, err = cv.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(17, 17), maxLevel=2)
    return [
        {**o, "x": float(p[0] * scale), "y": float(p[1] * scale)}
        for o, p, good, e in zip(players, q[:, 0], ok[:, 0], err[:, 0], strict=True)
        if good and e < 35
    ]
