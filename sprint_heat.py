"""Local CPU inference for the compact paired-frame network."""

from functools import lru_cache

import numpy as np
import onnxruntime as ort

from sprint_data import ROOT


@lru_cache
def net(name="heat"):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(ROOT / (name + ".onnx")), opts, providers=["CPUExecutionProvider"]
    )


def detect(im, old, prior=None, name="heat"):
    pair = (
        np.concatenate((im, old), axis=2).transpose(2, 0, 1)[None].astype(np.float32)
        / 127.5
        - 1
    )
    logits = net(name).run(None, {"pair": pair})[0][0, 0]
    if prior is not None:
        dy = (np.arange(logits.shape[0]) * 4 + 1.5 - prior[1])[:, None]
        dx = np.arange(logits.shape[1]) * 4 + 1.5 - prior[0]
        logits += 1.4 * np.exp(-(dx * dx + dy * dy) / 1050)
    y, x = np.unravel_index(np.argmax(logits), logits.shape)
    peak = float(logits[y, x])
    prob = float(1 / (np.exp(logits - peak).sum() + np.exp(10 - peak)))
    return ([float(x * 4 + 1.5), float(y * 4 + 1.5)] if prob >= 0.025 else None), prob
