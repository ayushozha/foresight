"""Frozen-detector synthetic diagnostics on preregistered development windows only."""

import hashlib
import json
import sys
from collections import Counter

import cv2 as cv
import numpy as np

from ballhd import ROOT, BallDetector
from ballhd_data import DEV, WINDOWS
from ballhd_light import EnsembleDetector, ExposureDetector
from ballhd_train import H, W, labels


def variants(image, j):
    offset = np.rint([32 * np.sin(0.35 * j), 16 * np.sin(0.4 * j)]).astype(int)
    delta = np.float32([[1, 0, offset[0]], [0, 1, offset[1]]])
    shifted = cv.warpAffine(
        image, delta, image.shape[1::-1], borderMode=cv.BORDER_REPLICATE
    )
    blocked = image.copy()
    start = (j * 9) % 144
    for x in range(start, image.shape[1], 144):
        blocked[:, x : x + 24] = [34, 39, 31]
    yield "original", image, (0, 0)
    yield "camera_translation", shifted, offset
    yield "horizontal_blur_11px", cv.blur(image, (11, 1)), (0, 0)
    yield "exposure_55pct", cv.convertScaleAbs(image, alpha=0.55), (0, 0)
    yield "moving_24px_bars_every_144px", blocked, (0, 0)


def evaluate(model=None):
    selected = json.loads((ROOT / "selection.json").read_text())
    assert (
        hashlib.sha256((ROOT / "model.onnx").read_bytes()).hexdigest()
        == selected["sha256"]
    )
    detectors = {}
    totals = {}
    for clip in DEV:
        gt = labels(clip)
        for start in WINDOWS:
            for detector in detectors.values():
                detector.reset()
            for j in range(16):
                im = cv.imread(str(ROOT / clip / f"{start + j:06d}.jpg"))
                pts = gt[start + j]
                native = pts[pts[:, 0] >= 0] * np.array(
                    [im.shape[1] / W, im.shape[0] / H]
                )
                for name, image, offset in variants(im, j):
                    if name not in detectors:
                        detectors[name] = (
                            EnsembleDetector()
                            if model == "ensemble"
                            else ExposureDetector(ROOT / (model + ".onnx"))
                            if model
                            else BallDetector()
                        )
                        totals[name] = Counter()
                    stats = totals[name]
                    result = detectors[name].update(image)
                    stats["frames"] += 1
                    if not len(native):
                        stats["unlabeled"] += 1
                        stats["output_unlabeled"] += int(result is not None)
                        continue
                    stats["labeled"] += 1
                    if result is None:
                        stats["missing"] += 1
                        continue
                    diff = (native + offset - result[:2]) * [
                        1280 / im.shape[1],
                        720 / im.shape[0],
                    ]
                    err = np.linalg.norm(diff, axis=1).min()
                    stats["hit" if err <= 32 else "wrong"] += 1
            print(clip, start, flush=True)
    assert model or (
        totals["original"]["hit"]
        == selected["candidates"][selected["selected"]]["within_32"]
    )
    (ROOT / ("stress-" + model + ".json" if model else "stress.json")).write_text(
        json.dumps(totals, indent=1)
    )
    print(totals)


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
