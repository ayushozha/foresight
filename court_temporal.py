"""A causal three-frame tennis detector. Pixels are BGR and offsets are in seconds of play only in the predictor."""

import cv2 as cv
import numpy as np

from ballhd import BallDetector
from court_training_data import DEV, ROOT, TRAIN
from sprint_data import D, sequence

SIZE = (512, 288)


def stack(frame, previous, older):
    g = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    return np.dstack(
        (
            frame,
            previous if previous is not None else g,
            older if older is not None else g,
        )
    ), g


def source(game, more=False):
    if game not in TRAIN + DEV:
        raise ValueError(game)
    images, points = sequence(D / f"train-tennis-{game}-1.npz")
    yield images[..., ::-1].copy(), points
    if more:
        files = sorted(
            p for p in ROOT.glob(f"{game}-*.npz") if not p.name.endswith("part.npz")
        )
        for p in files:
            with np.load(p) as a:
                yield a["frames"], a["pts"]


class CourtDetector(BallDetector):
    def __init__(self, path):
        super().__init__(path, threads=2, tracking=False)

    def logits(self, frame):
        im = cv.resize(frame, SIZE)
        x, gray = stack(im, self.previous, self.older)
        self.older, self.previous = self.previous, gray
        return self.infer((x.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1)[None])

    def update(self, frame, shift=None):
        result = super().update(frame, shift)
        if result is not None and result[2] >= 0.08:
            return result
