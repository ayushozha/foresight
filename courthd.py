"""Training and inference input contract for original 720p tennis frames."""

import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from ballhd import BallDetector
from court_training_data import DEV, TRAIN

ROOT = Path("results/courthd")
SIZE = (960, 544)
NATIVE = (1280, 720)
STEPS = (1200, 2400, 3600)


def clips(games):
    plan = json.loads((ROOT / "plan.json").read_text())
    assert tuple(plan["train"]) == TRAIN and tuple(plan["development"]) == DEV
    if tuple(games) not in (TRAIN, DEV):
        raise ValueError("Use an intact training or development split")
    for name, frames in plan["clips"].items():
        if name.split("/")[1] in {f"game{g}" for g in games}:
            yield name, frames


def sequence(name, frames):
    with (ROOT / name / "Label.csv").open(encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader)
        labels = {r[0]: r[1:4] for r in reader if r}
    for k in frames:
        path = ROOT / k
        vis, x, y = labels[path.name]
        p = np.array([float(x), float(y)]) if int(vis) else np.array([-1.0, -1.0])
        if int(vis) and not np.all((p >= 0) & (p < NATIVE)):
            raise ValueError((k, p))
        im = cv.imread(str(path))
        if im is None or im.shape[:2] != NATIVE[::-1]:
            raise ValueError(k)
        yield im, p


class MatchDetector(BallDetector):
    def __init__(self, path, providers=None):
        super().__init__(path, threads=2, tracking=True, providers=providers)
        assert (self.w, self.h) == SIZE
