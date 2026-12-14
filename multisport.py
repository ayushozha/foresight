"""One unchanged stream for cross-sport evaluation. No input labels or filenames."""

import json

import cv2 as cv
import numpy as np

from balltime import Staggered
from court_temporal import ROOT, CourtDetector
from cricketfinal import CricketDetector
from cricketfinal_data import ROOT as CRICKET
from hoopsnext import BasketballDetector
from livehd import SIZE, Stream
from livehd_accel import accelerated_cricket
from motionfinal import Predictor
from scenefinal import predict

REFRESH = 15


class MultiSport(Stream):
    def __init__(self, fps):
        self.fps = fps
        super().__init__(
            fps, detector=Staggered(guarded=True), predictor=Predictor(fps=fps)
        )
        tennis = CourtDetector(
            ROOT / json.loads((ROOT / "initial.json").read_text())["winner"]
        )
        cricket = CricketDetector()
        model = accelerated_cricket(CRICKET)
        if model is not None:
            cricket.model = model
        self.by_sport = {
            "football": self.detector,
            "cricket": cricket,
            "tennis": tennis,
            "basket": BasketballDetector(),
        }
        self.scene = None

    def skip(self, count):
        super().skip(count)
        if count:
            for detector in self.by_sport.values():
                detector.reset()
            self.scene = None

    def locate(self, frame, small, original, shift):
        cut = (
            self.prev is not None
            and np.mean(cv.mean(cv.absdiff(small, self.prev))[:3]) > 36
        )
        if self.scene is None or self.index % REFRESH == 0 or cut:
            estimate = predict(original)
            if cut or self.scene is None or estimate["label"] != self.scene["label"]:
                self.by_sport[estimate["label"]].reset()
                self.last = None
                if self.scene is not None:
                    self.predictor = Predictor(fps=self.fps)
            self.scene = estimate
        name = self.scene["label"]
        scale = np.array(SIZE) / np.array([original.shape[1], original.shape[0]])
        point = self.by_sport[name].update(original, shift=np.asarray(shift) / scale)
        label = "Basketball" if name == "basket" else name.capitalize()
        if point is None:
            return None, 0.0, label
        return (np.asarray(point[:2]) * scale).tolist(), float(point[2]), label

    def step(self, im):
        row = super().step(im)
        row["scene"] = self.scene
        return row
