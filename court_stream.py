"""Use a four-sport view classifier and a temporal, small-ball court detector."""

import json

import cv2 as cv
import numpy as np

from court_gate import route
from court_temporal import ROOT, CourtDetector
from live_unified import Unified
from livehd import SIZE
from rematch_specialist import hoop


class CourtStream(Unified):
    def __init__(self, fps, stage="initial"):
        super().__init__(fps)
        spec = json.loads((ROOT / (stage + ".json")).read_text())
        self.tennis = CourtDetector(ROOT / spec["winner"])
        self.scene = None

    def skip(self, count):
        super().skip(count)
        if count:
            self.tennis.reset()
            self.cricket.reset()
            self.scene = None

    def locate(self, frame, small, original, shift):
        if (
            self.scene is None
            or self.index % 10 == 0
            or cv.mean(cv.absdiff(small, self.prev))[0] > 32
        ):
            sport = route(original)
            if sport != self.scene:
                self.scene = sport
                self.tennis.reset()
                self.cricket.reset()
                self.detector.reset()
                self.last = None
        if self.scene == "basket":
            point = hoop(frame)
            if point is None:
                return None, 0.0, "Basketball"
            return [float(x) * 2.5 for x in point[0]], float(point[1]), "Basketball"
        model = {
            "football": self.detector,
            "cricket": self.cricket,
            "tennis": self.tennis,
        }[self.scene]
        scale = np.array(SIZE) / np.array([original.shape[1], original.shape[0]])
        result = model.update(original, shift=np.asarray(shift) / scale)
        label = self.scene.capitalize()
        if result is None:
            return None, 0.0, label
        return (np.asarray(result[:2]) * scale).tolist(), float(result[2]), label
