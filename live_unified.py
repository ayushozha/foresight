"""One frozen visual router and trajectory model for every sport."""

from ballfinal import Joint
from cricketfinal import CricketDetector
from cricketfinal_data import ROOT
from livehd_accel import accelerated_cricket
from livehd_next import AdaptiveStream
from motionfinal import Predictor


class Unified(AdaptiveStream):
    def __init__(self, fps):
        super().__init__(fps, detector=Joint("expanded"), predictor=Predictor(fps=fps))
        self.cricket = CricketDetector()
        model = accelerated_cricket(ROOT)
        if model is not None:
            self.cricket.model = model
