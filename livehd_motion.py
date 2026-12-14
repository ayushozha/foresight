"""Use the paired audit's gated detector, including its history reset behavior."""

from cricketfinal import CricketDetector
from livehd_next import AdaptiveStream


class CricketMotion(AdaptiveStream):
    def __init__(self, fps):
        super().__init__(fps)
        self.cricket = CricketDetector()


class AcceleratedMotion(CricketMotion):
    def __init__(self, fps):
        from cricketfinal_data import ROOT
        from livehd_accel import accelerated_cricket

        super().__init__(fps)
        model = accelerated_cricket(ROOT)
        if model is not None:
            self.cricket.model = model
