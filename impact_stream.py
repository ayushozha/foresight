"""Same automatic image routing on all clips, with dedicated motion and contact models."""

import json

from ballpaths import OUT, Paths
from court_temporal import CourtDetector
from courthd import ROOT, MatchDetector
from courthd_select import PROVIDERS
from hoopsfast import AcceleratedBasketballDetector
from motionimpact import Predictor
from multisport import MultiSport


class ImpactStream(MultiSport):
    def __init__(self, fps):
        super().__init__(fps)
        football = json.loads((OUT / "freeze.json").read_text())["winner"]
        self.by_sport["football"] = self.detector = Paths(football)
        self.by_sport["basket"] = AcceleratedBasketballDetector()
        self.predictor = Predictor(fps=fps)

    def locate(self, *args):
        out = super().locate(*args)
        # A camera cut or a change of sport causes the parent to clear its history.
        if not isinstance(self.predictor, Predictor):
            self.predictor = Predictor(fps=self.fps)
        return out


class HDStream(ImpactStream):
    def __init__(self, fps):
        super().__init__(fps)
        cfg = json.loads((ROOT / "selection.json").read_text())
        path = ROOT / cfg["winner"]
        self.by_sport["tennis"] = (
            MatchDetector(path, PROVIDERS)
            if path.parent == ROOT
            else CourtDetector(path)
        )
