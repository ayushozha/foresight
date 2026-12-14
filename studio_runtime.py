"""Share compiled networks, never a match's tracking state."""

import json
from copy import copy
from functools import lru_cache
from threading import Lock

from ballpaths import OUT, Paths
from court_temporal import CourtDetector
from courthd import ROOT, MatchDetector
from courthd_select import PROVIDERS
from cricketfinal import CricketDetector
from cricketfinal_data import ROOT as CRICKET
from hoopsfast import AcceleratedBasketballDetector
from impact_stream import ImpactStream
from livehd import Stream
from livehd_accel import accelerated_cricket
from motionimpact import Predictor

_compile = Lock()


@lru_cache(maxsize=7)
def _template(sport):
    if sport == "rush":
        from ballrush import Rush

        return Rush("native-student8")
    if sport == "league":
        from ballleague import ROOT as league_root
        from ballleague import detector

        return detector(json.loads((league_root / "freeze.json").read_text())["winner"])
    if sport == "football":
        return Paths(json.loads((OUT / "freeze.json").read_text())["winner"])
    if sport == "paths":
        return Paths("paths")
    if sport == "basket":
        return AcceleratedBasketballDetector()
    if sport == "cricket":
        cricket = CricketDetector()
        accelerated = accelerated_cricket(CRICKET)
        if accelerated is not None:
            cricket.model = accelerated
        return cricket
    if sport == "tennis":
        path = ROOT / json.loads((ROOT / "selection.json").read_text())["winner"]
        return (
            MatchDetector(path, PROVIDERS)
            if path.parent == ROOT
            else CourtDetector(path)
        )
    raise ValueError(sport)


def fresh_detector(name):
    with _compile:
        detector = copy(_template(name))
    # Each Paths submodel keeps its own frame history.
    if isinstance(detector, Paths):
        detector.quick = copy(detector.quick)
        if getattr(detector, "second", None) is not None:
            detector.second = copy(detector.second)
    detector.reset()
    return detector


class StudioHD(ImpactStream):
    football = "football"

    def __init__(self, fps):
        self.fps = fps
        self.by_sport = {
            key: fresh_detector(key) for key in ("tennis", "cricket", "basket")
        }
        self.by_sport["football"] = fresh_detector(self.football)
        Stream.__init__(
            self, fps, detector=self.by_sport["football"], predictor=Predictor(fps=fps)
        )
        self.scene = None
        self.processed = 0
        self.gap = 0

    def skip(self, count):
        if count < 1:
            return
        # Never treat non-consecutive frames as a contiguous CNN input.
        # Preserve optical flow and elapsed time for gaps inside the 160 ms history.
        if (self.gap + count + 1) / self.fps > 0.16:
            self.index += count
            self.feedback.history.extend(
                [None] * min(count + self.gap, self.feedback.history.maxlen)
            )
            self.fixed = 0
            self.last = self.prev = self.scene = None
            self.people = []
            for detector in self.by_sport.values():
                detector.reset()
            self.gap = 0
            self.predictor = Predictor(fps=self.fps)
            return
        for detector in self.by_sport.values():
            detector.reset()
        self.fixed = 0
        self.last = None
        self.gap += count
        self.index += count

    def _process(self, im):
        return super().step(im)

    def step(self, im):
        # Refresh people and sport on processed frames, even if every third
        # camera frame is missing. Keep feedback and output on source time.
        frame = self.index
        for _ in range(self.gap):
            self.feedback.observe(None, None)
        self.predictor.dt = (self.gap + 1) / self.fps
        self.index = self.processed
        try:
            row = self._process(im)
        finally:
            self.predictor.dt = 1 / self.fps
            self.index = frame
        self.index += 1
        self.processed += 1
        row["frame"] = frame
        self.gap = 0
        return row


class StudioFast(StudioHD):
    """Keep the HD tennis detector and drop only the second football scan."""

    football = "paths"


class StudioLeague(StudioHD):
    """Keep the external football candidate separate from the default."""

    football = "league"
