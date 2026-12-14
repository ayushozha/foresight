"""New club and broadcast fusion options. Inference receives pixels and optional camera translation."""

from pathlib import Path

from ballfinal import BallBoxes, Joint
from ballhd_light import ExposureDetector
from balltime import Staggered

ROOT = Path(__file__).resolve().parent / "results" / "ballleague"
WEIGHTS = ROOT / "runs" / "league"
BASELINE = "stagger-guarded"
CANDIDATES = ("joint", "compact", "staggered")


class Compact(Joint):
    def __init__(self):
        ExposureDetector.__init__(self)
        self.box = BallBoxes(WEIGHTS)


def detector(name):
    if name == "joint":
        return Joint(WEIGHTS)
    if name == "compact":
        return Compact()
    if name in ("staggered", BASELINE):
        model = Staggered(guarded=True)
        if name == "staggered":
            model.box = BallBoxes(WEIGHTS)
        return model
    raise ValueError(name)
