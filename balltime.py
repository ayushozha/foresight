"""Frame-causal football detector with adaptive global object verification."""

from ballhd import ROOT as HD
from ballhd import BallDetector
from ballhd_light import ExposureDetector
from ballscale import Refined

DISTILLED = HD.parent / "balltime" / "distilled.onnx"


class Adaptive(Refined):
    """Always run a small three-frame CNN. Refresh the large model when confidence drops."""

    def __init__(self, guarded=False, distilled=False):
        super().__init__(guarded=guarded)
        self.use_ranker = guarded
        self.quick = ExposureDetector(DISTILLED if distilled else HD / "model.onnx")
        assert (self.quick.w, self.quick.h) == (self.w, self.h)

    def reset(self):
        super().reset()
        self.mode = "full"
        self.age = 0
        self.recheck = True
        if hasattr(self, "quick"):
            self.quick.reset()

    def logits(self, frame):
        # Both inference paths advance the same three-frame input sequence.
        self.quick.older, self.quick.previous = self.older, self.previous
        motion = self.quick.logits(frame)
        if self.recheck or self.age >= 4:
            self.mode = "full"
            self.age = 0
            joint = super().logits(frame)
            return 0.60 * motion + 0.40 * joint
        self.mode = "motion"
        self.age += 1
        self.older, self.previous = self.quick.older, self.quick.previous
        return motion

    def locate(self, logits):
        if self.use_ranker and self.mode == "full":
            return super().locate(logits)
        return BallDetector.locate(self, logits)

    def update(self, frame, shift=None):
        found = super().update(frame, shift)
        self.recheck = found is None or found[2] < 0.4
        return found


class Staggered(Adaptive):
    """Split the box and context scans over separate frames to avoid latency spikes."""

    def reset(self):
        super().reset()
        self.next_check = "box"

    def logits(self, frame):
        if self.recheck or self.age >= 2:
            self.mode = self.next_check
            self.next_check = "context" if self.mode == "box" else "box"
            self.age = 0
        else:
            self.age += 1
            self.mode = "motion"
        if self.mode == "box":
            return Refined.logits(self, frame)
        return ExposureDetector.logits(self, frame)

    def infer(self, batch):
        motion = self.quick.infer(batch)
        if self.mode == "context":
            return 0.6 * motion + 0.4 * super().infer(batch)
        return motion

    def locate(self, logits):
        if self.use_ranker and self.mode == "box":
            return Refined.locate(self, logits)
        return BallDetector.locate(self, logits)
