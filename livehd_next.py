"""Next live detector. Immutable v1 remains independently reproducible."""

from cricketnext_gate import cricket_score

from cricketnext import CricketDetector
from livehd import SIZE, Stream


class AdaptiveStream(Stream):
    def __init__(self, fps, **kwargs):
        super().__init__(fps, **kwargs)
        self.cricket = CricketDetector()
        self.was_cricket = False

    def locate(self, frame, small, original, shift):
        chosen = cricket_score(original) >= 0.5
        if chosen != self.was_cricket:
            self.cricket.reset()
            self.detector.reset()
            self.kind = None
            self.cache = None
            self.last = None
        self.was_cricket = chosen
        if not chosen:
            return super().locate(frame, small, original, shift)
        result = self.cricket.update(original)
        if result is None:
            return None, 0.0, "Cricket"
        x, y, confidence = result
        return (
            [
                float(x) * SIZE[0] / original.shape[1],
                float(y) * SIZE[1] / original.shape[0],
            ],
            float(confidence),
            "Cricket",
        )
