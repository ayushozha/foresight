"""Selectable broadcast detector, using the locked live motion predictor."""

from ballhd_light import ExposureDetector
from livehd import Stream


class BroadcastStream(Stream):
    def __init__(self, fps):
        super().__init__(
            fps, detector=ExposureDetector("results/ballnext/complete_packed.onnx")
        )
