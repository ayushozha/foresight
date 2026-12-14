"""Profile end-to-end detector updates on the same two development groups."""

import sys
from pathlib import Path
from unittest.mock import patch

import cv2 as cv

import ballleague_dev as still
from ballhd import ROOT
from ballhd_light import EnsembleDetector, ExposureDetector
from ballpaths import Paths

OUT = Path("results/ballrush")


def build(key):
    if key == "paths":
        return Paths("paths")
    if key == "tiny":
        return ExposureDetector(ROOT / "tiny.onnx")
    if key == "regular":
        return ExposureDetector()
    if key == "ensemble":
        return EnsembleDetector()
    from ballrush import Rush

    return Rush(key)


if __name__ == "__main__":
    cv.setNumThreads(1)
    with (
        patch.object(still, "CANDIDATES", sys.argv[1:]),
        patch.object(still, "OUT", OUT),
        patch.object(still, "detector", build),
    ):
        for key in sys.argv[1:]:
            still.evaluate(key)
