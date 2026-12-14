"""On-demand football frame inspection. Returns only supported ground coordinates."""

import time
from functools import lru_cache
from threading import Lock

import numpy as np

from groundplane import PitchDetector, fit
from groundplane_data import ROOT
from groundplane_size import estimate

_LOCK = Lock()


@lru_cache(maxsize=1)
def _detector():
    return PitchDetector(ROOT / "pitch.onnx")


def project(image_bgr, people):
    """Use 720p BGR and motionhd.players_step boxes. No cached frame geometry."""
    start = time.perf_counter()
    result = {
        "players": [],
        "size_m": None,
        "estimates": None,
        "inliers": 0,
        "fit_rms_m": None,
    }
    if (
        isinstance(image_bgr, np.ndarray)
        and image_bgr.shape == (720, 1280, 3)
        and image_bgr.dtype == np.uint8
    ):
        with _LOCK:
            points = _detector()(image_bgr)
        plane = fit(points)
        if plane is not None:
            locations = plane.players(people)
            for item in locations:
                if isinstance(item["id"], np.generic):
                    item["id"] = item["id"].item()
                if not item["supported"]:
                    item["xy_m"] = None
            result.update(
                players=locations,
                size_m=list(plane.size),
                estimates=estimate(points),
                inliers=len(plane.inliers),
                fit_rms_m=plane.fit_rms_m,
            )
    result["latency_ms"] = round(1000 * (time.perf_counter() - start), 2)
    return result
