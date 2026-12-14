"""Regression checks for the causal detector and every measured opportunity."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from ballhd_data import DEV, ROOT, TRAIN, WINDOWS
from balltime import Staggered


@pytest.fixture(scope="module")
def detector():
    return Staggered(guarded=True)


@pytest.fixture(scope="module")
def image():
    return cv.imread(str(ROOT / DEV[0] / f"{WINDOWS[0]:06d}.jpg"))


def test_schedule(detector, image):
    detector.reset()
    order = []
    for _ in range(7):
        detector.update(image)
        order.append(detector.mode)
        detector.recheck = False
    assert order == ["box", "motion", "motion", "context", "motion", "motion", "box"]


def test_miss_triggers_verification(detector, image, monkeypatch):
    detector.reset()
    monkeypatch.setattr(detector, "locate", lambda z: (100.0, 100.0, 0.0))
    assert detector.update(image) is None
    assert detector.mode == "box"
    assert detector.update(image) is None
    assert detector.mode == "context"


def test_reset_forgets_history(detector, image):
    detector.reset()
    first = detector.update(image)
    detector.update(cv.flip(image, 1), shift=np.array((5.0, 6.0)))
    detector.reset()
    assert detector.previous is detector.older is detector.point is None
    again = detector.update(image)
    assert detector.mode == "box"
    if first is None:
        assert again is None
    else:
        np.testing.assert_allclose(first, again, atol=1e-4)


def test_complete_dev_grids():
    grid = [
        (key, i) for key in DEV for start in WINDOWS for i in range(start, start + 16)
    ]
    assert not set(TRAIN).intersection(DEV)
    names = [
        "base",
        "joint-expanded",
        "guarded",
        "adaptive",
        "adaptive-guarded",
        "stagger",
        "stagger-guarded",
        "distilled",
        "distilled-guarded",
    ]
    for name in names:
        d = json.loads(Path("results/balltime", name + ".json").read_text())
        s, rows = d["summary"], d["rows"]
        assert [(r["clip"], r["n"]) for r in rows] == grid
        assert s["labeled"] == s["missing"] + s["wrong"] + s["hit32"] == 192
        assert s["pairs"] == 180
        assert s["missing"] == sum(r["labeled"] and r["point"] is None for r in rows)
        assert s["deadline"] == sum(r["ms"] <= 1000 / 30 for r in rows)
        assert abs(s["fps"] - 1000 / np.mean([r["ms"] for r in rows])) < 1e-6
