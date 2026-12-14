"""Check image-driven association, reset, and scoring coverage."""

import json

import cv2 as cv
import numpy as np
import pytest

from ballhd_data import DEV, ROOT, TRAIN, WINDOWS
from ballpaths import OUT, VARIANTS, Paths, correspondence


def test_local_motion():
    image = np.random.default_rng(19).integers(256, size=(128, 180), dtype=np.uint8)
    first = np.array((65.0, 64.0))
    delta = np.array((10.0, -8.0))
    changed = cv.warpAffine(
        image, np.float32([[1, 0, delta[0]], [0, 1, delta[1]]]), image.shape[::-1]
    )
    center, score = correspondence(image, changed, first, first, 25, 11)
    np.testing.assert_array_equal(center, first + delta)
    assert score > 0.99


def test_flat_background_cannot_be_a_track():
    frame = np.zeros((100, 220), np.uint8)
    p = np.array((80.0, 50.0))
    assert correspondence(frame, frame, p, p, 27, 10) is None


def test_fit_training_only():
    data = json.loads((OUT / "fit.json").read_text())
    assert data["clips"] == TRAIN and set(TRAIN).isdisjoint(DEV)
    assert data["pairs"] > 0


def test_development_complete():
    expected = [
        (clip, n) for clip in DEV for start in WINDOWS for n in range(start, start + 16)
    ]
    for key in VARIANTS:
        doc = json.loads((OUT / (key + ".json")).read_text())
        assert [(r["clip"], r["n"]) for r in doc["rows"]] == expected
        s = doc["summary"]
        assert s["labeled"] == s["hit32"] + s["missing"] + s["wrong"] == 192
        assert s["frames"] == 240 and s["pairs"] == 180


def test_reset():
    detector = Paths("large")
    image = cv.imread(str(ROOT / DEV[0] / f"{WINDOWS[0]:06d}.jpg"))
    one = detector.update(image)
    assert detector.paths
    detector.update(cv.flip(image, 1))
    detector.reset()
    assert not detector.paths and detector.previous is detector.second.previous is None
    two = detector.update(image)
    assert one and two
    np.testing.assert_allclose(one, two, atol=1e-4)


def test_unknown_variant():
    with pytest.raises(ValueError):
        Paths("unknown")
