import cv2 as cv
import numpy as np
import pytest

import hoopsfast as fast
from detect import model
from hoopsfast_bench import DEV
from hoopsnext import proposals
from sprint_data import sequence
from sprint_heat import net


@pytest.mark.parametrize("size", [(512, 288), (960, 540), (384, 512)])
def test_decoding_matches_original_cpu(size):
    image = cv.resize(sequence(DEV)[0][0, ..., ::-1].copy(), size)
    expected = proposals(image)
    decoded = fast.candidates(image, net("../rematch/hoop"), model())
    np.testing.assert_allclose(decoded, expected, atol=1e-4)


def test_unavailable(monkeypatch):
    monkeypatch.setattr(fast.ort, "get_available_providers", lambda: [])
    detector = fast.AcceleratedBasketballDetector()
    assert not detector.accelerated
    image = sequence(DEV)[0][0, ..., ::-1].copy()
    assert detector.update(image) == fast.BasketballDetector().update(image)


def test_reset():
    detector = fast.AcceleratedBasketballDetector()
    image = sequence(DEV)[0][0, ..., ::-1].copy()
    point = detector.update(image)
    detector.reset()
    assert detector.point is None and detector.prev is None
    assert detector.update(image) == pytest.approx(point, abs=0.01)
