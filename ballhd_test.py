"""Check data separation, causal inference and missing measurements."""

import json

import cv2 as cv
import numpy as np
import pytest

from ballhd import ROOT, BallDetector
from ballhd_data import DEV, TRAIN, download


def test_partition():
    games = json.loads((ROOT / "games.json").read_text())
    assert not set(TRAIN) & set(DEV)
    assert set(TRAIN + DEV) == set(games["4"])
    assert not set(TRAIN + DEV) & set(games["6"] + games["9"])
    with pytest.raises(ValueError, match="Reserved"):
        download(clips=games["6"])
    source = json.loads((ROOT / "amateur" / "manifest.json").read_text())
    assert source["images"] and all(
        p.startswith("images/train/club_") for p in source["images"]
    )


def test_reset_and_frame_scale():
    detector = BallDetector()
    frame = cv.imread(str(ROOT / DEV[0] / "000225.jpg"))
    assert frame.shape == (1080, 1920, 3)
    p = detector.update(frame)
    assert p is not None and 0 <= p[0] < 1920 and 0 <= p[1] < 1080 and 0 < p[2] <= 1
    detector.update(np.zeros_like(frame))
    detector.reset()
    assert np.allclose(detector.update(frame), p)
    detector.reset()
    small = cv.resize(frame, (960, 540))
    q = detector.update(small)
    assert np.allclose(q, [p[0] / 2, p[1] / 2, p[2]])


def test_no_invented_measurement():
    det = BallDetector()
    scores = np.zeros((135, 240), dtype=np.float32)
    det.logits = lambda _: scores
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    scores[15, 20] = 25
    assert det.update(frame)[2] > 0.95
    scores[15, 20] = 0
    for _ in range(3):
        assert det.update(frame, shift=(1, 1)) is None
    assert det.point is None


def test_training_only_calibration():
    from ballhd_light import CALIBRATION, ExposureDetector, levels

    config = json.loads(CALIBRATION.read_text())
    assert config["source"] == TRAIN
    det = ExposureDetector()
    image = cv.imread(str(ROOT / DEV[0] / "000225.jpg"))
    darker = cv.convertScaleAbs(image, alpha=0.55)
    assert np.count_nonzero(levels(darker) < det.dark) >= 2
    a = det.update(image)
    det.reset()
    b = det.update(darker)
    assert a and b and np.linalg.norm(np.array(a[:2]) - b[:2]) < 32


def test_ensemble_returns_fused_evidence():
    from ballhd_light import EnsembleDetector

    detector = EnsembleDetector()
    frame = cv.imread(str(ROOT / DEV[0] / "000225.jpg"))
    pred = detector.update(frame)
    assert pred and 0 < pred[2] <= 1
    batch = np.zeros((1, 5, 540, 960), np.float32)
    a = detector.model.run(None, {"clip": batch})[0][0, 0]
    b = detector.other.model.run(None, {"clip": batch})[0][0, 0]
    assert np.allclose(detector.infer(batch), (a + b) / 2)
    detector.reset()
    assert np.allclose(detector.update(frame), pred)
