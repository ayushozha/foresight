import hashlib
import json

import cv2 as cv
import numpy as np
import pytest

import scenefinal as scene
from scenefinal_data import images


def test_split():
    data = json.loads((scene.ROOT / "manifest.json").read_text())
    train = {signature for _, _, dev, signature in data if not dev}
    valid = {signature for _, _, dev, signature in data if dev}
    assert train and valid and train.isdisjoint(valid)
    report = json.loads((scene.ROOT / "report.json").read_text())
    assert len(data) == sum(report["train"].values()) + sum(
        d["n"] for d in report["dev"].values()
    )
    for name, value in report["sha256"].items():
        assert hashlib.sha256((scene.ROOT / name).read_bytes()).hexdigest() == value


def test_inference():
    data, _, _ = next(images())
    frame = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    result = scene.predict(frame)
    scores = result["probabilities"]
    assert set(scores) == {"tennis", "basket", "cricket", "football"}
    assert scene.route(frame) == result["label"] == max(scores, key=scores.get)
    assert sum(scores.values()) == pytest.approx(1)
    assert result["confidence"] == max(scores.values())


def test_tie(monkeypatch):
    monkeypatch.setattr(scene, "encode", lambda frame: np.zeros(576))
    monkeypatch.setattr(
        scene, "head", lambda: (np.zeros((4, 576)), np.zeros(4), list("abcd"))
    )
    assert scene.predict(None)["uncertain"]
