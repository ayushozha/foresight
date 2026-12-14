from unittest.mock import patch

import numpy as np
import pytest

import livehd
import studio_runtime as runtime
from ballpaths import Paths
from livehd_web import live_engine
from server import app


class Dummy:
    def reset(self):
        self.history = []


def test_independent_streams():
    model = Paths.__new__(Paths)
    model.model = object()
    model.quick = Dummy()
    model.second = Dummy()
    with patch.object(runtime, "_template", return_value=model):
        a, b = runtime.StudioHD(25), runtime.StudioHD(30)
        for name, detector in a.by_sport.items():
            other = b.by_sport[name]
            assert detector.model is other.model
            assert detector.paths is not other.paths
            assert detector.quick is not other.quick
            assert detector.second is not other.second
            detector.paths.append("a")
            other.reset()
            assert detector.paths == ["a"]
        assert a.predictor is not b.predictor


@pytest.mark.parametrize(
    "key,expected", [("studiohd", runtime.StudioHD), ("studiofast", runtime.StudioFast)]
)
def test_stream_route(key, expected):
    with app.test_request_context("/live/run?model=" + key):
        assert live_engine() is expected


def test_gap_clock_and_feedback(monkeypatch):
    monkeypatch.setattr(runtime, "fresh_detector", lambda name: Dummy())
    engine = runtime.StudioFast(30)
    image = np.zeros((720, 1280, 3), np.uint8)
    monkeypatch.setattr(livehd, "boxes", lambda *args: [])
    monkeypatch.setattr(livehd, "movement", lambda *args: [0, 0])
    observations = iter([[100 + i * 3, 100] for i in range(4)])
    monkeypatch.setattr(
        engine, "locate", lambda *args: (next(observations), 0.8, "test")
    )
    rows = []
    for i in range(4):
        if i:
            engine.skip(2)
        rows.append(engine.step(image))
    assert [r["frame"] for r in rows] == [0, 3, 6, 9]
    assert engine.predictor.clock == pytest.approx(10 / 30)
    assert engine.predictor.dt == pytest.approx(1 / 30)
    assert rows[-1]["forecast"]["velocity"][0] == pytest.approx(30)
    assert rows[-1]["residual"][0] is not None
    assert all(x is None for x in list(engine.feedback.history)[-3:-1])
    engine.skip(1)
    engine.skip(5)
    assert engine.index == 16
    assert not engine.predictor.history and engine.prev is None
