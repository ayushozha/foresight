import cv2 as cv
import numpy as np
import pytest

import player_accel
import studio_runtime
from livehd_web import live_engine
from server import app
from studio_realtime import Realtime, follow


def test_route():
    with app.test_request_context("/live/camera?model=realtime"):
        assert live_engine() is Realtime


def test_flow_translation_and_loss():
    image = np.zeros((288, 512, 3), np.uint8)
    cv.rectangle(image, (95, 95), (105, 105), (255, 255, 255), -1)
    players = [{"x": 250, "y": 250}, {"x": 515, "y": 540}]
    tracked = follow(image, np.roll(image, 4, axis=1), players)
    assert len(tracked) == 1
    assert tracked[0]["x"] == pytest.approx(260, abs=0.2)
    assert players[0]["x"] == 250


def test_cut_discards_old_forecasts_and_updates_each_frame(monkeypatch):
    import multisport

    class Detector:
        count = 0

        def reset(self):
            self.count = 0

        def update(self, frame, shift):
            self.count += 1
            return [500 + self.count, 400, 0.9]

    monkeypatch.setattr(studio_runtime, "fresh_detector", lambda _: Detector())
    monkeypatch.setattr(multisport, "predict", lambda _: {"label": "football"})
    monkeypatch.setattr(player_accel, "people", lambda _: [])
    engine = Realtime(30)
    frame = np.zeros((720, 1280, 3), np.uint8)
    rows = [engine.step(frame) for _ in range(10)]
    assert [r["frame"] for r in rows] == list(range(10))
    assert rows[-1]["residual"][0] is not None
    assert len(rows[-1]["forecast"]["pred"]) == 5
    assert engine.detector.count == 10
    new = engine.step(255 - frame)
    assert new["residual"] == [None] * 5
    assert new["forecast"] is None
    assert engine.detector.count == 1


def test_short_skip_retains_only_schedule(monkeypatch):
    from ballpaths import Paths

    def fake_model(_):
        ball = Paths.__new__(Paths)
        ball.reset()
        return ball

    monkeypatch.setattr(studio_runtime, "fresh_detector", fake_model)
    monkeypatch.setattr(player_accel, "people", lambda _: [])
    engine = Realtime(30)
    engine.scene = {"label": "football"}
    ball = engine.detector
    ball.previous = np.zeros((10, 10))
    ball.paths.append("obsolete")
    ball.next_check, ball.age, ball.recheck = "context", 1, False
    engine.skip(1)
    assert ball.previous is None and not ball.paths
    assert (ball.next_check, ball.age, ball.recheck) == ("context", 1, False)
    engine.skip(5)
    assert (ball.next_check, ball.age, ball.recheck) == ("box", 0, True)


def test_league_route_and_external_scores():
    with app.test_request_context("/live/run?model=league"):
        assert live_engine() is studio_runtime.StudioLeague
    with app.test_client() as client:
        report = client.get("/live/football-report").get_json()
    assert report["baseline"]["clips"].keys() == report["winner"]["clips"].keys()
    for method in report.values():
        data = method["stats"]
        assert data["hit32"] + data["wrong"] + data["missing"] == data["labeled"]
        assert sum(r["hit32"] for r in method["clips"].values()) == data["hit32"]


def test_compact_model_retains_source_clock(monkeypatch):
    from studio_realtime import StudioRush

    class Compact:
        def reset(self):
            self.previous = None

    with app.test_request_context("/live/camera?model=rush"):
        assert live_engine() is StudioRush
    monkeypatch.setattr(studio_runtime, "fresh_detector", lambda _: Compact())
    monkeypatch.setattr(player_accel, "people", lambda _: [])
    engine = StudioRush(30)
    engine.detector.previous = "obsolete"
    engine.skip(1)
    assert engine.detector.previous is None
    assert engine.index == engine.gap == 1
