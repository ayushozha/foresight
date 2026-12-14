import json
from hashlib import sha256
from threading import Event, Thread

import numpy as np
import pytest

from live_lock import Gate
from livehd_web import stream


def sample(frame, ball=(20, 30)):
    return dict(
        frame=frame,
        ball=ball,
        players=[dict(x=49, y=25, w=10, h=10, pred=[[49, 25]] * 5)],
        forecast=dict(
            pred=[[50, 30]] * 5,
            variants={"both": [[50, 30]] * 5, "linear": [[60, 30]] * 5},
        ),
    )


def test_lock_reveal_missing_target():
    gate = Gate("auto", 2)
    r = sample(5)
    assert gate.annotate(r, 25) == "locked"
    assert not gate.command("resume")
    payload = r["lock"]["payload"]
    assert sha256(payload.encode()).hexdigest() == r["lock"]["sha256"]
    assert json.loads(payload)["due"] == 18
    assert gate.command("reveal") and gate.wait()
    assert not gate.command("lock")
    assert not gate.annotate(sample(17), 25)
    target = sample(18, None)
    assert gate.annotate(target, 25) == "result"
    assert target["result"]["drift"] == {"linear": None, "both": None}
    assert gate.command("resume") and gate.wait()
    assert gate.receipt is None


def test_not_closing_no_auto_pause():
    gate = Gate("auto", 0)
    assert gate.annotate(sample(1, (49, 30)), 25) is None
    assert gate.command("lock")
    assert gate.annotate(sample(2, (49, 30)), 25) == "locked"
    assert gate.command("stop") and not gate.wait()


@pytest.mark.parametrize("length", [2, 5])
def test_no_read_before_reveal_and_early_end(monkeypatch, length):
    calls = []

    class Video:
        def __init__(self, path):
            pass

        def isOpened(self):
            return True

        def get(self, key):
            return 25

        def release(self):
            pass

        def read(self):
            calls.append(1)
            return len(calls) <= length, np.zeros((24, 48, 3), dtype=np.uint8)

    class Engine:
        def __init__(self, fps):
            self.index = 0

        def step(self, frame):
            row = sample(self.index, (20, 30) if self.index == 0 else (53, 34))
            self.index += 1
            return row

    monkeypatch.setattr("livehd_web.cv.VideoCapture", Video)
    gate = Gate("manual", 0)
    rows = stream("", True, Engine, gate)
    assert json.loads(next(rows))["gate"] == gate.id
    assert json.loads(next(rows))["lock"]["due"] == 3
    ready = Event()
    early = []

    def advance():
        ready.set()
        early.append(next(rows))

    t = Thread(target=advance)
    t.start()
    assert ready.wait(1)
    t.join(0.12)
    assert t.is_alive() and len(calls) == 1
    assert gate.command("reveal")
    t.join(3)
    assert len(early) == 1
    if length == 2:
        assert json.loads(next(rows))["unresolved"]
    else:
        assert json.loads(next(rows))["frame"] == 2
        assert json.loads(next(rows))["result"]["drift"]["both"] == 5
    rows.close()


def test_dashboard_and_pause_do_not_share_output():
    from server import app

    client = app.test_client()
    page = client.get("/live").get_data(as_text=True)
    assert page.count('id="lockedComparison"') == page.count('id="compare"') == 1
    assert client.get("/live/unified").is_json
    scores = client.get("/live/specialist").get_json()["joint"]
    for item in scores.values():
        assert item["hit32"] + item["wrong"] + item["missing"] == item["labeled"]
    for data in client.get("/live/telemetry").get_json()["radii"].values():
        assert 0 <= data["p50"] <= data["p80"] <= data["p95"]
        assert data["n"] <= data["eligible"]


def test_unified_upload_entry():
    from live_unified import Unified
    from livehd_web import engine_type
    from server import app

    with app.test_request_context("/live/run?model=unified"):
        assert engine_type() is Unified


def test_external_games_report_all_misses():
    from server import app

    data = app.test_client().get("/live/unified").get_json()["independent"]
    for sport, models in data.items():
        ns = set()
        for metrics in models.values():
            n = metrics.get("visible", metrics.get("labeled"))
            ns.add(n)
            assert n == metrics.get("hit32", metrics.get("found", 0)) + metrics.get(
                "wrong", 0
            ) + metrics.get("missing", 0)
        assert len(ns) == 1, sport
    from livehd_web import AUDIT

    report = AUDIT.parent / "court/initial/tennisfresh/report.json"
    assert data["tennis"]["Court"] == json.loads(report.read_text())["after"]


def test_multi_uses_same_detector_without_hint():
    from livehd_web import engine_type
    from multisport import MultiSport
    from server import app

    for sport in ("football", "cricket", "badminton"):
        with app.test_request_context("/live/run?model=multi&sport=" + sport):
            assert engine_type() is MultiSport
    data = app.test_client().get("/live/unified").get_json()["multi"]
    for row in data.values():
        counts = row["after"]
        assert sum(row["routes"].values()) == counts["frames"]
        assert (
            sum(counts.get(k, 0) for k in ("found", "wrong", "missing"))
            == counts["visible"]
        )


def test_automatic_acceleration_keeps_all_sports():
    from hoopsfast import AcceleratedBasketballDetector
    from livehd_web import engine_type
    from server import app

    with app.test_request_context("/live/run?model=fastmulti"):
        model = engine_type()(30)
        assert isinstance(model.by_sport["basket"], AcceleratedBasketballDetector)
        assert set(model.by_sport) == {"basket", "cricket", "tennis", "football"}
