import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from livehd import HORIZONS, Feedback, Stream, offsets
from livehd_audit import measure
from livehd_data import plan
from livehd_web import SAMPLES
from motionhd import VARIANTS
from server import app


def test_delayed_feedback():
    feedback = Feedback(25)
    assert offsets(25) == [3, 6, 13, 25, 50]
    assert feedback.observe([1, 0], [[0, 0]] * 5) == [None] * 5
    for _ in range(2):
        feedback.observe(None, None)
    assert feedback.observe([3, 4], None) == [5, None, None, None, None]
    assert feedback.observe(None, None) == [None] * 5


def test_no_cherry_picking():
    data = plan()
    assert data == json.loads(Path("results/livehd/selection.json").read_text())
    items = data["windows"]
    assert len({r["key"] for r in items}) == len(items) == 53
    assert {r["game"] for r in items if r["sport"] == "football"} == {"6", "9"}
    assert all(r["count"] == 100 for r in items)
    assert min(r["start"] for r in items if r["sport"] == "basketball") >= 12


def test_misses_and_same_ball():
    rows = [{"variants": {}, "ball": None} for _ in range(61)]
    gt = [{"a": [50, 50]} for _ in rows]
    rows[0] = {"ball": [50, 50], "variants": {v: [[50, 50]] * 5 for v in VARIANTS}}
    gt[3] = {"b": [50, 50]}
    s = measure(rows, gt, 30, 32)
    assert s["found"] == 1 and s["missing"] == 60
    assert s["n100"] == 56 and s["both100"] == 0 and s["n2000"] == 1
    assert s["both2000"] == 1
    rows[0]["ball"] = [0, 0]
    s = measure(rows, gt, 30, 32)
    assert s["wrong"] == 1 and s["both2000"] == 0
    assert all(s[f"{v}{h}"] == 0 for v in VARIANTS for h in HORIZONS)
    with pytest.raises(ValueError):
        measure(rows, gt[:-1], 30, 32)


def test_stream_causality_and_serialization():
    src = cv.VideoCapture(str(SAMPLES["football"]))
    seq = [src.read()[1] for _ in range(8)]
    src.release()
    a = Stream(25)
    b = Stream(25)
    for im in seq:
        row = a.step(im)
        other = b.step(im.copy())
        row.pop("ms")
        other.pop("ms")
        assert row == other
        json.dumps(row, allow_nan=False)
        assert len(row["residual"]) == 5
    assert len(row["players"]) > 0
    assert row["field"]["visible_size_px"]


def test_routes_and_isolation():
    c = app.test_client()
    h = {"X-Foresight": "local"}
    assert c.get("/live").status_code == 200
    assert c.post("/live/run").status_code == 403
    assert c.post("/live/run?sample=../../foo", headers=h).status_code == 404
    items = c.get("/live/samples").get_json()["samples"]
    assert {f"cricket-{n}" for n in range(1, 16)} <= set(items)
    for name in items:
        assert c.get("/live/still?sample=" + name).mimetype == "image/jpeg"
    path = "/live/camera/" + c.post("/live/camera?fps=25", headers=h).get_json()["id"]
    assert c.post(path, headers=h, data=b"x").status_code == 400
    raw = cv.imencode(".jpg", np.zeros((144, 256, 3), np.uint8))[1].tobytes()
    result = c.post(path, data=raw, content_type="image/jpeg", headers=h)
    assert result.get_json()["frame"] == 0
    assert c.post(path + "?stop=1", headers=h).status_code == 204
    assert c.post(path, headers=h).status_code == 404


def test_tensor_preparation_idempotent(tmp_path):
    from livehd_queue import normalize

    raw = np.array([[[[255, 50, 12]]]], np.uint8)
    path = tmp_path / "frames.npy"
    np.save(path, raw)
    hash1 = normalize(path)
    assert hash1 == normalize(path)
    assert np.array_equal(np.load(path), raw[..., ::-1])
    assert np.array_equal(np.load(tmp_path / "raw_rgb.npy"), raw)


def test_player_matching_and_misses():
    from livehd_people import compare, matches

    box = dict(x=5.0, y=8.0, w=4.0, h=8.0, id=4, velocity=[0, 0], pred=[[5, 8]] * 5)
    truth = {"one": [5.0, 8.0, 4.0, 8.0], "two": [5.0, 8.0, 4.0, 8.0]}
    assert len(matches([box], truth)) == 1
    rows = [[box], [dict(box, id=5)], [], []]
    counts = compare(rows, [truth] * 4, 30)
    assert counts["matched"] == 2 and counts["labeled"] == 8
    assert counts["switch"] == 1
    assert counts["n100"] == 2 and counts["hit100"] == 1


def test_committed_evidence():
    from livehd_audit import LOCK, ROOT, digest, manifest

    assert manifest() == json.loads(LOCK.read_text())
    c = app.test_client()
    data = c.get("/live/report").get_json()
    assert {"football", "cricket", "indexed"} <= data["sports"].keys()
    for sport, stats in data["sports"].items():
        folder = ROOT / ("run-" + sport)
        assert (
            digest(folder / "predictions.jsonl")
            == data["details"][sport]["predictions"]
        )
        assert stats["frames"] == stats.get("unlabeled", 0) + stats["visible"]
        assert stats["visible"] == sum(
            stats.get(k, 0) for k in ["found", "wrong", "missing"]
        )
        assert c.get("/live/scores?sport=" + sport).status_code == 200
        assert c.get("/live/selection?sport=" + sport).status_code == 200
        for h in HORIZONS:
            n = stats.get(f"n{h}", 0)
            assert all(
                stats.get(f"{k}{h}", 0) + stats.get(f"abstain{h}", 0) <= n
                for k in VARIANTS
            )
    assert c.get("/live/scores?sport=../foo").status_code == 404
    records = c.get("/live/telemetry").get_json()
    for clip in records["browser"]:
        assert len(clip["latencies"]) == clip["count"]
        assert len(clip["inference"]) == clip["count"]


def test_camera_skip_resets_history():
    engine = Stream(30)
    src = cv.VideoCapture(str(SAMPLES["football"]))
    row = engine.step(src.read()[1])
    engine.skip(3)
    other = engine.step(src.read()[1])
    src.release()
    assert other["frame"] == row["frame"] + 4 and other["shift"] == [0, 0]


def test_cricket_option():
    client = app.test_client()
    response = client.get("/live/specialist")
    scores = response.get_json()["scores"]
    assert scores["auto"]["total"]["frames"] == scores["adaptive"]["total"]["frames"]
    response = client.post(
        "/live/run?sample=cricket-1&model=adaptive",
        headers={"X-Foresight": "local"},
        buffered=False,
    )
    with response:
        stream = iter(response.response)
        assert json.loads(next(stream))["fps"] > 0
        assert json.loads(next(stream))["frame"] == 0


def test_live_sport_choices():
    client = app.test_client()
    samples = client.get("/live/samples").get_json()["samples"]
    assert {f"cricket-{i}" for i in range(1, 16)} <= set(samples)
    for page in ["/live", "/football", "/"]:
        assert b"/live?sport=cricket&amp;model=adaptive" in client.get(page).data
    from livehd_web import engine_type

    with app.test_request_context("/live/run?model=broadcast"):
        assert engine_type().__name__ == "BroadcastStream"
    with app.test_request_context("/live/run"):
        assert engine_type() is Stream
    report = client.get("/live/specialist").get_json()
    for v in report["broadcast"].values():
        assert v["hit32"] + v["missing"] + v["wrong"] == v["labeled"]


def test_cricket_motion_replay():
    from livehd_motion import CricketMotion
    from livehd_web import engine_type, stream

    with app.test_request_context("/live/run?model=motion"):
        assert engine_type() is CricketMotion
    replay = stream(SAMPLES["cricket-1"], fast=True, engine_class=CricketMotion)
    try:
        assert json.loads(next(replay))["fps"] > 0
        for i in range(2):
            r = json.loads(next(replay))
            assert r["frame"] == i and r["jpg"].startswith("/9j/")
    finally:
        replay.close()
    data = app.test_client().get("/live/specialist").get_json()["motion"]
    for key in ["stills", "synthetic"]:
        result = data[key]["auto_new"]
        assert result["hit"] + result["wrong"] + result["missing"] == result["labeled"]
