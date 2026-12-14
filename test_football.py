import json
from collections import Counter

from football_audit import ROOT, digest, measure, verify
from server import app


def test_every_window_scored():
    plan = verify()
    report = json.loads((ROOT / "score.json").read_text())
    assert report["plan"] == plan
    assert report["hash"] == digest(ROOT / "predictions.json")
    assert {(w["clip"], w["start"]) for w in report["windows"]} == {
        (clip, j) for clip in plan["clips"] for j in plan["windows"]
    }
    total = Counter()
    for w in report["windows"]:
        total.update(measure(w["rows"], w["truth"], plan))
    assert total == report["total"]
    assert total["frames"] == len(plan["clips"]) * len(plan["windows"]) * (
        plan["frames"] - plan["warmup"]
    )
    assert total["found"] + total["wrong"] + total["missing"] == total["visible"]


def test_misses_and_wrong_ball():
    plan = dict(hit_radius_720p=32, warmup=0, horizons=[1])
    truth = [{"1": [0, 0]}, {"1": [10, 0]}]
    assert measure([None, None], truth, plan)["n1"] == 1
    row = dict(p=[90, 0], trace=[[0, 0]] * 3, pred=[[10, 0]])
    assert measure([row, None], truth, plan)["hit1"] == 0
    assert measure([row, None], [truth[0], {"2": [10, 0]}], plan)["n1"] == 0


def test_resources():
    c = app.test_client()
    assert c.get("/football").status_code == 200
    assert c.get("/football/media/event").get_json()["target"]
    assert c.get("/football/frame/SNMOT-116/105").status_code == 200
    assert c.get("/football/frame/SNMOT-116/1").status_code == 404
    assert c.post("/football/scan").status_code == 403
    for name in ("match", "turn", "wide", "steal"):
        assert (
            c.get("/football/media/" + name, headers={"Range": "bytes=0-9"}).status_code
            == 206
        )
