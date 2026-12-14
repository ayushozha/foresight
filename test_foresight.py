import json
from pathlib import Path

import numpy as np

from comparison import compare
from motion import forecast
from server import app, labels, samples, transfer


def test_paired():
    assert compare() == json.loads(Path("results/comparison.json").read_text())


def test_coverage():
    assert len(samples) == 19
    assert set(labels) == {k for k, v in samples.items() if v.get("pred")}
    assert (
        sum(samples[k]["pred"]["pocket"] == v["pocket"] for k, v in labels.items()) == 4
    )
    assert (
        sum(
            (samples[k]["updates"] or [samples[k]["pred"]])[-1]["pocket"] == v["pocket"]
            for k, v in labels.items()
        )
        == 6
    )


def test_stream():
    for n, r in transfer.items():
        response = app.test_client().post(
            "/stream/" + n, json={"rate": 1}, headers={"X-Foresight": "local"}
        )
        data = [json.loads(x) for x in response.data.splitlines()]
        assert len(data) == len(r["labels"])
        for a, b, ref in zip(data[1:-1], data[2:], r["rows"], strict=True):
            assert a.get("prediction") == b["prior"]
            assert a["frame"] < b["frame"] == ref["frame"]
            if b["prior"] is None:
                assert ref["error"] is None
            else:
                assert (
                    abs(
                        np.linalg.norm(np.subtract(b["prior"], ref["observed"]))
                        - ref["error"]
                    )
                    < 0.01
                )


def test_linear():
    assert np.allclose(forecast(np.array([2, 0]), np.array([3, 2]), 1, 0.5), [3.5, 3])


def test_no_external_post():
    assert app.test_client().post("/pan/new75").status_code == 403


def test_world():
    data = app.test_client().get("/world").json
    assert len(data) == 11
    valid = [r for d in data for r in d["rows"] if r["truth"]]
    assert len(valid) == 42
    for k, expected in [("pan", 3), ("mix", 4), ("basic", 10)]:
        assert sum(r["errors"][k] <= r["diameter"] for r in valid) == expected
    for row in valid:
        assert np.allclose(np.mean([row["basic"], row["pan"]], axis=0), row["mix"])


def test_fresh_upload_with_cached_generation(monkeypatch, tmp_path):
    import shutil

    import horizon
    import server

    clip = Path("clips/sport2.mp4")
    monkeypatch.setattr(server, "clips", tmp_path)
    monkeypatch.setattr(horizon, "ROOT", tmp_path / "generated")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "clips").mkdir()
    monkeypatch.setattr(server, "clips", tmp_path / "clips")

    def replay(d):
        for file in ["output.mp4", "run.json"]:
            shutil.copy(server.res / "horizon/sport2" / file, d / file)

    monkeypatch.setattr(horizon, "render", replay)
    headers = {"X-Foresight": "local"}
    client = app.test_client()
    with (server.base / clip).open("rb") as f:
        name = client.post(
            "/motionfile", headers=headers, data={"file": (f, "sport.mp4")}
        ).json["name"]
    d = client.post(
        "/world/" + name,
        headers=headers,
        json={"seeds": [[1135, 144], [1029, 116]], "gap": 2, "radius": 24, "start": 11},
    ).json
    assert len(d["rows"]) == 4
    assert all(r["pan"] for r in d["rows"])
    assert (horizon.ROOT / d["name"] / "real3.jpg").exists()


def test_scene_freeze_and_holdout():
    import field
    import scene_eval

    audit = scene_eval.audit()
    lock = json.loads((field.ROOT / "locked.json").read_text())
    assert field.sha(field.ROOT / "field.frozen") == lock["source"]
    assert set(lock["model"]["train"]).isdisjoint(
        x["sha"] for x in lock["test"].values()
    )
    assert len(audit["errors"]) == 36
    assert sum(r["student"] <= 8 for r in audit["errors"]) == 11
    assert sum(r["velocity"] <= 8 for r in audit["errors"]) == 16
    assert sum(r["hold"] <= 8 for r in audit["errors"]) == 9
    assert field.fit()["gains"] == lock["model"]["gains"]


def test_scene():
    data = app.test_client().get("/field").json
    assert len(data["points"]) == 23
    assert len(data["cases"]) == 4
    assert (
        data["cases"]["forecast"]["meta"]["seed"]
        == data["cases"]["press"]["meta"]["seed"]
    )
    assert (
        data["cases"]["repeat"]["meta"]["prompt"]
        == data["cases"]["forecast"]["meta"]["prompt"]
    )
    assert data["soccer"]["24"]["pan"][0] is None
    assert len(data["soccer"]["24"]["pan"]) == 23
    assert data["cases"]["forecast"]["tracks"][24][0] is None
    assert app.test_client().post("/flow").status_code == 403


def test_field_media():
    with app.test_client() as client:
        for name in ("original", "forecast", "press", "switch", "repeat"):
            with client.get("/field/" + name, headers={"Range": "bytes=0-31"}) as res:
                assert res.status_code == 206
                assert len(res.data) == 32


def test_auto_replay_matches_saved_predictions():
    from auto_eval import ROOT, collect, summarize

    actual = collect()
    saved = json.loads((ROOT / "predictions.json").read_text())
    assert len(saved) == len(actual) == 18
    for now, ref in zip(actual, saved, strict=True):
        assert now["clip"] == ref["clip"] and now["frame"] == ref["frame"]
        assert now["detections"] == ref["detections"]
    for rec in summarize():
        assert len(rec["errors"]) == len(rec["baseline"]) <= rec["eligible"]
        assert rec["found"] <= rec["targets"]


def test_auto_video_no_seeds():
    import io

    from auto_eval import cv, getframe

    client = app.test_client()
    v = cv.VideoCapture("clips/sport1.mp4")
    prior = []
    for i in [6, 10]:
        image = cv.imencode(".jpg", getframe(v, i))[1].tobytes()
        data = client.post(
            "/auto/detect",
            headers={"X-Foresight": "local"},
            data={
                "prev": json.dumps(prior),
                "frame": (io.BytesIO(image), "f.jpg"),
                "dt": ".16",
                "t": ".5",
            },
        ).json
        prior = data["objects"]
    assert any(o["kind"] == "ball" for o in prior)
    assert sum("derived" in o for o in prior) > 10
    assert client.post("/auto/simulate").status_code == 403


def test_cut_and_cross_class():
    from detect import link

    p = dict(x=12, y=14, h=20, kind="person")
    assert not link([p], [p], 1)
    assert not link([p], [dict(p, kind="ball")], 0.04)
    assert not link([p], [dict(p, x=890)], 0.04)
