import json

import cv2 as cv
import numpy as np

from sprint_data import ROOT
from sprint_eval import infer, score
from sprint_live import student
from sprint_motion import forecast, movement
from sprint_native import project


def test_motion_separation():
    a = np.random.default_rng(2).integers(0, 255, (288, 512, 3), dtype=np.uint8)
    b = cv.warpAffine(a, np.float32([[1, 0, 6], [0, 1, -2]]), (512, 288))
    np.testing.assert_allclose(movement(a, b), [6, -2], atol=0.5)
    xy = [[4, 7], [10, 5], [16, 3]]
    v = forecast(xy, [[6, -2], [6, -2]], student())
    np.testing.assert_allclose(v, project([16, 3, 0, 0, 0, 0, 6, -2]), atol=1e-8)


def test_no_future_leak():
    frames = np.random.default_rng(3).integers(0, 255, (5, 288, 512, 3), dtype=np.uint8)
    a = infer(frames, student())[0]
    frames[3:] = 0
    b = infer(frames, student())[0]
    assert a[:3] == b[:3]


def test_missing_counts_as_miss():
    rows = [dict(p=None, pred=None, camera=[0, 0]) for _ in range(8)]
    stats = score(rows, np.ones((8, 2)), student())
    assert stats["errors"]["3"]["eligible"] == 3
    assert stats["errors"]["3"]["hits"] == 0


def test_training_sources():
    assert all(min(count) > 0 for count in student()["train_counts"])
    assert len(json.loads((ROOT / "fast.json").read_text())) == 11
    assert len(np.load(ROOT / "demo.npz")["tracks"]) > 0


def test_heat_causal_and_sealed():
    from pathlib import Path

    from sprint_compare import digest, newer

    for filename, expected in json.loads((ROOT / "heat-lock.json").read_text()).items():
        assert digest(Path(filename)) == expected
    frames = np.random.default_rng(7).integers(0, 255, (5, 288, 512, 3), dtype=np.uint8)
    before = newer(frames, student())[0]
    frames[3:] = 0
    assert before[:3] == newer(frames, student())[0][:3]


def test_summary_coverage():
    rows = json.loads((ROOT / "compare.json").read_text())["results"]
    assert len(set(d["digest"] for d in rows)) == len(rows)
    for d in rows:
        assert d["before"]["visible"] == d["visible"]
        for k, r in d["errors"].items():
            assert d["before"]["errors"][k]["eligible"] == r["eligible"]
            assert r["hits"] <= len(r["errors"]) <= r["eligible"]


def test_view_court():
    from sprint_route import court

    frame = np.zeros((288, 512, 3), np.uint8)
    assert not court(frame)
    for a, b in [
        ((180, 60), (85, 230)),
        ((332, 60), (427, 230)),
        ((180, 60), (332, 60)),
        ((85, 230), (427, 230)),
    ]:
        cv.line(frame, a, b, (255, 255, 255), 2)
    assert court(frame)
