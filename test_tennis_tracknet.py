import json

import cv2 as cv
import numpy as np
import pytest

import tennis_tracknet as track
from courthd_labels import labels
from tennis_tracknet_score import tally


def test_causal_order():
    images = [np.full((2, 3, 3), [n, n + 1, n + 2], np.uint8) for n in (10, 20, 30)]
    x = track.pack(images)
    np.testing.assert_allclose(x[0, 0] * 255, [30, 31, 32, 20, 21, 22, 10, 11, 12])
    assert x.dtype == np.float32


def test_original_postprocessing(monkeypatch):
    def hough(mask, typ, **kwargs):
        assert typ == cv.HOUGH_GRADIENT
        assert kwargs == dict(
            dp=1, minDist=1, param1=50, param2=2, minRadius=2, maxRadius=7
        )
        assert mask[0, :6].tolist() == [0, 255, 255, 255, 0, 0]
        return np.array([[[12.5, 7, 3], [22.0, 29.0, 3]]], np.float32)

    monkeypatch.setattr(cv, "HoughCircles", hough)
    heat = np.zeros((360, 640), np.int64)
    heat[0, :6] = [0, 1, 127, 128, 129, 255]
    assert track.center(heat) == [25.0, 14.0]


def test_csv_policy_and_warmup(tmp_path):
    source = tmp_path / "ref.csv"
    source.write_text(
        "frame,ball_x,ball_y\nframe_000,1910,10\nframe_002,300,300\nframe_003,330,330\n"
    )
    active, literal, s = labels(source, (1080, 1920), 4)
    assert s["missing"] == [1] and s["corner"] == 1 and s["noncorner"] == 2
    rows = [
        dict(frame=i, ball=v) for i, v in enumerate([None, None, [200, 200], [50, 40]])
    ]
    assert tally(rows, active) == dict(visible=2, missing=0, found=1, wrong=1)
    assert tally(rows, literal) == dict(visible=3, missing=1, found=1, wrong=1)
    rows[0]["ball"] = [0, 0]
    with pytest.raises(ValueError):
        tally(rows, literal)
    source.write_text("frame,ball_x,ball_y\nframe_002,3,6\nframe_002,5,9\n")
    with pytest.raises(ValueError):
        labels(source, (1080, 1920), 4)


def test_bound_weights_and_metrics():
    d = json.loads((track.ROOT / "freeze.json").read_text())
    assert d["code"] == track.digest(track.ROOT.parents[1] / "tennis_tracknet.py")
    assert d["sha256"] == track.digest(track.CHECKPOINT) == track.SHA
    assert len(d["videos"]) == 10
    for name, expected in track.read(track.FOLDER / "report_commit.json").items():
        assert track.digest(track.FOLDER / name) == expected
