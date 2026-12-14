import json

import numpy as np

import hoopsnext as h
from hoopsnext_audit import COMMIT, IDS, LOCK, METHODS, SETS, digest, prior, score


def test_original_coordinates(monkeypatch):
    class Stub:
        def get_inputs(self):
            return [type("Input", (), {"name": "images"})]

        def run(self, _, inputs):
            assert inputs["images"].shape == (1, 3, h.SIDE, h.SIDE)
            x, y, w, t = h.VIEWS[1]
            return [
                np.array(
                    [[[x + 0.75 * w], [y + 0.25 * t], [12], [12], [0.91]]], np.float32
                )
            ]

    monkeypatch.setattr(h, "net", lambda _: Stub())
    monkeypatch.setattr(h, "boxes", lambda *_: [])
    detector = h.BasketballDetector()
    for a, b in [(320, 240), (640, 360), (1280, 720)]:
        x, y, c = detector.update(np.zeros((b, a, 3), np.uint8))
        np.testing.assert_allclose([x, y, c], [0.75 * a, 0.25 * b, 0.91])
    detector.reset()
    assert detector.point is detector.prev is None


def test_brief_flow_only():
    det = h.BasketballDetector()
    im = np.random.default_rng(8).integers(0, 255, (160, 320, 3), dtype=np.uint8)
    assert det.choose(im, np.array([[160, 80, 18, 18, 0.8, 0]]), np.zeros(2))
    for _ in range(2):
        assert det.choose(im, [], np.zeros(2))[2] < 0.8
    assert det.choose(im, [], np.zeros(2)) is None


def test_sources():
    config = json.loads(h.MODEL.read_text())
    assert config["dev"] == 5
    assert {f"results/sprint/data/train-basket-{i}-1.npz" for i in range(1, 6)} == set(
        config["shards"]
    )
    assert set(IDS).isdisjoint(prior.SPLIT)
    assert set(IDS).union(prior.SPLIT) == set(range(1, 21))


def test_report():
    lock = json.loads(COMMIT.read_text())
    assert lock["lock"] == digest(LOCK)
    assert len(lock["outputs"]) == len(METHODS) * sum(map(len, SETS.values()))
    report = score()
    assert report == json.loads((h.ROOT / "report.json").read_text())
    for cohort, n in [("heldout", 1440), ("regression", 480)]:
        for method in METHODS:
            t = report[cohort][method]["total"]
            assert t["frames"] == n == t["visible"] + t["unlabeled"]
            assert t["visible"] == t["found"] + t["missing"] + t["wrong"]
