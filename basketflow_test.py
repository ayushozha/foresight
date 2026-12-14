import numpy as np

import basketflow
from basketflow_data import sets
from basketflow_fit import report


def test_sources():
    jobs = sets()
    assert {k: len(v) for k, v in jobs.items()} == {
        "train": 159,
        "dev": 237,
        "orlando": 64,
        "other": 24,
    }
    assert all("new-york-knicks-game-1-" in n for n in jobs["train"])
    assert all("new-york-knicks-game-4-" in n for n in jobs["dev"])
    assert all("orlando-magic-" in n for n in jobs["orlando"])
    assert all(n.startswith("other/test/") for n in jobs["other"])


def test_hd_tile_coordinates(monkeypatch):
    def stub(model, image):
        assert image.shape == (640, 640, 3)
        return np.array([[320, 320, 32, 32, 0.78]], np.float32).T

    monkeypatch.setattr(basketflow, "_infer", stub)
    im = np.zeros((1080, 1920, 3), np.uint8)
    rows = basketflow.extra(im, None)
    np.testing.assert_allclose(rows[:, :4], [[540, 540, 54, 54], [1380, 540, 54, 54]])
    assert np.isfinite(basketflow.appearance(im, rows)).all()
    assert basketflow.score([], [], None) is None


def test_all_rows():
    pred = {
        "a": [48, 0, 0.95],
        "b": [49, 0, 0.93],
        "c": None,
        "d": [2, 3, 0.9],
        "e": None,
    }
    labels = {k: [[0, 0, 20, 20]] if k in "abc" else [] for k in pred}
    data = {k: {"shape": [1080, 1920]} for k in pred}
    assert report(pred, labels, data) == {
        "frames": 5,
        "visible": 3,
        "hits": 1,
        "wrong": 1,
        "missing": 1,
        "unlabeled": 2,
        "unverified": 1,
    }


def test_patch_encoding():
    from sklearn.ensemble import GradientBoostingClassifier

    from basketflow_patch import encode, pick, probability

    X = np.arange(60, dtype="f").reshape(20, 3)
    model = GradientBoostingClassifier(
        n_estimators=4, max_depth=2, random_state=42
    ).fit(X, X[:, 0] > 35)
    payload = encode(model, X)
    np.testing.assert_allclose(probability(payload, X), model.predict_proba(X)[:, 1])
    assert pick([], [], payload) is None
