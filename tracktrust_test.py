import copy
import hashlib
import json

import numpy as np
import pytest

from tracktrust import MODEL, ROOT, TrackTrust
from tracktrust_fit import blend, fit


def sample():
    return dict(
        frame=0,
        ball=[320.0, 240.0],
        score=0.95,
        shift=[0.0, 0.0],
        scene=dict(
            label="football",
            probabilities=dict(football=0.9, basket=0.05, tennis=0.04, cricket=0.01),
        ),
    )


def test_independent():
    row = sample()
    before = copy.deepcopy(row)
    image = np.full((720, 1280, 3), 128, np.uint8)
    trust = TrackTrust()
    value = trust.update(image, row)
    assert 0 < value["probability"] < 1 and row == before and np.all(image == 128)
    for i in range(1, 5):
        row["frame"] = i
        result = trust.update(image, row)
    assert trust.fixed == 4 and ("Stationary candidate" in result["reasons"]) == (
        result["probability"] < 0.7
    )
    row["frame"] = 10
    assert "Stationary candidate" not in trust.update(image, row)["reasons"]
    assert trust.update(image, dict(row, ball=None))["probability"] is None
    assert trust.previous is None


def test_ambiguity():
    row = sample()
    row["scene"]["probabilities"] = dict(
        football=0.35, basket=0.30, tennis=0.20, cricket=0.15
    )
    result = TrackTrust().update(np.zeros((540, 960, 3), np.uint8), row)
    assert "Sport uncertain" in result["reasons"]
    assert result["status"] == "review"


def test_validation():
    source = ROOT / "development.json"
    model = json.loads(MODEL.read_text())
    assert model["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    rows = [
        r
        for r in json.loads(source.read_text())["rows"]
        if r["labels"] == 1 and r["features"] is not None
    ]
    p = np.array(json.loads((ROOT / "fold_predictions.json").read_text()))
    report = json.loads((ROOT / "report.json").read_text())["summary"]
    x = np.asarray([r["features"] for r in rows])
    y = np.asarray([r["correct"] for r in rows])
    groups = np.asarray([r["source"] for r in rows])
    for k in set(groups):
        mask = groups == k
        ref = fit(x[~mask], y[~mask]).predict_proba(x[mask])[:, 1]
        alpha = blend(x[~mask], y[~mask], groups[~mask])
        np.testing.assert_allclose(x[mask, 0] + alpha * (ref - x[mask, 0]), p[mask])
    assert np.mean((p - y) ** 2) == pytest.approx(report["brier"]["advisory"])
    assert report["no_warning"]["n"] + report["review"]["n"] == len(p)
