"""Runtime state isolation and paired development benchmark integrity."""

import json
from copy import copy

import cv2 as cv
import numpy as np
import pytest

from ballhd_data import DEV, WINDOWS
from ballhd_data import ROOT as HD
from ballrush import ROOT, Rush

KEY = "native-student8"


@pytest.fixture(scope="module")
def model():
    return Rush(KEY)


@pytest.fixture(scope="module")
def frame():
    return cv.imread(str(HD / DEV[0] / f"{WINDOWS[0]:06d}.jpg"))


def test_expected_weights(model):
    assert model.verifier.get_inputs()[0].shape == [8, 6, 80, 80]
    assert model.model.get_inputs()[0].shape == [1, 5, 540, 960]
    assert model.acquire is model.paired is None


def test_concurrent_tracking_state(model, frame):
    a, b = copy(model), copy(model)
    a.reset()
    b.reset()
    assert a.model is b.model and a.verifier is b.verifier
    first = a.update(frame, shift=(0, 0))
    assert first and a.pixels is None and b.previous is None
    before = a.point.copy()
    b.update(cv.flip(frame, 1))
    assert not np.shares_memory(a.previous, b.previous)
    np.testing.assert_allclose(a.point, before)
    b.reset()
    np.testing.assert_allclose(b.update(frame, shift=(0, 0)), first, atol=1e-4)


def test_reset_is_cold(model, frame):
    model.reset()
    first = model.update(frame)
    for _ in range(3):
        model.update(frame)
    model.reset()
    assert model.previous is model.older is model.point is None
    assert model.age == 0 and np.all(model.flow == 0)
    np.testing.assert_allclose(first, model.update(frame), atol=1e-4)


@pytest.mark.parametrize(
    "group,count,labels", [("sequential", 240, 192), ("stills", 72, 56)]
)
def test_same_frames_and_every_miss(group, count, labels):
    report = json.loads((ROOT / f"paired-{KEY}-{group}.json").read_text())
    data = report["rows"]
    assert [(r["clip"], r["n"], r["start"], r["labeled"]) for r in data[KEY]] == [
        (r["clip"], r["n"], r["start"], r["labeled"]) for r in data["paths"]
    ]
    for key, rows in data.items():
        result = report["summary"][key]
        assert len(rows) == count and sum(r["labeled"] for r in rows) == labels
        assert result["missing"] + result["wrong"] + result["hit32"] == labels
        assert result["within20"] == sum(r["ms"] < 20 for r in rows)
        assert (
            result["p50p95"]
            == np.percentile([r["ms"] for r in rows], [50, 95]).tolist()
        )
