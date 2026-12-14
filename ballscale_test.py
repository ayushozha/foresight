"""Check that no reserve data enters model fitting or comparison prematurely."""

import json

import numpy as np
import pytest

import ballscale_audit as audit
from ballscale_patches import SIZE, crop, tensor


def test_split_and_training():
    assigned = json.loads(audit.PLAN.read_text())
    earlier = json.loads(audit.PREVIOUS_PLAN.read_text())
    prior = json.loads((audit.PREVIOUS / "plan.json").read_text())["split"]
    test = set(assigned["test"])
    assert len(test) == 6 and len(audit.entries("test")) == 199
    assert not test & set(earlier["test"])
    assert test | set(earlier["test"]) == set(prior["reserve"])
    training = json.loads((audit.ROOT / "proposals.json").read_text())
    assert len(training) == 1386 and {s["match"] for s in training} == set(
        prior["train"]
    )
    assert not test & set(prior["train"])


def test_no_improvement_is_not_permission(monkeypatch, tmp_path):
    stats = {
        key: {"total": {"hit32": 10, "hit8": 7}, "ms_p50_p95": [1.0, 2.0]}
        for key in audit.METHODS
    }
    stats["guarded"]["total"]["hit8"] = 10
    assert audit.choose(stats) is None
    path = tmp_path / "dev.json"
    path.write_text(json.dumps({"summary": stats, "selection": None}))
    monkeypatch.setattr(audit, "DEV", path)
    with pytest.raises(ValueError, match="No improvement"):
        audit.freeze()
    stats["refined"]["total"]["hit32"] = 11
    assert audit.choose(stats) == "refined"


def test_missing_precommit_stops_download(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, "FREEZE", tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        audit.fetch()


def test_multiscale_uses_surroundings():
    im = np.zeros((720, 1280, 3), np.uint8)
    im[350:370, 690:705, :] = 255
    view = crop(im, (640, 360))
    assert not view[:, :, :3].any() and view[:, :, 3:].max() == 255
    assert tensor([view]).shape == (1, 6, SIZE, SIZE)


def test_failed_detections_are_scored(monkeypatch):
    monkeypatch.setattr(
        audit, "entries", lambda group: [("g", str(i)) for i in range(4)]
    )
    label = {"label": "Ball", "bounding_box": [0.45, 0.45, 0.1, 0.1]}
    annotations = [
        {"filepath": str(i), "ground_truth": {"detections": [label] if i < 3 else []}}
        for i in range(4)
    ]
    monkeypatch.setattr(audit.source, "samples", lambda: annotations)
    rows = [
        {
            "game": "g",
            "path": str(i),
            "predictions": {"example": {"point": p, "ms": 1.0}},
        }
        for i, p in enumerate(([640, 360], [0, 0], None, [100, 100]))
    ]
    report = audit.assess("test", rows)["summary"]["example"]["total"]
    assert report["labeled"] == 3
    assert all(
        report[key] == 1
        for key in ("hit32", "missing", "wrong", "unlabeled", "unverified")
    )
    with pytest.raises(AssertionError):
        audit.assess("test", rows[:-1])
