"""Blind partition and score checks for the new detector."""

import json

import numpy as np
import pytest

import ballfinal_eval as audit
from ballfinal import Hybrid
from ballfinal_data import PLAN, PREVIOUS, jobs, path_of, source


def test_disjoint_new_fixture_selection():
    old = json.loads((PREVIOUS / "plan.json").read_text())["split"]
    current = json.loads(PLAN.read_text())
    chosen = set(current["test"])
    assert chosen == set(list(old["reserve"])[::2])
    assert len({game["league"] for game in current["test"].values()}) == 6
    assert len(jobs("test")) == 204
    assert not chosen & (set(old["dev"]) | set(old["test"]) | set(old["train"]))
    assert not any(
        path_of(k).exists()
        for m, v in old["reserve"].items()
        if m not in chosen
        for k in v["frames"]
    )


def test_only_train_replay():
    plan = json.loads(PLAN.read_text())
    chosen = set(plan["train_replay"])
    assert len(chosen) == 363
    records = [r for r in source.samples() if r["filepath"] in chosen]
    assert len(records) == len(chosen)
    assert all(
        r["match"] in plan["train_matches"] and r["group"]["name"] != "action"
        for r in records
    )


def test_omissions_count_as_misses(monkeypatch):
    box = {"label": "Ball", "bounding_box": [0.45, 0.45, 0.1, 0.1]}
    rows = [
        {"filepath": str(i), "ground_truth": {"detections": [box] if i < 3 else []}}
        for i in range(4)
    ]
    monkeypatch.setattr(
        audit, "jobs", lambda group: [(i, "a", str(i)) for i in range(4)]
    )
    monkeypatch.setattr(source, "samples", lambda: rows)
    records = [
        {"game": "a", "path": str(i), "methods": {"base": {"position": p, "ms": 1}}}
        for i, p in enumerate(([640, 360], None, [20, 20], [4, 4]))
    ]
    total = audit.measure("test", records)["summary"]["base"]["total"]
    assert (
        total["labeled"] == 3
        and total["hit32"] == total["missing"] == total["wrong"] == 1
    )
    assert total["unlabeled"] == total["unverified"] == 1
    with pytest.raises(AssertionError):
        audit.measure("test", records[:-1])


def test_tiebreaks_are_fixed():
    results = {
        name: {
            "total": {"hit32": 10, "hit8": 5, "unverified": 2},
            "latency_ms_p50_p95": [3, 4],
        }
        for name in audit.CANDIDATES
    }
    results["boxes:first"]["total"]["hit8"] = 6
    assert audit.choose(results) == "boxes:first"
    results["hybrid:expanded"]["total"]["hit32"] = 11
    assert audit.choose(results) == "hybrid:expanded"


def test_hybrid_history_is_causal():
    detector = Hybrid.__new__(Hybrid)

    class Stub:
        h, w = 540, 960
        previous = None
        observation = None

        def update(self, *args):
            return self.observation

    detector.box = Stub()
    detector.tracker = Stub()
    detector.box.observation = (100, 60, 0.8)
    first = np.zeros((1080, 1920, 3), np.uint8)
    assert detector.update(first) == detector.box.observation
    assert np.allclose(detector.tracker.point, [50, 30])
    detector.box.observation = None
    detector.tracker.observation = (80, 60, 0.5)
    assert detector.update(first) == detector.tracker.observation


def test_joint_requires_image_evidence(monkeypatch):
    from ballfinal import ExposureDetector, Joint

    image = np.zeros((540, 960, 3), np.uint8)
    data = np.zeros((5, 4), np.float32)
    detector = Joint.__new__(Joint)

    class Boxes:
        h, w = 576, 1024

        def scores(self, frame):
            return data

    detector.box = Boxes()
    monkeypatch.setattr(
        ExposureDetector, "logits", lambda self, frame: np.zeros((135, 240), np.float32)
    )
    assert detector.logits(image).max() == 0
    data[:, 0] = [512, 288, 8, 8, 0.7]
    logits = detector.logits(image)
    assert logits[67, 120] > 0 and logits[0, 0] == 0
