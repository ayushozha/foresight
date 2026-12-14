"""Guard game disjointness, complete scoring, and the immutable candidate snapshot."""

import json
from itertools import combinations

import pytest

import ballnext_eval as be
from ballnext_data import jobs, plan


def test_game_disjointness_and_all_train():
    manifest = plan()
    sets = [set(g) for g in manifest["split"].values()]
    assert all(not x & y for x, y in combinations(sets, 2))
    assert sum(map(len, sets)) == 55
    assert {m for _, m, _ in jobs("extra")} <= set(manifest["split"]["train"])
    assert len({p for group in ("train", "extra") for _, _, p in jobs(group)}) == 1023
    for group, k in [("train", 31), ("dev", 6), ("test", 6), ("reserve", 12)]:
        assert len(manifest["split"][group]) == k
        assert len({r["league"] for r in manifest["split"][group].values()}) == 6


def test_scoring_lost_false_unlabeled(monkeypatch):
    box = {"label": "Ball", "bounding_box": [0.45, 0.45, 0.1, 0.1]}
    fake = [
        {"filepath": str(i), "ground_truth": {"detections": [box] if i < 3 else []}}
        for i in range(4)
    ]
    monkeypatch.setattr(be, "samples", lambda: fake)
    monkeypatch.setattr(
        be, "jobs", lambda group: [(i, "game", str(i)) for i in range(4)]
    )
    preds = [
        {"path": str(i), "match": "game", "models": {"m": {"point": p, "ms": 1}}}
        for i, p in enumerate(([640, 360], None, [12, 70], [10, 10]))
    ]
    total = be.assess(preds, "test")["summary"]["m"]["total"]
    assert total == {
        "frames": 4,
        "labeled": 3,
        "hit8": 1,
        "hit16": 1,
        "hit32": 1,
        "wrong": 1,
        "missing": 1,
        "unlabeled": 1,
        "unlabeled_outputs": 1,
    }
    with pytest.raises(AssertionError):
        be.assess(preds[:-1], "test")


def test_guard_against_weight_change(monkeypatch, tmp_path):
    file = tmp_path / "fake-model"
    file.write_bytes(b"trained")
    fake = tmp_path / "locked.json"
    fake.write_text(
        json.dumps({"sha256": {str(file): be.sha(file)}, "detectors": ["candidate"]})
    )
    monkeypatch.setattr(be, "FREEZE", fake)
    assert be.verify() == ["candidate"]
    file.write_bytes(b"mutated")
    with pytest.raises(ValueError):
        be.verify()
