import json
from collections import Counter

import numpy as np

from cricketnext import CricketDetector
from cricketnext_data import ROOT, plan
from cricketnext_eval import LOCK, PRED, SCORES, digest, manifest, measure
from cricketnext_gate import SOURCES, cricket_score


def test_group_disjoint():
    groups = plan()
    assert Counter(r["split"] for r in groups) == {
        "train": 1636,
        "dev": 44,
        "test": 286,
    }
    train, dev, test = (
        {r["source"] for r in groups if r["split"] == split}
        for split in ("train", "dev", "test")
    )
    assert not (train & dev or train & test or dev & test)
    training = json.loads(SOURCES.read_text())
    assert all(
        "/train/" in f
        or ("/ballhd/SNMOT-" in f and 60 <= int(f.split("SNMOT-")[1][:3]) <= 74)
        or "/data/train-" in f
        for f in training["hashes"]
    )


def test_misses():
    assert measure(None, [[0, 0]], 32)["missing"] == 1
    assert measure([32, 0], [[0, 0]], 32)["hit"] == 1
    assert measure([33, 0], [[0, 0]], 32)["wrong"] == 1
    assert measure([33, 0], [], 32)["unverified"] == 1


def test_api():
    im = np.zeros((180, 320, 3), np.uint8)
    assert 0 <= cricket_score(im) <= 1
    m = CricketDetector()
    first = m.update(im)
    m.reset()
    assert m.update(im) == first


def test_commit_and_coverage():
    assert manifest() == json.loads(LOCK.read_text())
    commit = json.loads((ROOT / "commit.json").read_text())
    assert commit["sha256"] == digest(PRED) and commit["freeze"] == digest(LOCK)
    scores = json.loads(SCORES.read_text())
    assert scores["predictions"] == digest(PRED)
    assert set(scores["scores"]) == {"auto", "adaptive", "football", "cricket"}
    for report in scores["scores"].values():
        total = Counter(report["total"])
        assert total["frames"] == total["labeled"] + total["unknown"] == 286
        assert total["hit"] + total["wrong"] + total["missing"] == total["labeled"]
