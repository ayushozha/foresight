import json
from collections import Counter

import cv2 as cv
import numpy as np

from cricketfinal import CricketDetector
from cricketfinal_data import ROOT, plan
from cricketfinal_eval import (
    CHOICE,
    COMMIT,
    FREEZE,
    RESULT,
    SCORES,
    compare,
    digest,
    manifest,
)


def test_sources_in_lock():
    spec = plan()
    assert len(spec["stills"]) == 1139
    assert sum(a["previous_preview"] for a in spec["stills"]) == 1
    assert sorted(len(c["images"]) for c in spec["synthetic"]) == [18, 46, 46]
    assert manifest() == json.loads(FREEZE.read_text())
    choice = json.loads(CHOICE.read_text())
    assert choice["weights"] == digest(ROOT / "model.onnx")
    assert choice["winner"] == max(
        choice["dev"], key=lambda k: choice["dev"][k].get("hit", 0)
    )


def test_paired_scoring():
    cases = [(None, [2, 2]), ([5, 5], None), ([100, 100], [98, 86]), ([0, 0], [0, 0])]
    rows = [
        {"old": a, "new": b, "auto_old": a, "auto_new": b, "cricket_route": True}
        for a, b in cases
    ]
    stats = compare(rows, [[[2, 3]]] * 4, 32)
    assert (
        stats["paired"]
        == stats["auto_paired"]
        == Counter({"gain": 1, "loss": 1, "both": 1, "miss": 1})
    )
    assert stats["new"]["missing"] == stats["new"]["wrong"] == 1


def test_reset():
    detector = CricketDetector()
    im = np.zeros((240, 360, 3), np.uint8)
    cv.circle(im, (140, 70), 6, (233, 232, 221), -1)
    old = detector.update(im)
    detector.update(np.roll(im, 12, axis=1), shift=(5, 0))
    detector.reset()
    assert detector.gray is None and detector.last is None
    assert old == detector.update(im)


def test_coverage():
    assert json.loads(COMMIT.read_text()) == {
        "freeze": digest(FREEZE),
        "predictions": digest(RESULT),
    }
    data = json.loads(SCORES.read_text())
    for kind, n in [("synthetic", 110), ("stills", 1139)]:
        d = data[kind]
        for prefix in ("", "auto_"):
            pair = Counter(d[prefix + "paired"])
            for name in ("old", "new"):
                a = Counter(d[prefix + name])
                assert a["frames"] == n == a["unknown"] + a["labeled"]
                assert (
                    a["labeled"]
                    == sum(pair.values())
                    == a["hit"] + a["wrong"] + a["missing"]
                )
                assert (
                    a["hit"] == pair["both"] + pair["gain" if name == "new" else "loss"]
                )
