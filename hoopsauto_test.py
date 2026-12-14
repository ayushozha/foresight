import hashlib
import json
from collections import Counter

import cv2 as cv

from hoopsauto import IDS, LOCK, METHODS, ROOT, old, output
from hoopsauto_score import HORIZONS, score, status


def test_status():
    target = {"target": [100, 75]}
    assert status({"ball": [132, 75]}, target) == "found"
    assert status({"ball": [132.1, 75]}, target) == "wrong"
    assert status({"ball": None}, target) == "missing"
    assert status({"ball": [100, 75]}, {}) == "unverified"


def test_replay_fingerprints():
    counts = json.loads(LOCK.read_text())["counts"]
    assert len(counts) == 20 and sum(counts.values()) == 1920
    for i in IDS:
        pair = json.loads(output(i).read_text())
        assert pair["fingerprints"] == [
            hashlib.sha256(cv.imread(str(p))).hexdigest() for p in old.images(i)
        ]


def test_scoring_and_ledger():
    report, ledger = score()
    assert json.loads((ROOT / "ledger.json").read_text()) == ledger
    assert json.loads((ROOT / "report.json").read_text()) == report
    assert len(ledger) == 1920
    for j, method in enumerate(METHODS):
        actual = report["all"]["totals"][method]
        assert actual["visible"] == 1827
        statuses = Counter(r["detection"][j] for r in ledger)
        assert statuses["found"] == actual["found"]
        assert statuses["missing"] == actual["missing"]
        assert statuses["wrong"] == actual["wrong"]
        for h in HORIZONS:
            counts = Counter(
                r["combined"][str(h)][j] for r in ledger if str(h) in r["combined"]
            )
            assert sum(counts.values()) == actual[f"n{h}"]
            assert counts["hit"] == actual[f"both{h}"]
            assert counts["abstain"] == actual[f"abstain{h}"]
