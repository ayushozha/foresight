import json
from pathlib import Path

import numpy as np

from ball import process
from paired import DIR, sha
from score_matches import report, score


def test_seals_and_metrics():
    assert sha(Path("detect.py")) == sha(DIR / "before.py.txt")
    for filename, checksum in json.loads((DIR / "holdout.json").read_text())[
        "files"
    ].items():
        assert sha(Path(filename)) == checksum
    rows = report()
    assert rows == json.loads((DIR / "scores.json").read_text())
    assert not {d["id"] for d in rows if d["group"] == "Fresh clips"} & {
        d["id"] for d in rows if d["group"] != "Fresh clips"
    }
    for d in rows:
        for r in d["frames"]:
            assert ("linear" in r) == ("hybrid" in r)
            assert "linear" not in r or (r["eligible"] and r["after"])


def test_false_start_not_scored():
    candidate = dict(x=200, y=300, linear=[0, 0])
    d = dict(
        id=1, source="", sport="test", rows=[dict(t=0, before=None, after=candidate)]
    )
    row = score(d, [[0, 0]] * 7, None)["frames"][0]
    assert row["afterExtra"] and "linear" not in row and row["eligible"]


def test_motion_and_reset():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    b = dict(x=500, y=300, w=13, h=13, kind="ball", conf=0.95)
    track = process(image, None, [dict(b, x=490, v=[100, 0])], 0.1, 0.5, raw=[b])[0]
    assert track["linear"][0] == 550 and 500 < track["hybrid"][0] < 550
    assert "hybrid" not in process(image, None, [b], 1, 0.5, raw=[b])[0]
