"""Fixed development-only detector selection from all prior validation and temporal windows."""

import json
import sys
import time
from fractions import Fraction
from math import dist
from unittest.mock import patch

import cv2 as cv

import balltime_bench as temporal
from ballfinal_data import ROOT as PRIOR
from ballfinal_data import path_of
from ballleague import BASELINE, CANDIDATES, detector
from ballleague_source import OUT


def evaluate(key):
    if key not in (*CANDIDATES, BASELINE):
        raise ValueError(key)
    if (OUT / "freeze.json").exists():
        raise ValueError("Already frozen")
    with patch.object(temporal, "model", detector), patch.object(temporal, "DEST", OUT):
        temporal.run(key)
    model = detector(key)
    stills = []
    for n, row in enumerate(
        json.loads((PRIOR / "development.json").read_text())["rows"]
    ):
        frame = cv.imread(str(path_of(row["path"])))
        h, w = frame.shape[:2]
        model.reset()
        t = time.perf_counter()
        result = model.update(frame)
        ms = (time.perf_counter() - t) * 1000
        point = [result[0] * 1280 / w, result[1] * 720 / h] if result else None
        err = (
            min(dist(point, p) for p in row["centers"])
            if point and row["centers"]
            else None
        )
        stills.append(
            {
                "clip": row["game"],
                "path": row["path"],
                "n": n,
                "start": n,
                "point": point,
                "ms": ms,
                "mode": "full",
                "labeled": bool(row["centers"]),
                "err": err,
            }
        )
    summary = temporal.summarize(stills)
    assert summary["pairs"] == 0
    print(key, summary, flush=True)
    (OUT / (key + "-still.json")).write_text(
        json.dumps({"summary": summary, "rows": stills}, allow_nan=False)
    )


def summary(key):
    return tuple(
        json.loads((OUT / (key + suffix + ".json")).read_text())["summary"]
        for suffix in ("", "-still")
    )


def rank(first, second):
    assert (first["frames"], first["labeled"], second["frames"], second["labeled"]) == (
        240,
        192,
        72,
        56,
    )
    rate = (Fraction(first["hit32"], 192) + Fraction(second["hit32"], 56)) / 2
    timed = sum(group["mean_ms"] * group["frames"] for group in (first, second)) / 312
    return rate, first["consistent"], -(first["wrong"] + second["wrong"]), -timed


def select():
    return max(CANDIDATES, key=lambda k: rank(*summary(k)))


if __name__ == "__main__":
    if sys.argv[1] == "baseline":
        evaluate(BASELINE)
    else:
        for name in CANDIDATES:
            evaluate(name)
        print("selection", select())
