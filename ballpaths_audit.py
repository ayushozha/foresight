"""Lock on same-game development, then replay historical images without access to labels."""

import json
import sys
import time
from math import dist
from pathlib import Path

import cv2 as cv

import balltime_regression as prior
from ballfinal_eval import sha
from ballhd import ROOT as HD
from ballpaths import OUT, VARIANTS, Paths
from balltime_bench import summarize

LOCK = OUT / "freeze.json"
PRED = OUT / "predictions.json"
BASE = "stagger-guarded"
PRIOR_LOCK = "a74d30a669aa8711536cb9eb1158dfde27f58e91dfb0314319faa27d06eabe24"
PRIOR_PRED = "8715762a580c0b0a22fe802c86121ab7b9a4f9a8ce6456e045f99c544b96e656"


def winner():
    stats = {
        k: json.loads((OUT / (k + ".json")).read_text())["summary"] for k in VARIANTS
    }

    def key(k):
        r = stats[k]
        assert (
            r["frames"] == 240
            and r["labeled"] == 192 == r["wrong"] + r["missing"] + r["hit32"]
        )
        return r["hit32"], r["consistent"], -r["wrong"], -r["mean_ms"]

    selected = max(VARIANTS, key=key)
    if key(selected)[0] <= 159:
        raise ValueError("No development improvement")
    return selected


def freeze():
    assert sha(prior.LOCK) == PRIOR_LOCK
    windows = prior.verify()
    assert not PRED.exists()
    files = [
        *Path(".").glob("ballpaths*.py"),
        OUT / "PROTOCOL.md",
        OUT / "fit.json",
        OUT / "diverse720.onnx",
        HD / "diverse.onnx",
        *[OUT / (k + ".json") for k in VARIANTS],
    ]
    lock = {
        "winner": winner(),
        "historical_lock": PRIOR_LOCK,
        "reference_predictions": PRIOR_PRED,
        "windows": windows,
        "sha256": {str(p): sha(p) for p in sorted(files)},
    }
    with LOCK.open("x") as f:
        json.dump(lock, f, indent=1)
    print(lock["winner"], sha(LOCK))


def verify():
    lock = json.loads(LOCK.read_text())
    assert sha(prior.LOCK) == PRIOR_LOCK == lock["historical_lock"]
    assert prior.verify() == lock["windows"]
    assert winner() == lock["winner"]
    for p, h in lock["sha256"].items():
        if sha(Path(p)) != h:
            raise ValueError(p)
    return lock


def predict():
    lock = verify()
    assert not PRED.exists()
    detector = Paths(lock["winner"])
    rows = []
    for w in lock["windows"]:
        detector.reset()
        key = w["key"]
        for n in range(w["start"], w["start"] + w["count"]):
            path = prior.ROOT / key / f"{n:06d}.jpg"
            frame = cv.imread(str(path))
            h, width = frame.shape[:2]
            t = time.perf_counter()
            pt = detector.update(frame)
            ms = (time.perf_counter() - t) * 1000
            rows.append(
                {
                    "clip": key,
                    "n": n,
                    "start": w["start"],
                    "sha256": sha(path),
                    "ms": ms,
                    "point": [pt[0] * 1280 / width, pt[1] * 720 / h] if pt else None,
                    "score": pt[2] if pt else None,
                    "mode": detector.mode,
                }
            )
        print(key, len(rows), flush=True)
    verify()
    with PRED.open("x") as f:
        json.dump(rows, f, allow_nan=False)
    print("prediction digest", sha(PRED))


def score():
    lock = verify()
    rows = json.loads(PRED.read_text())
    assert len(rows) == 3900
    assert sha(prior.PRED) == PRIOR_PRED == lock["reference_predictions"]
    earlier = json.loads(prior.PRED.read_text())
    assert all(
        all(a[k] == b[k] for k in ["sha256", "clip", "start", "n"])
        for a, b in zip(rows, earlier, strict=True)
    )
    old = json.loads((prior.OUT / "historical.json").read_text())
    assert old["predictions"] == PRIOR_PRED and old["freeze"] == PRIOR_LOCK
    data = {BASE: [], lock["winner"]: []}
    offset = 0
    for w in lock["windows"]:
        key = w["key"]
        path = prior.ROOT / "labels" / (key + ".json")
        assert sha(path) == old["labels"][key]
        labels = json.loads(path.read_text())
        assert len(labels) == w["count"]
        for truth in labels:
            r = rows[offset]
            assert key == r["clip"]
            for name in data:
                obs = earlier[offset][name] if name == BASE else r
                point = obs["point"]
                err = (
                    min(dist(point, p) for p in truth.values())
                    if point and truth
                    else None
                )
                data[name].append(
                    {
                        "clip": key,
                        "start": w["start"],
                        "n": r["n"],
                        "labeled": bool(truth),
                        "err": err,
                        **obs,
                    }
                )
            offset += 1
    assert offset == len(rows)
    scores = {k: summarize(items) for k, items in data.items()}
    assert scores[BASE] == old["scores"][BASE]
    output = {
        "freeze": sha(LOCK),
        "predictions": sha(PRED),
        "scores": scores,
        "rows": data,
    }
    (OUT / "historical.json").write_text(json.dumps(output, allow_nan=False))
    print(scores)


if __name__ == "__main__":
    {"freeze": freeze, "predict": predict, "score": score}[sys.argv[1]]()
