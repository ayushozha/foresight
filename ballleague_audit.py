"""Freeze winners before evaluating all externally sourced clip IDs once."""

import json
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

import balltime_regression as previous
from ballfinal_eval import sha
from ballleague import BASELINE, CANDIDATES, detector
from ballleague_dev import select
from ballleague_overlap import check
from ballleague_source import OUT, SOURCE, TEST, VERSION, matches, metadata
from ballleague_train import BASE, RUN

LOCK = OUT / "freeze.json"
PRED = OUT / "predictions.json"
LABELS = OUT / "evaluation_labels"
PLAN = OUT / "plan.json"


def save(path, content):
    with path.open("x") as f:
        json.dump(content, f, allow_nan=False, indent=1)


def freeze():
    previous.verify()
    winner = select()
    assert not any(p.exists() for p in (LOCK, PRED, LABELS, OUT / "holdout.npz"))
    assert not any(TEST.glob("*.txt"))
    manifest = json.loads((OUT / "manifest.json").read_text())
    expected = set(manifest["train"].values()) | set(manifest["val"].values())
    stored = set()
    for name in ("club", "legacy"):
        with np.load(OUT / (name + ".npz")) as d:
            stored.update(map(str, d["name"]))
    assert not expected - stored
    assert not set(manifest["val"]) & set(manifest["train"])
    assert len(expected) == 2911 and all("sealed" not in p for p in expected)
    files = [
        *Path(".").glob("ballleague*.py"),
        *(
            OUT / p
            for p in [
                "plan.json",
                "meta.json",
                "clubmeta.json",
                "manifest.json",
                "legacy.npz",
                "club.npz",
                "PROTOCOL.md",
            ]
        ),
        BASE,
        RUN / "best.pt",
        RUN / "best.onnx",
        previous.LOCK,
    ]
    files.extend(
        OUT / (key + tail + ".json")
        for key in (BASELINE, *CANDIDATES)
        for tail in ("", "-still")
    )
    save(
        LOCK,
        {
            "winner": winner,
            "baseline": BASELINE,
            "hashes": {str(f): sha(f) for f in sorted(files)},
        },
    )
    print("locked", winner, sha(LOCK))


def verify():
    previous.verify()
    lock = json.loads(LOCK.read_text())
    for path, digest in lock["hashes"].items():
        if sha(Path(path)) != digest:
            raise ValueError(path)
    assert lock["winner"] == select() and lock["baseline"] == BASELINE
    return (BASELINE, lock["winner"])


def sequence(rows):
    last = None
    for row in rows:
        current = row["clip"], row["n"]
        reset = last is None or current[0] != last[0] or current[1] != last[1] + 1
        if reset:
            start = row["n"]
        yield row, start, reset
        last = current


def predict():
    names = verify()
    assert not PRED.exists() and not LABELS.exists()
    plan = json.loads(PLAN.read_text())["holdout"]
    catalog = metadata(SOURCE, VERSION, "meta.json")
    assert all((TEST / Path(r["image"]).name).is_file() for r in plan)
    check()
    models = {key: detector(key) for key in names}
    output = []
    for i, (row, start, reset) in enumerate(sequence(plan)):
        p = row["image"]
        raw = (TEST / Path(p).name).read_bytes()
        if not matches(raw, catalog[p]):
            raise ValueError(p)
        frame = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
        h, w = frame.shape[:2]
        result = {
            "clip": row["clip"],
            "n": row["n"],
            "start": start,
            "image": p,
            "size": [w, h],
        }
        for name in names[:: 1 if i % 2 else -1]:
            model = models[name]
            if reset:
                model.reset()
            t = time.perf_counter()
            found = model.update(frame)
            result[name] = {
                "ms": (time.perf_counter() - t) * 1000,
                "point": [found[0] * 1280 / w, found[1] * 720 / h] if found else None,
                "score": found[2] if found else None,
                "mode": getattr(model, "mode", "full"),
            }
        output.append(result)
        if len(output) % 100 == 0:
            print(len(output), flush=True)
    verify()
    assert len(output) == 1237
    save(PRED, output)
    save(
        OUT / "prediction_lock.json",
        {
            "freeze": sha(LOCK),
            "overlap": sha(OUT / "overlap.json"),
            "predictions": sha(PRED),
        },
    )
    print("predictions", sha(PRED))


if __name__ == "__main__":
    {"freeze": freeze, "predict": predict}[sys.argv[1]]()
