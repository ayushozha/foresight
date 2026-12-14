"""Freeze model and source-level split, write predictions before reading test centers."""

import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from ballhd import BallDetector
from cricketnext import CricketDetector
from cricketnext_data import MANIFEST, ROOT, paths, plan, valid
from cricketnext_gate import MODEL, SOURCES
from livehd import Stream
from livehd_next import AdaptiveStream

DEV = ROOT / "selection.json"
LOCK = ROOT / "freeze.json"
PRED = ROOT / "predictions.json"
SCORES = ROOT / "scores.json"
SCALE = (1280, 720)
CANDIDATES = (800, 1600, 2400, 4800)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, content):
    with p.open("x") as f:
        json.dump(content, f, allow_nan=False, indent=1)


def split(name):
    return [r for r in plan() if r["split"] == name]


def labels(r):
    pts = []
    for line in paths(r)[1].read_text().splitlines():
        if not line.strip():
            continue
        c, *values = map(float, line.split())
        if c == 0:
            x, y, w, h = values
            if not (0 <= x <= 1 and 0 <= y <= 1 and min(w, h) >= 0):
                raise ValueError("bad reference center")
            pts.append([x * 1280, y * 720])
    return pts


def get_image(r):
    frame = cv.imread(str(paths(r)[0]))
    if frame is None or frame.shape[:2] != (640, 640):
        raise ValueError(paths(r)[0])
    return frame


def predict(det, frame):
    det.reset()
    t = perf_counter()
    p = det.update(frame)
    ms = (perf_counter() - t) * 1e3
    return {
        "point": None
        if p is None
        else [p[0] * 1280 / frame.shape[1], p[1] * 720 / frame.shape[0]],
        "confidence": None if p is None else p[2],
        "ms": ms,
    }


def auto(engine, frame):
    engine.detector.reset()
    engine.kind = engine.cache = engine.last = engine.prev = None
    engine.index = 0
    if isinstance(engine, AdaptiveStream):
        engine.cricket.reset()
        engine.was_cricket = False
    t = perf_counter()
    p, score, mode = engine.locate(
        cv.resize(frame, SCALE), cv.resize(frame, (512, 288)), frame, [0.0, 0.0]
    )
    return {
        "point": [float(x) for x in p] if p is not None else None,
        "confidence": float(score),
        "mode": mode,
        "ms": (perf_counter() - t) * 1e3,
    }


def measure(pred, truth, radius):
    c = Counter()
    c["frames"] = 1
    if not truth:
        c["unknown"] = 1
        c["unverified"] = int(pred is not None)
    else:
        c["labeled"] = 1
        if pred is None:
            c["missing"] = 1
        elif min(math.dist(pred, q) for q in truth) <= radius:
            c["hit"] = 1
        else:
            c["wrong"] = 1
    return c


def select():
    if DEV.exists() or LOCK.exists():
        raise ValueError("Already selected")
    radius = json.loads(MANIFEST.read_text())["hit_radius_720p"]
    dev = split("dev")
    selection = {}
    for i in CANDIDATES:
        det = CricketDetector(ROOT / f"checkpoint-{i}.onnx")
        stats = Counter()
        for r in dev:
            p = predict(det, get_image(r))
            stats.update(measure(p["point"], labels(r), radius))
        selection[i] = stats
        print("dev", i, stats, flush=True)
    best = max(CANDIDATES, key=lambda i: selection[i]["hit"])
    shutil.copyfile(ROOT / f"checkpoint-{best}.onnx", ROOT / "model.onnx")
    save(
        DEV,
        {
            "rule": "Highest development hit count, earliest checkpoint breaks ties",
            "selected": best,
            "dev": selection,
            "sha256": digest(ROOT / "model.onnx"),
        },
    )


def manifest():
    frozen = Path("results/livehd/freeze.json")
    d = json.loads(frozen.read_text())
    dependencies = [Path(f) for f in d if f.endswith((".onnx", ".joblib", ".py"))]
    for original in dependencies:
        if digest(original) != d[str(original)]:
            raise ValueError("Earlier baseline changed")
    specs = [
        MANIFEST,
        MODEL,
        SOURCES,
        Path("cricketnext_gate.py"),
        Path("livehd_next.py"),
        DEV,
        ROOT / "model.onnx",
        ROOT / "redhammer000.json",
        frozen,
        *dependencies,
        *map(
            Path,
            [
                "cricketnext.py",
                "cricketnext_eval.py",
                "cricketnext_data.py",
                "cricketnext_train.py",
            ],
        ),
    ]
    if digest(ROOT / "model.onnx") != json.loads(DEV.read_text())["sha256"]:
        raise ValueError("Selected model changed")
    grouped = defaultdict(set)
    for row in plan():
        for p, entry in zip(paths(row), row["paths"], strict=True):
            if not valid(p.read_bytes(), entry):
                raise ValueError(f"Git blob changed: {p}")
            if p.suffix == ".jpg":
                grouped[row["split"]].add(entry["sha"])
    for a in grouped:
        for b in grouped:
            if a != b and grouped[a] & grouped[b]:
                raise ValueError("Identical images across splits")
    return {str(p): digest(p) for p in specs}


def run():
    if not LOCK.exists():
        save(LOCK, manifest())
    if json.loads(LOCK.read_text()) != manifest():
        raise ValueError("Cannot change frozen model")
    if PRED.exists():
        raise ValueError("Already predicted")
    football = BallDetector()
    cricket = CricketDetector()
    engine = Stream(30)
    adaptive = AdaptiveStream(30)
    rows = []
    for record in split("test"):
        frame = get_image(record)
        rows.append(
            {
                "key": paths(record)[0].name,
                "football": predict(football, frame),
                "auto": auto(engine, frame),
                "adaptive": auto(adaptive, frame),
                "cricket": predict(cricket, frame),
            }
        )
    if json.loads(LOCK.read_text()) != manifest():
        raise ValueError("Changed during prediction")
    save(PRED, {"lock": digest(LOCK), "rows": rows})
    save(ROOT / "commit.json", {"sha256": digest(PRED), "freeze": digest(LOCK)})


def score():
    data = json.loads(PRED.read_text())
    if {"sha256": digest(PRED), "freeze": digest(LOCK)} != json.loads(
        (ROOT / "commit.json").read_text()
    ) or data["lock"] != digest(LOCK):
        raise ValueError("Prediction commit mismatch")
    if json.loads(LOCK.read_text()) != manifest():
        raise ValueError("Manifest changed")
    radius = json.loads(MANIFEST.read_text())["hit_radius_720p"]
    scores = {}
    for k in ["football", "auto", "adaptive", "cricket"]:
        bysource = defaultdict(Counter)
        total = Counter()
        latency = []
        for r, p in zip(split("test"), data["rows"], strict=True):
            if p["key"] != paths(r)[0].name:
                raise ValueError("Rows not aligned")
            stat = measure(p[k]["point"], labels(r), radius)
            bysource[r["source"]].update(stat)
            total.update(stat)
            latency.append(p[k]["ms"])
        scores[k] = {
            "total": total,
            "sources": bysource,
            "routes": Counter(
                row[k]["mode"] for row in data["rows"] if "mode" in row[k]
            ),
            "ms_p50_p95": np.percentile(latency, [50, 95]).tolist(),
        }
        print(k, scores[k], flush=True)
    save(SCORES, {"scores": scores, "predictions": digest(PRED), "radius": radius})


if __name__ == "__main__":
    if not DEV.exists():
        select()
    if not PRED.exists():
        run()
    score()
