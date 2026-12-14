"""Historical replay only. No external downloads and no tuning on results."""

import json
import sys
import time
from math import dist
from pathlib import Path

import cv2 as cv

from ballfinal_eval import sha
from balltime_bench import model, summarize
from balltime_report import METHODS, OUT, select
from livehd_data import ROOT, plan

LOCK = OUT / "freeze.json"
NAMES = ("stagger-guarded", "distilled")
PRED = OUT / "predictions.json"


def freeze():
    results = {
        k: json.loads((OUT / (k + ".json")).read_text())["summary"] for k in METHODS
    }
    assert select(results) == "distilled"
    windows = [w for w in plan()["windows"] if w["sport"] == "football"]
    assert len(windows) == 39 and sum(r["count"] for r in windows) == 3900
    files = [
        *Path(".").glob("balltime*.py"),
        *[OUT / (k + ".json") for k in METHODS],
        OUT / "SELECTION.md",
        OUT / "distilled.onnx",
        OUT / "distilled.pt",
        Path("livehd_data.py"),
    ]
    files.extend(
        Path("results/ballhd") / f
        for f in ("games.json", "model.onnx", "regular.pt", "exposure.json")
    )
    files.extend(
        map(
            Path,
            [
                "results/ballnext/complete.pt",
                "results/ballnext/complete_packed.onnx",
                "results/ballfinal/runs/expanded/weights/best.onnx",
                "results/ballscale/ranker.onnx",
                "ballhd.py",
                "ballhd_train.py",
                "ballhd_light.py",
                "ballfinal.py",
                "ballscale.py",
                "ballscale_patches.py",
                "ballhd_data.py",
                "ballnext_mobile.py",
            ],
        )
    )
    payload = {
        "protocol": "Historical regression only. Both models reset per clip. Every frame in stored order, no labels available at inference. 32px threshold at 720p, report 8/16px, missing, wrong, unlabeled outputs, adjacent hits and inference time. No selection afterward.",
        "methods": NAMES,
        "windows": windows,
        "hashes": {str(p): sha(p) for p in sorted(files)},
    }
    with LOCK.open("x") as f:
        json.dump(payload, f, indent=1)
    print(sha(LOCK))


def verify():
    data = json.loads(LOCK.read_text())
    assert tuple(data["methods"]) == NAMES
    for p, d in data["hashes"].items():
        if sha(Path(p)) != d:
            raise ValueError(p)
    return data["windows"]


def predict():
    windows = verify()
    assert not PRED.exists()
    paths = [
        ROOT / r["key"] / f"{n:06d}.jpg"
        for r in windows
        for n in range(r["start"], r["start"] + r["count"])
    ]
    assert all(p.exists() for p in paths)
    models = {m: model(m) for m in NAMES}
    predictions = []
    for r in windows:
        for detector in models.values():
            detector.reset()
        for n in range(r["start"], r["start"] + r["count"]):
            p = ROOT / r["key"] / f"{n:06d}.jpg"
            frame = cv.imread(str(p))
            h, w = frame.shape[:2]
            row = {"clip": r["key"], "n": n, "start": r["start"], "sha256": sha(p)}
            for m in NAMES[:: 1 if n % 2 else -1]:
                start = time.perf_counter()
                result = models[m].update(frame)
                dt = (time.perf_counter() - start) * 1000
                row[m] = {
                    "ms": dt,
                    "point": [result[0] * 1280 / w, result[1] * 720 / h]
                    if result
                    else None,
                    "mode": models[m].mode,
                    "score": result[2] if result else None,
                }
            predictions.append(row)
        print(r["key"], len(predictions), flush=True)
    verify()
    with PRED.open("x") as f:
        json.dump(predictions, f, allow_nan=False)
    print(sha(PRED))


def score():
    windows = verify()
    rows = json.loads(PRED.read_text())
    assert [(r["clip"], r["n"]) for r in rows] == [
        (w["key"], n)
        for w in windows
        for n in range(w["start"], w["start"] + w["count"])
    ]
    data = {m: [] for m in NAMES}
    output = {"freeze": sha(LOCK), "predictions": sha(PRED), "labels": {}, "scores": {}}
    for w in windows:
        key = w["key"]
        p = ROOT / "labels" / (key + ".json")
        labels = json.loads(p.read_text())
        output["labels"][key] = sha(p)
        assert len(labels) == w["count"]
        for row, truth in zip(
            (r for r in rows if r["clip"] == key), labels, strict=True
        ):
            for m in NAMES:
                point = row[m]["point"]
                err = (
                    min(dist(point, p) for p in truth.values())
                    if truth and point
                    else None
                )
                data[m].append(
                    {
                        "clip": key,
                        "start": w["start"],
                        "n": row["n"],
                        "labeled": bool(truth),
                        "err": err,
                        **row[m],
                    }
                )
    for name, records in data.items():
        output["scores"][name] = summarize(records)
        print(name, output["scores"][name])
    output["rows"] = data
    (OUT / "historical.json").write_text(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    {"freeze": freeze, "predict": predict, "score": score}[sys.argv[1]]()
