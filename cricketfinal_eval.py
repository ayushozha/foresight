"""Locked paired cricket comparison. Detection only. Never uses earlier test data."""

import json
import math
import shutil
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from cricketfinal import CricketDetector
from cricketfinal_data import PLAN, ROOT, plan, still_paths, synth_path, synth_valid
from cricketnext import CricketDetector as Original
from cricketnext_data import ROOT as OLD
from cricketnext_data import valid
from cricketnext_eval import (
    auto,
    digest,
    get_image,
    labels,
    measure,
    predict,
    save,
    split,
)
from cricketnext_gate import CUTOFF, cricket_score
from livehd import Stream
from livehd_next import AdaptiveStream

FREEZE = ROOT / "freeze.json"
RESULT = ROOT / "predictions.json"
COMMIT = ROOT / "commit.json"
SCORES = ROOT / "scores.json"
CHOICE = ROOT / "choice.json"
CANDIDATES = (1200, 2400, 3600)


def select():
    dev = split("dev")
    choices = {}
    models = {
        "original": OLD / "model.onnx",
        **{str(i): ROOT / f"checkpoint-{i}.onnx" for i in CANDIDATES},
    }
    for name, model in models.items():
        detector = CricketDetector(model)
        c = Counter()
        for row in dev:
            c.update(
                measure(predict(detector, get_image(row))["point"], labels(row), 32)
            )
        choices[name] = c
        print(name, c, flush=True)
    best = max(choices, key=lambda name: choices[name]["hit"])
    shutil.copyfile(models[best], ROOT / "model.onnx")
    save(
        CHOICE,
        {
            "selection": "Most 32px hits on original development only, prefer earlier on ties. Apply temporal logic on sequences regardless of backbone.",
            "dev": choices,
            "winner": best,
            "weights": digest(ROOT / "model.onnx"),
        },
    )


def manifest():
    old = OLD / "freeze.json"
    for path, h in json.loads(old.read_text()).items():
        if digest(path) != h:
            raise ValueError(f"Changed baseline {path}")
    sources = plan()
    for r in sources["stills"]:
        for f, rec in zip(still_paths(r), r["files"], strict=True):
            if not valid(f.read_bytes(), rec):
                raise ValueError(f)
    for row in sources["synthetic"]:
        for item in [row["labels"], *row["images"]]:
            if not synth_valid(item, synth_path(item).read_bytes()):
                raise ValueError(item["rfilename"])
    files = [
        PLAN,
        CHOICE,
        ROOT / "model.onnx",
        ROOT / "synth.json",
        old,
        Path("results/motionhd/model.json"),
        *[
            Path(__file__).parent / p
            for p in [
                "cricketfinal.py",
                "cricketfinal_train.py",
                "cricketfinal_data.py",
                "cricketfinal_eval.py",
            ]
        ],
    ]
    return {str(p): digest(p) for p in files}


def project(p, frame):
    if p is None:
        return None
    return [p[0] * 1280 / frame.shape[1], p[1] * 720 / frame.shape[0]]


def predict_all():
    if not FREEZE.exists():
        save(FREEZE, manifest())
    if manifest() != json.loads(FREEZE.read_text()):
        raise ValueError("Freeze mismatch")
    sources = plan()
    before, after = Original(), CricketDetector()
    old = Stream(30)
    stills = []
    for i, r in enumerate(sources["stills"]):
        frame = cv.imread(str(still_paths(r)[0]))
        if frame is None:
            raise ValueError(r["key"])
        a = predict(before, frame)
        b = predict(after, frame)
        chosen = cricket_score(frame) >= CUTOFF
        fallback = None if chosen else auto(old, frame)["point"]
        stills.append(
            {
                "key": r["key"],
                "old": a["point"],
                "new": b["point"],
                "auto_old": a["point"] if chosen else fallback,
                "auto_new": b["point"] if chosen else fallback,
                "cricket_route": chosen,
                "ms": [a["ms"], b["ms"]],
            }
        )
        if i % 100 == 0:
            print("Stills", i, flush=True)
    clips = []
    for r in sources["synthetic"]:
        entries = []
        before.reset()
        after.reset()
        # Source fps from the camera metadata only. Labels not used.
        fps = json.loads(synth_path(r["labels"]).read_text())["fps"]
        engines = [AdaptiveStream(fps), AdaptiveStream(fps)]
        engines[1].cricket = CricketDetector()
        for step, item in enumerate(r["images"], 1):
            assert item["rfilename"].endswith(f"f_{step:04d}.jpg")
            frame = cv.imread(str(synth_path(item)))
            if frame is None:
                raise ValueError(item["rfilename"])
            a = project(before.update(frame), frame)
            b = project(after.update(frame), frame)
            old_output, new_output = [e.step(frame) for e in engines]
            assert old_output["source"] == new_output["source"]
            entries.append(
                {
                    "key": item["rfilename"],
                    "old": a,
                    "new": b,
                    "auto_old": old_output["ball"],
                    "auto_new": new_output["ball"],
                    "cricket_route": old_output["source"] == "Cricket",
                    "shape": list(frame.shape[:2]),
                }
            )
        clips.append({"key": r["key"], "rows": entries})
    if manifest() != json.loads(FREEZE.read_text()):
        raise ValueError("Files changed")
    save(RESULT, {"stills": stills, "synthetic": clips})
    save(COMMIT, {"predictions": digest(RESULT), "freeze": digest(FREEZE)})


def compare(rows, truth, radius):
    stats = {}
    for name in ("old", "new", "auto_old", "auto_new"):
        c = Counter()
        for r, t in zip(rows, truth, strict=True):
            c.update(measure(r[name], t, radius))
        stats[name] = c
    for prefix in ("", "auto_"):
        counts = Counter()
        for r, t in zip(rows, truth, strict=True):
            if not t:
                continue
            a, b = [measure(r[prefix + n], t, radius)["hit"] for n in ("old", "new")]
            counts[("miss", "gain", "loss", "both")[2 * a + b]] += 1
        stats[prefix + "paired"] = counts
    stats["cricket_route"] = sum(r["cricket_route"] for r in rows)
    return stats


def still_labels(r):
    pts = []
    for line in still_paths(r)[1].read_text().splitlines():
        if not line.strip():
            continue
        c, *coords = map(float, line.split())
        if c == 0:
            x, y, w, h = coords
            if not (0 <= x <= 1 and 0 <= y <= 1 and min(w, h) >= 0):
                raise ValueError("Invalid reference")
            pts.append([1280 * x, 720 * y])
    return pts


def score():
    if json.loads(COMMIT.read_text()) != {
        "predictions": digest(RESULT),
        "freeze": digest(FREEZE),
    }:
        raise ValueError("Commit mismatch")
    if manifest() != json.loads(FREEZE.read_text()):
        raise ValueError("Files changed")
    data = json.loads(RESULT.read_text())
    sources = plan()
    assert [r["key"] for r in data["stills"]] == [r["key"] for r in sources["stills"]]
    radius = sources["radius"]
    result = {
        "stills": compare(
            data["stills"], [still_labels(r) for r in sources["stills"]], radius
        ),
        "ms_p50_p95": np.percentile(
            [r["ms"] for r in data["stills"]], [50, 95], axis=0
        ).tolist(),
    }
    rows = []
    truth = []
    for clip, r in zip(data["synthetic"], sources["synthetic"], strict=True):
        assert clip["key"] == r["key"]
        marks = json.loads(synth_path(r["labels"]).read_text())
        for i, row in enumerate(clip["rows"]):
            entry = marks["frames"][i]
            assert entry["frame"] == i + 1
            h, w = row["shape"]
            if entry["visible"]:
                x, y = entry["centre_px"]
                if not math.isfinite(x + y):
                    raise ValueError("Invalid center")
                truth.append([[1280 * x / w, 720 * y / h]])
            else:
                truth.append([])
            rows.append(row)
    result["synthetic"] = compare(rows, truth, radius)
    save(SCORES, result)
    print(result, flush=True)


if __name__ == "__main__":
    if not CHOICE.exists():
        select()
    if not RESULT.exists():
        predict_all()
    score()
