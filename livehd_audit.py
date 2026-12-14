"""Freeze every input and weight, make causal forecasts, then score against labels."""

import configparser
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

import cv2 as cv
import numpy as np

import ballhd_data
import cricket_hd_data as cricket
import football_source
from football import Tracks
from livehd import HORIZONS, Stream, offsets
from livehd_data import ROOT, plan, tensor
from motionhd import VARIANTS

LOCK = ROOT / "freeze.json"


def windows(sport):
    items = plan()["windows"] + cricket.plan()["windows"]
    result = [r for r in items if r["sport"] == sport]
    if not result:
        raise ValueError(sport)
    return result


LABELS = ROOT / "labels"


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(r):
    if r["sport"] == "cricket":
        return cricket.inputs(r)
    d = ROOT / r["key"]
    if r["sport"] in ["tennis", "basketball"]:
        return [d / "frames.npy"]
    return [
        d / (f"{i:06d}.jpg" if r["sport"] == "football" else f"{i:04d}.png")
        for i in range(r["start"], r["start"] + r["count"])
    ]


def frames(r):
    if r["sport"] == "cricket":
        yield from cricket.frames(r)
        return
    for p in inputs(r):
        if p.suffix == ".npy":
            a = np.load(p, mmap_mode="r")
            if not 0 < len(a) <= r["count"]:
                raise ValueError(p)
            yield from a
        else:
            im = cv.imread(str(p))
            if im is None:
                raise ValueError(p)
            yield im


def manifest():
    p = plan()
    assert json.loads((ROOT / "selection.json").read_text()) == p
    assert p["horizons"] == list(HORIZONS)
    assert not set(ballhd_data.TRAIN + ballhd_data.DEV) & {
        r["key"] for r in p["windows"]
    }
    paths = [Path(k) for k in json.loads(Path("results/audit/freeze.json").read_text())]
    paths += [
        Path(k)
        for k in [
            "results/ballhd/model.onnx",
            "results/ballhd/diverse.onnx",
            "results/ballhd/exposure.json",
            "results/cricket_hd/selection.json",
            "results/motionhd/model.json",
            "results/motionhd/cv.json",
            "results/motionhd/sources.json",
            "results/motionhd/tracks.npz",
            "results/scene/locked.json",
            "results/livehd/selection.json",
            "results/livehd/manifest.json",
            "results/livehd/full_test.json",
            "results/ballhd/games.json",
        ]
    ]
    paths += [
        Path(k + ".py")
        for k in [
            "livehd",
            "livehd_data",
            "livehd_audit",
            "motionhd",
            "motionhd_field",
            "motionhd_fit",
            "motionhd_validate",
            "motionhd_data",
            "ballhd",
            "ballhd_data",
            "ballhd_train",
            "ballhd_light",
            "cricket_hd_data",
            "football_source",
            "sprint_data",
        ]
    ]
    for r in p["windows"]:
        if r["sport"] == "football":
            paths.extend(
                ballhd_data.ROOT / r["key"] / n for n in ("seqinfo.ini", "gameinfo.ini")
            )
    return {str(path): digest(path) for path in paths}


def run_dir(sport):
    result = ROOT / ("run-" + sport)
    result.mkdir(exist_ok=True)
    return result


def sources(sport):
    return {str(p): digest(p) for r in windows(sport) for p in inputs(r)}


def predict(sport):
    folder = run_dir(sport)
    PRED = folder / "predictions.jsonl"
    if not (folder / "inputs.json").exists():
        save(folder / "inputs.json", sources(sport))
    verify_inputs = json.loads((folder / "inputs.json").read_text())
    assert sources(sport) == verify_inputs
    if not LOCK.exists():
        save(LOCK, manifest())
    frozen = json.loads(LOCK.read_text())
    assert manifest() == frozen
    chunks = []
    for r in windows(sport):
        stream = Stream(r["fps"])
        old = Tracks()
        rows = []
        target = folder / (r["key"] + ".json")
        if not target.exists():
            for im in frames(r):
                row = stream.step(im)
                forecast = row["forecast"]
                baseline = (
                    old.update(cv.resize(im, (1280, 720)))
                    if r["sport"] == "football"
                    else None
                )
                rows.append(
                    dict(
                        ball=row["ball"],
                        before=baseline["p"] if baseline else None,
                        variants=forecast["variants"] if forecast else {},
                        confidence=forecast["confidence"] if forecast else None,
                        score=row["score"],
                        state=row["state"],
                        source=row["source"],
                        ms=row["ms"],
                    )
                )
            save(target, dict(key=r["key"], rows=rows, freeze=digest(LOCK)))
        d = json.loads(target.read_text())
        assert d["key"] == r["key"] and d["freeze"] == digest(LOCK)
        chunks.append(d)
        print("Committed", r["key"], len(d["rows"]), flush=True)
    assert manifest() == frozen
    assert sources(sport) == verify_inputs
    with PRED.open("x") as f:
        for d in chunks:
            f.write(json.dumps(d, allow_nan=False) + "\n")
    save(
        folder / "commit.json",
        dict(
            sha256=digest(PRED),
            freeze=digest(LOCK),
            inputs=digest(folder / "inputs.json"),
        ),
    )


def truth(r):
    path = LABELS / (r["key"] + ".json")
    if path.exists():
        return json.loads(path.read_text())
    if r["sport"] == "cricket":
        values = cricket.truth(r)
    elif r["sport"] == "football":
        z = ballhd_data.setup()
        clip = r["key"]
        cfg = configparser.ConfigParser(interpolation=None)
        cfg.read([ballhd_data.ROOT / clip / n for n in ("gameinfo.ini", "seqinfo.ini")])
        meta = cfg["Sequence"]
        assert meta["gameid"] == r["game"] and int(meta["framerate"]) == r["fps"]
        ids = {
            int(k.split("_")[-1])
            for k, v in meta.items()
            if k.startswith("trackletid_") and v.split(";")[0].strip() == "ball"
        }
        data = football_source.files(z, [f"train/{clip}/gt/gt.txt"])[0]
        out = defaultdict(dict)
        for line in csv.reader(data.decode().splitlines()):
            i, b = map(int, line[:2])
            if b in ids:
                x, y, w, h = map(float, line[2:6])
                out[i][b] = [
                    (x + w * 0.5) * 1280 / int(meta["imwidth"]),
                    (y + h * 0.5) * 720 / int(meta["imheight"]),
                ]
        values = [out[i] for i in range(r["start"], r["start"] + r["count"])]
    elif r["sport"] == "badminton":
        indexed = {
            int(Path(x["image"]).stem.split("_")[-1]): x
            for x in json.loads((ROOT / "full_test.json").read_text())
        }
        values = []
        for i in range(r["start"], r["start"] + r["count"]):
            marks = [
                b
                for b in indexed.get(i, {}).get("bbox", [])
                if "shuttlecock" in b["rectanglelabels"]
            ]
            values.append(
                {
                    j: [
                        (b["x"] + b["width"] / 2) * 12.8,
                        (b["y"] + b["height"] / 2) * 7.2,
                    ]
                    for j, b in enumerate(marks)
                }
            )
    else:
        values = tensor(r, "y")
    save(path, values)
    return json.loads(path.read_text())


def measure(rows, labels, fps, radius, targets=None):
    if len(rows) != len(labels):
        raise ValueError("Unaligned labels")
    c = Counter()
    steps = offsets(fps)
    for i, (row, t) in enumerate(zip(rows, labels, strict=True)):
        c["frames"] += 1
        point = row["ball"]
        if not t:
            c["unlabeled"] += 1
            c["unverified"] += int(point is not None)
            continue
        c["visible"] += 1
        if (
            row.get("before")
            and min(dist(row["before"], q) for q in t.values()) <= radius
        ):
            c["before"] += 1
        key = min(t, key=lambda k: dist(point, t[k])) if point is not None else None
        hit = key is not None and dist(point, t[key]) <= radius
        c["found" if hit else "missing" if key is None else "wrong"] += 1
        for tol in (8, 16):
            c[f"within{tol}"] += int(key is not None and dist(point, t[key]) <= tol)
        if row.get("score", 0) >= 0.8:
            c["high_score"] += 1
            c["high_score_wrong"] += int(not hit)
        for j, (h, step) in enumerate(zip(HORIZONS, steps, strict=True)):
            due = i + step if targets is None else int(targets[i][j])
            if due < 0 or due >= len(rows):
                continue
            end = labels[due]
            if not t.keys() & end.keys():
                continue
            c[f"n{h}"] += 1
            if not row["variants"]:
                c[f"abstain{h}"] += 1
                continue
            if not hit or key not in end:
                continue
            for v in VARIANTS:
                error = dist(row["variants"][v][j], end[key])
                c[f"{v}{h}"] += int(error <= radius)
    return c


def score(sport):
    folder = run_dir(sport)
    PRED = folder / "predictions.jsonl"
    assert sources(sport) == json.loads((folder / "inputs.json").read_text())
    assert json.loads((folder / "commit.json").read_text()) == dict(
        sha256=digest(PRED), freeze=digest(LOCK), inputs=digest(folder / "inputs.json")
    )
    assert manifest() == json.loads(LOCK.read_text())
    LABELS.mkdir(exist_ok=True)
    by = defaultdict(Counter)
    games = defaultdict(Counter)
    stats = []
    for row, line in zip(windows(sport), PRED.read_text().splitlines(), strict=True):
        d = json.loads(line)
        assert d["key"] == row["key"] and digest(LOCK) == d["freeze"]
        counts = measure(
            d["rows"],
            truth(row),
            row["fps"],
            plan()["threshold"],
            cricket.targets(row) if sport == "cricket" else None,
        )
        by[row["sport"]].update(counts)
        games[f"{row['sport']} / {row['game']}"].update(counts)
        stats.append(dict(key=row["key"], counts=counts))
        print(row["key"], "scored", flush=True)
    save(folder / "scores.json", stats)
    save(
        folder / "report.json",
        dict(
            sports=by,
            games=games,
            variants=VARIANTS,
            horizons=HORIZONS,
            selection=digest(
                cricket.MANIFEST if sport == "cricket" else ROOT / "selection.json"
            ),
            reference="External machine tracking agreement only"
            if sport == "cricket"
            else "Dataset labels",
            predictions=digest(PRED),
            labels={
                r["key"]: digest(LABELS / (r["key"] + ".json")) for r in windows(sport)
            },
        ),
    )


if __name__ == "__main__":
    {"predict": predict, "score": score}[sys.argv[1]](sys.argv[2])
