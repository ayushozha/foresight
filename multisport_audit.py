"""Replay committed selections with one frozen image-only sport router."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2 as cv

import hoopsfresh as hoops
import tennisfresh_score as tennis
import unified_audit as prior
from gsr_predict import bind
from livehd_audit import ROOT, digest, measure, save, sources, truth
from multisport import MultiSport

DEST = ROOT / "multi"
COHORTS = (
    "badminton",
    "tennisfresh",
    "hoopsfresh",
    "tennis",
    "football",
    "cricket",
    "basketball",
    "indexed",
    "gsr",
)


def lock():
    prior.verify()
    DEST.mkdir(exist_ok=True)
    paths = [
        Path(__file__),
        prior.DEST / "freeze.json",
        tennis.PLAN,
        hoops.ROOT / "lock.json",
    ]
    paths.extend(
        Path(n + ".py")
        for n in "multisport scenefinal balltime ballscale ballscale_patches court_temporal hoopsnext tennisfresh_score hoopsfresh sprint_heat detect".split()
    )
    paths.extend(
        ROOT.parent / n
        for n in "ballscale/ranker.onnx court/initial.json court/initial-2400.onnx scenefinal/head.npz scenefinal/backbone.onnx hoopsnext/final.json rematch/hoop.onnx detection/yolo11n.onnx".split()
    )
    bind(
        DEST / "freeze.json",
        dict(
            files={str(p): digest(p) for p in paths}, cohorts=list(COHORTS), radius=32
        ),
    )


def plan(s):
    if s == "tennisfresh":
        return [
            dict(r, fps=tennis.predictions(r)["details"]["fps"])
            for r in tennis.windows()
        ]
    if s == "hoopsfresh":
        hoops.seal()
        return [dict(key=str(i), fps=hoops.FPS, id=i) for i in hoops.SPLIT]
    if s != "gsr":
        data = json.loads((ROOT / ("run-" + s) / "inputs.json").read_text())
        if s == "indexed":
            assert all(digest(p) == v for p, v in data.items())
        else:
            assert sources(s) == data
    return prior.sample_list(s)


def frames(s, r):
    if s == "tennisfresh":
        return tennis.frames(r)
    if s == "hoopsfresh":
        return (cv.imread(str(p)) for p in hoops.imgs(r["id"]))
    return prior.images(s, r)


def labels(s, r):
    if s == "tennisfresh":
        return tennis.reference(r)
    if s == "hoopsfresh":
        return hoops.truth(r["id"])
    if s == "indexed":
        return prior.indexed.truth(r)
    return truth(r)


def run(s):
    lock()
    folder = DEST / s
    folder.mkdir(exist_ok=True)
    samples = plan(s)
    paths = {r["key"]: folder / (r["key"] + ".json") for r in samples}
    for r in samples:
        p = paths[r["key"]]
        if p.exists():
            continue
        stream = MultiSport(r["fps"])
        rows = []
        for im in frames(s, r):
            v = stream.step(im)
            row = {
                k: v[k]
                for k in ("ball", "source", "scene", "score", "shift", "state", "ms")
            }
            row["variants"] = v["forecast"]["variants"] if v["forecast"] else {}
            if s == "gsr":
                row["people"] = stream.people
            rows.append(row)
        save(p, rows)
        print(s, p.stem, len(rows), flush=True)
    lock()
    bind(
        folder / "commit.json",
        dict(
            freeze=digest(DEST / "freeze.json"),
            outputs={k: digest(p) for k, p in paths.items()},
        ),
    )
    if s == "gsr":
        return
    routes = Counter()
    total = Counter()
    per = {}
    for r in samples:
        rows = json.loads(paths[r["key"]].read_text())
        routes.update(x["source"] for x in rows)
        times = prior.cricket.targets(r) if s == "cricket" else None
        m = measure(rows, labels(s, r), r["fps"], 32, times)
        per[r["key"]] = m
        total.update(m)
    if s not in ("tennisfresh", "hoopsfresh"):
        ref = json.loads((ROOT / ("run-" + s) / "report.json").read_text())["sports"][s]
        assert all(
            ref.get(k, 0) == total[k]
            for k in ("visible", "frames", "n100", "n250", "n500", "n1000", "n2000")
        )
    bind(folder / "report.json", dict(after=total, routes=routes, windows=per))
    print(s, routes, total["found"], total["visible"], flush=True)


if __name__ == "__main__":
    lock()
    queue = list(COHORTS) if "monitor" in sys.argv else sys.argv[1:]
    while queue:
        for s in queue.copy():
            if (
                s not in ("gsr", "tennisfresh", "hoopsfresh")
                and not (ROOT / ("run-" + s) / "report.json").exists()
            ):
                continue
            run(s)
            queue.remove(s)
        if queue:
            time.sleep(15)
