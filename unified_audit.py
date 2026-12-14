"""Compare the same frozen stack across all sports without any sport hint."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2 as cv

import cricket_hd_data as cricket
import cricket_hd_labeled as indexed
from gsr_predict import bind
from gsr_stage import ROOT as GSR
from live_unified import Unified
from livehd_audit import (
    LOCK,
    ROOT,
    digest,
    frames,
    manifest,
    measure,
    save,
    sources,
    truth,
    windows,
)

DEST = ROOT / "unified"
COHORTS = ("gsr", "football", "indexed", "cricket", "tennis", "basketball", "badminton")


def verify():
    assert manifest() == json.loads(LOCK.read_text())
    files = [LOCK, Path(__file__), GSR / "selection.json", GSR / "freeze.json"]
    for run in ("ballnext", "ballfinal", "cricketnext", "cricketfinal"):
        cfg = ROOT.parent / run / "freeze.json"
        files.append(cfg)
        settings = json.loads(cfg.read_text())
        for p, sha in settings.get("sha256", settings).items():
            assert digest(p) == sha, p
    files.extend(
        map(
            Path,
            [
                "live_unified.py",
                "livehd_accel.py",
                "livehd_next.py",
                "motionfinal.py",
                "results/motionfinal/model.json",
                "cricket_hd_labeled.py",
                "gsr_predict.py",
            ],
        )
    )
    DEST.mkdir(exist_ok=True)
    bind(DEST / "freeze.json", {str(p): digest(p) for p in files})


def sample_list(sport):
    if sport == "gsr":
        plan = json.loads((GSR / "selection.json").read_text())
        return [
            dict(key=s, fps=plan["fps"], first=plan["first"], last=plan["last"])
            for s in plan["sequences"]
        ]
    return indexed.plan()["windows"] if sport == "indexed" else windows(sport)


def images(sport, r):
    if sport == "gsr":
        folder = GSR / r["key"]
        data = json.loads((folder / "inputs.json").read_text())
        for n in range(r["first"], r["last"] + 1):
            path = folder / "img1" / f"{n:06d}.jpg"
            assert digest(path) == data[str(path.relative_to(GSR))]
            yield cv.imread(str(path))
    elif sport == "indexed":
        yield from indexed.frames(r)
    else:
        yield from frames(r)


def run(sport):
    verify()
    dest = DEST / sport
    dest.mkdir(exist_ok=True)
    old = ROOT / ("run-" + sport)
    if sport != "gsr":
        inputs = json.loads((old / "inputs.json").read_text())
        if sport == "indexed":
            assert all(digest(p) == v for p, v in inputs.items())
        else:
            assert sources(sport) == inputs
    samples = sample_list(sport)
    for r in samples:
        target = dest / (r["key"] + ".json")
        if target.exists():
            continue
        model = Unified(r["fps"])
        rows = []
        for frame in images(sport, r):
            out = model.step(frame)
            row = {
                k: out[k] for k in ("ball", "score", "shift", "source", "state", "ms")
            }
            row["variants"] = out["forecast"]["variants"] if out["forecast"] else {}
            if sport == "gsr":
                row["people"] = model.people
            rows.append(row)
        save(target, rows)
        print(sport, r["key"], len(rows), flush=True)
    verify()
    bind(
        dest / "commit.json",
        dict(
            freeze=digest(DEST / "freeze.json"),
            outputs={r["key"]: digest(dest / (r["key"] + ".json")) for r in samples},
        ),
    )
    if sport == "gsr":
        return
    counter, routes = Counter(), Counter()
    for r in samples:
        rows = json.loads((dest / (r["key"] + ".json")).read_text())
        labels = indexed.truth(r) if sport == "indexed" else truth(r)
        targets = cricket.targets(r) if sport == "cricket" else None
        routes.update(o["source"] for o in rows)
        counter.update(measure(rows, labels, r["fps"], 32, targets))
    before = json.loads((old / "report.json").read_text())["sports"][sport]
    assert all(
        before.get(k, 0) == counter[k]
        for k in ("frames", "visible", "n100", "n250", "n500", "n1000", "n2000")
    )
    bind(dest / "report.json", dict(before=before, after=counter, routes=routes))
    print(sport, before.get("found", 0), counter["found"], flush=True)


if __name__ == "__main__":
    verify()
    if "monitor" in sys.argv:
        pending = list(COHORTS)
        while pending:
            for sport in pending.copy():
                key = "commit.json" if sport == "gsr" else "report.json"
                source = GSR if sport == "gsr" else ROOT / ("run-" + sport)
                if (source / key).exists():
                    run(sport)
                    pending.remove(sport)
            if pending:
                time.sleep(15)
