"""Regression check on already scored windows. No fresh match claim."""

import json
import sys
from collections import Counter
from pathlib import Path

from court_stream import CourtStream
from court_temporal import ROOT
from gsr_predict import bind
from livehd_audit import ROOT as PRIOR
from livehd_audit import digest, frames, measure, save, sources, truth, windows
from unified_audit import DEST, verify


def lock(stage):
    verify()
    folder = ROOT / stage
    folder.mkdir(exist_ok=True)
    spec = ROOT / (stage + ".json")
    assert all(digest(k) == v for k, v in json.loads(spec.read_text())["files"].items())
    paths = [spec, Path(__file__), Path("court_stream.py"), DEST / "freeze.json"]
    bind(folder / "freeze.json", {str(p): digest(p) for p in paths})
    return folder


def score(stage, cohort):
    folder = lock(stage) / cohort
    folder.mkdir(exist_ok=True)
    old = PRIOR / ("run-" + cohort)
    ref = json.loads((old / "report.json").read_text())["sports"][cohort]
    assert sources(cohort) == json.loads((old / "inputs.json").read_text())
    samples = windows(cohort)
    for r in samples:
        out = folder / (r["key"] + ".json")
        if not out.exists():
            model = CourtStream(r["fps"], stage)
            rows = []
            for im in frames(r):
                o = model.step(im)
                rows.append(
                    dict(
                        ball=o["ball"],
                        score=o["score"],
                        source=o["source"],
                        ms=o["ms"],
                        variants=o["forecast"]["variants"] if o["forecast"] else {},
                    )
                )
            save(out, rows)
        print(r["key"], flush=True)
    lock(stage)
    bind(
        folder / "commit.json",
        {r["key"]: digest(folder / (r["key"] + ".json")) for r in samples},
    )
    total = Counter()
    routes = Counter()
    per = {}
    for r in samples:
        rows = json.loads((folder / (r["key"] + ".json")).read_text())
        routes.update(x["source"] for x in rows)
        per[r["key"]] = measure(rows, truth(r), r["fps"], 32)
        total.update(per[r["key"]])
    assert all(
        ref[k] == total[k]
        for k in ("visible", "frames", "n100", "n250", "n500", "n1000", "n2000")
    )
    bind(
        folder / "report.json",
        dict(before=ref, after=total, routes=routes, windows=per),
    )
    print(routes, total, flush=True)


if __name__ == "__main__":
    for cohort in sys.argv[2:]:
        score(sys.argv[1], cohort)
