"""Version comparison on existing data. Never claim these are new holdouts."""

import json
import sys
from collections import Counter
from pathlib import Path

import cricket_hd_data as cricket
import cricket_hd_labeled as indexed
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
from livehd_next import AdaptiveStream

DEST = ROOT / "adaptive"
MODEL = Path("results/cricketnext/freeze.json")


def verify():
    assert manifest() == json.loads(LOCK.read_text())
    for path, checksum in json.loads(MODEL.read_text()).items():
        assert digest(path) == checksum, path
    return dict(live=digest(LOCK), specialist=digest(MODEL), scorer=digest(__file__))


def evaluate(sport):
    folder = DEST / sport
    folder.mkdir(exist_ok=True, parents=True)
    lock = folder / "freeze.json"
    if not lock.exists():
        save(lock, verify())
    assert verify() == json.loads(lock.read_text())
    old = ROOT / ("run-" + sport)
    ref = json.loads((old / "report.json").read_text())
    if sport == "indexed":
        assert all(
            digest(p) == v
            for p, v in json.loads((old / "inputs.json").read_text()).items()
        )
        samples = indexed.plan()["windows"]
    else:
        assert sources(sport) == json.loads((old / "inputs.json").read_text())
        samples = windows(sport)
    for r in samples:
        p = folder / (r["key"] + ".json")
        if p.exists():
            continue
        engine = AdaptiveStream(r["fps"])
        rows = []
        for im in indexed.frames(r) if sport == "indexed" else frames(r):
            o = engine.step(im)
            rows.append(
                dict(
                    ball=o["ball"],
                    source=o["source"],
                    score=o["score"],
                    variants=o["forecast"]["variants"] if o["forecast"] else {},
                )
            )
        save(p, rows)
        print("Predicted", r["key"], flush=True)
    assert verify() == json.loads(lock.read_text())
    commit = folder / "commit.json"
    mapping = {r["key"]: digest(folder / (r["key"] + ".json")) for r in samples}
    if not commit.exists():
        save(commit, mapping)
    assert mapping == json.loads(commit.read_text())
    stats = Counter()
    routes = Counter()
    for r in samples:
        rows = json.loads((folder / (r["key"] + ".json")).read_text())
        routes.update(x["source"] for x in rows)
        target = indexed.truth(r) if sport == "indexed" else truth(r)
        due = cricket.targets(r) if sport == "cricket" else None
        stats.update(measure(rows, target, r["fps"], 32, due))
    before = ref["sports"][sport]
    assert all(
        before.get(k, 0) == stats[k]
        for k in ["frames", "visible", "n100", "n250", "n500", "n1000", "n2000"]
    )
    save(folder / "report.json", dict(before=before, after=stats, routes=routes))
    print(sport, before["found"], stats["found"], routes, flush=True)


if __name__ == "__main__":
    for cohort in sys.argv[1:]:
        evaluate(cohort)
