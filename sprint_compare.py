"""The same motion student and scoring rules for both ball detectors."""

import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from sprint_data import ROOT, D, sequence
from sprint_eval import infer, score
from sprint_heat import detect, net
from sprint_motion import forecast, movement


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def newer(frames, m):
    track = []
    shifts = []
    rows = []
    times = []
    for i, im in enumerate(frames):
        start = perf_counter_ns()
        old = frames[max(i - 1, 0)]
        shifts.append(movement(old, im))
        p, conf = detect(im, old, track[-1] if track else None)
        if p is None or track and np.linalg.norm(np.subtract(track[-1], p)) > 75:
            track = []
        if p is not None:
            track.append(p)
        pred = (
            forecast(track[-3:], shifts[-2:], m).tolist() if len(track) >= 3 else None
        )
        times.append((perf_counter_ns() - start) / 1e6)
        rows.append(dict(p=p, score=conf, pred=pred, camera=shifts[-1]))
    return rows, times


def compare():
    assert all(
        digest(Path(p)) == s
        for p, s in json.loads((ROOT / "freeze.json").read_text()).items()
    )
    m = json.loads((ROOT / "joint.json").read_text())
    extra = ROOT / "extra"
    train = sorted(D.glob("train*.npz")) + sorted(extra.glob("train*.npz"))
    test = sorted(D.glob("test*.npz")) + sorted(extra.glob("test*.npz"))
    assert len(train) == 37 and len(test) == 44
    lock = {
        str(p): digest(p)
        for p in [
            *train,
            ROOT / "heat.onnx",
            Path("sprint_heat.py"),
            Path("sprint_train.py"),
            Path("sprint_compare.py"),
        ]
    }
    (ROOT / "heat-lock.json").write_text(json.dumps(lock))
    seen = set()
    for p in train:
        x, _ = sequence(p)
        seen.update(hashlib.sha256(f).digest() for f in x)
    net()
    ms = []
    results = []
    for p in test:
        x, y = sequence(p)
        if any(hashlib.sha256(f).digest() in seen for f in x):
            print("duplicate excluded", p)
            continue
        old, _ = infer(x, m)
        new, times = newer(x, m)
        ms.extend(times)
        (ROOT / ("heat-" + p.stem + ".json")).write_text(json.dumps(new))
        row = dict(
            name=p.stem,
            sport=p.name.split("-")[1],
            digest=digest(p),
            fresh=p.parent == extra,
            before=score(old, y, m),
            **score(new, y, m),
        )
        results.append(row)
    out = dict(ms=np.percentile(ms, [50, 95]).tolist(), results=results)
    (ROOT / "compare.json").write_text(json.dumps(out))
    for sport in ("soccer", "basket", "tennis", "fresh", "all"):
        data = [
            r
            for r in results
            if sport in ("all", r["sport"]) or (sport == "fresh" and r["fresh"])
        ]
        for items in ([d["before"] for d in data], data):
            print(
                sport,
                len(items),
                *[
                    sum(x[k] for x in items)
                    for k in ("frames", "visible", "found", "wrong", "absentFalse")
                ],
                [
                    (
                        h,
                        sum(x["errors"][h]["hits"] for x in items),
                        sum(x["errors"][h]["eligible"] for x in items),
                    )
                    for h in ("1", "3", "6", "12", "24")
                ],
            )
    print(out["ms"])


if __name__ == "__main__":
    compare()
