"""Forecast first, score after. Nominal frame steps only, no source fps assumptions."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from sprint_ball import find, model
from sprint_data import ROOT, D, sequence
from sprint_fit import HORIZONS
from sprint_motion import forecast, movement


def infer(frames, coef):
    history = []
    rows = []
    times = []
    camera = []
    for i, im in enumerate(frames):
        start = perf_counter_ns()
        camera.append(movement(frames[max(0, i - 1)], im))
        point, conf = find(im, frames[max(0, i - 1)], history[-1] if history else None)
        if point is None or (
            history and np.linalg.norm(np.subtract(history[-1], point)) > 75
        ):
            history = []
        if point is not None:
            history.append(point)
        preds = None
        if len(history) >= 3:
            preds = forecast(history[-3:], camera[-2:], coef).tolist()
        times.append((perf_counter_ns() - start) / 1e6)
        rows.append(dict(p=point, score=conf, pred=preds, camera=camera[-1]))
    return rows, times


def hits(a, b):
    return (
        a is not None and min(b) >= 0 and np.linalg.norm(np.subtract(a, b)) * 2.5 <= 32
    )


def score(rows, pts, coef):
    assert len(rows) == len(pts)
    visible = pts[:, 0] >= 0
    correct = [bool(hits(r["p"], xy)) for r, xy in zip(rows, pts)]
    summary = dict(
        frames=len(rows),
        visible=int(visible.sum()),
        found=sum(correct),
        wrong=sum(r["p"] is not None and not ok for r, ok in zip(rows, correct)),
        absentFalse=sum(r["p"] is not None and not v for r, v in zip(rows, visible)),
    )
    summary["errors"] = {}
    for k, h in enumerate(HORIZONS):
        eligible = 0
        errors = []
        oracle = []
        allhits = 0
        for i in range(2, len(rows) - h):
            if not (visible[i] and visible[i + h]):
                continue
            eligible += 1
            truth = pts[i + h]
            if visible[i - 2 : i + 1].all():
                prev = pts[i - 2 : i + 1]
                guess = forecast(
                    prev, [rows[i - 1]["camera"], rows[i]["camera"]], coef
                )[k]
                oracle.append(float(np.linalg.norm(guess - truth) * 2.5))
            if rows[i]["pred"] is None or not correct[i]:
                continue
            error = float(np.linalg.norm(rows[i]["pred"][k] - truth) * 2.5)
            errors.append(error)
            allhits += int(error <= 32)
        summary["errors"][str(h)] = dict(
            eligible=eligible, hits=allhits, errors=errors, knownHistory=oracle
        )
    return summary


def evaluate():
    frozen = json.loads((ROOT / "freeze.json").read_text())
    assert all(
        sha256(Path(f).read_bytes()).hexdigest() == digest
        for f, digest in frozen.items()
    )
    coef = json.loads((ROOT / "joint.json").read_text())
    model()
    seen = set()
    for path in D.glob("train*.npz"):
        frames, _ = sequence(path)
        seen.update(sha256(x).digest() for x in frames)
    out = []
    ms = []
    files = sorted(D.glob("test*.npz"))
    assert len(files) == 23
    for path in files:
        frames, labels = sequence(path)
        assert all(sha256(x).digest() not in seen for x in frames)
        rows, times = infer(frames, coef)
        ms.extend(times)
        pred = ROOT / (path.stem + ".json")
        pred.write_text(json.dumps(rows))
        out.append(
            dict(
                name=path.stem,
                sport=path.name.split("-")[1],
                digest=sha256(path.read_bytes()).hexdigest(),
                **score(rows, labels, coef),
            )
        )
    (ROOT / "summary.json").write_text(
        json.dumps(dict(results=out, ms=np.percentile(ms, [50, 95]).tolist()), indent=1)
    )
    for sport in ("soccer", "basket", "tennis", "all"):
        items = [x for x in out if x["sport"] == sport or sport == "all"]
        print(
            sport,
            len(items),
            *[
                sum(x[k] for x in items)
                for k in ("frames", "visible", "found", "wrong", "absentFalse")
            ],
        )
        for h in HORIZONS:
            z = [x["errors"][str(h)] for x in items]
            e = sum([x["errors"] for x in z], [])
            g = sum([x["knownHistory"] for x in z], [])
            print(
                h,
                "steps",
                sum(x["eligible"] for x in z),
                len(e),
                sum(x["hits"] for x in z),
                round(np.mean(e), 1) if e else None,
                len(g),
                sum(i <= 32 for i in g),
            )
    print("ms", np.percentile(ms, [50, 95]))


if __name__ == "__main__":
    evaluate()
