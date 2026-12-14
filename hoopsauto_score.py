"""Audit end-to-end hits, abstentions, paired coordinate drift and backend timing."""

import json
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

import numpy as np

from hoopsauto import (
    COMMIT,
    IDS,
    LOCK,
    METHODS,
    ROOT,
    SETS,
    digest,
    old,
    output,
    save,
    seal,
)
from hoopsfast import HEIGHT, WIDTH
from livehd import HORIZONS, offsets
from livehd_audit import measure

RADIUS = 32


def stats(values):
    if not len(values):
        return {"n": 0}
    v = np.asarray(values, dtype=float)
    assert np.isfinite(v).all()
    return {
        "n": len(values),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
        "max": float(v.max()),
        "nonzero": int((v > 0).sum()),
        "gt1": int((v > 1).sum()),
        "gt32": int((v > 32).sum()),
    }


def status(row, truth):
    if not truth:
        return "unverified" if row["ball"] is not None else "unlabeled"
    if row["ball"] is None:
        return "missing"
    return "found" if dist(row["ball"], truth["target"]) <= RADIUS else "wrong"


def read(i, record):
    path = output(i)
    assert digest(path) == record["outputs"][str(i)]
    pair = json.loads(path.read_text())
    assert pair["freeze"] == record["freeze"]
    assert all("CoreMLExecutionProvider" in p for p in pair["providers"])
    n = len(old.images(i))
    assert len(pair["fingerprints"]) == len(pair["shapes"]) == n
    for rows in pair["runs"].values():
        assert [r["frame"] for r in rows] == list(range(n))
    return pair, old.labels(i)


def evaluate(dataset, ids, ledger=None):
    totals = {k: Counter() for k in METHODS}
    timings = defaultdict(list)
    routes = {k: Counter() for k in METHODS}
    drift = defaultdict(list)
    clips = {}
    counts = Counter()
    for i in ids:
        pair, labels = dataset[i]
        clip = clips[str(i)] = {}
        for key in METHODS:
            runs = pair["runs"][key]
            timings[key].extend(r["ms"] for r in runs)
            routes[key].update(r["source"] for r in runs)
            timings[key + "-basket"].extend(
                r["ms"] for r in runs if r["source"] == "Basketball"
            )
            m = measure(runs, labels, old.FPS, RADIUS)
            totals[key].update(m)
            clip[key] = m
        for n, (a, b) in enumerate(
            zip(*[pair["runs"][k] for k in METHODS], strict=True)
        ):
            assert a["shift"] == b["shift"]
            counts["route_changes"] += int(a["source"] != b["source"])
            counts["state_changes"] += int(a["state"] != b["state"])
            if b["source"] == "Basketball":
                h, w = pair["shapes"][n]
                scale = WIDTH / max(h, w)
                fixed = (
                    round(w * scale) == WIDTH
                    and HEIGHT - 32 < round(h * scale) <= HEIGHT
                )
                counts["both_coreml" if fixed else "general_cpu_fallback"] += 1
            point = [a["ball"], b["ball"]]
            seen = [p is not None for p in point]
            counts["availability_changes"] += int(seen[0] != seen[1])
            if all(seen):
                drift["center_px"].append(dist(*point))
                drift["score_abs"].append(abs(a["score"] - b["score"]))
                if b["source"] == "Basketball":
                    drift["basket_center_px"].append(dist(*point))
            hits = [status(x, labels[n]) for x in (a, b)]
            counts["gain"] += int(hits[1] == "found" and hits[0] != "found")
            counts["loss"] += int(hits[0] == "found" and hits[1] != "found")
            counts["status_changes"] += int(hits[0] != hits[1])
            counts["forecast_availability_changes"] += int(
                bool(a["variants"]) != bool(b["variants"])
            )
            if a["variants"] and b["variants"]:
                for j, h in enumerate(HORIZONS):
                    drift[f"forecast_{h}_px"].append(
                        dist(a["variants"]["both"][j], b["variants"]["both"][j])
                    )
            if ledger is not None:
                endpoints = {}
                for j, (ms, step) in enumerate(
                    zip(HORIZONS, offsets(old.FPS), strict=True)
                ):
                    if not labels[n] or n + step >= len(labels) or not labels[n + step]:
                        continue
                    endpoints[str(ms)] = [
                        "abstain"
                        if not row["variants"]
                        else "start_miss"
                        if hit != "found"
                        else "hit"
                        if dist(row["variants"]["both"][j], labels[n + step]["target"])
                        <= RADIUS
                        else "endpoint_miss"
                        for row, hit in zip((a, b), hits, strict=True)
                    ]
                ledger.append(
                    {
                        "id": i,
                        "image": n + 1,
                        "label": labels[n],
                        "routes": [a["source"], b["source"]],
                        "detection": hits,
                        "combined": endpoints,
                    }
                )
    left, right = totals.values()
    delta = {k: right[k] - left[k] for k in sorted(set(left) | set(right))}
    assert delta["found"] == counts["gain"] - counts["loss"]
    assert delta["visible"] == delta["frames"] == 0
    return {
        "totals": totals,
        "routes": routes,
        "clips": clips,
        "delta": delta,
        "paired": counts,
        "drift": {k: stats(v) for k, v in drift.items()},
        "timing_ms": {
            k: {
                **stats(v),
                "fps": len(v) * 1000 / sum(v) if v else None,
                "within_33ms": sum(t <= 1000 / 30 for t in v),
            }
            for k, v in timings.items()
        },
    }


def score():
    seal()
    record = json.loads(COMMIT.read_text())
    assert record["freeze"] == digest(LOCK)
    dataset = {i: read(i, record) for i in IDS}
    ledger = []
    groups = {key: evaluate(dataset, ids) for key, ids in SETS.items()}
    groups["all"] = evaluate(dataset, IDS, ledger)
    groups["evidence"] = {
        "methods": list(METHODS),
        "commit": digest(COMMIT),
        "scorer": digest(Path(__file__)),
        "providers": dataset[IDS[0]][0]["providers"],
        "init_ms": {
            k: stats([v[0]["init_ms"][k] for v in dataset.values()]) for k in METHODS
        },
    }
    return groups, ledger


if __name__ == "__main__":
    data, ledger = score()
    save(ROOT / "ledger.json", ledger)
    save(ROOT / "report.json", data)
    for key in [*SETS, "all"]:
        g = data[key]
        print(key, g["routes"], g["paired"], g["drift"]["center_px"])
