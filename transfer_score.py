"""Score sparse, original annotations only after each full prediction batch is locked."""

import csv
import sys
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

from gsr_predict import bind
from livehd import HORIZONS, SIZE, offsets
from livehd_audit import digest, measure
from motionhd import VARIANTS
from transfer_inputs import ROOT, fetch, groups, read, video
from transfer_predict import FREEZE, seal

RADIUS = 32


def align(rows, n, shape):
    labels = [{} for _ in range(n)]
    seen = set()
    for row in rows:
        i = int(row["Frame"])
        if i in seen or not 0 <= i < n:
            raise ValueError(("Duplicate or invalid reference", i, n))
        seen.add(i)
        if int(row["Visibility"]) == 1:
            labels[i] = {
                "ball": [
                    float(row[k]) * scale / source
                    for k, scale, source in zip(("X", "Y"), SIZE, shape, strict=True)
                ]
            }
    return labels, len(seen)


def score(rows, labels, fps):
    pair = measure(rows, labels, fps, RADIUS)
    endpoint = Counter()
    for i, truth in enumerate(labels):
        if not truth:
            continue
        for j, (h, step) in enumerate(zip(HORIZONS, offsets(fps), strict=True)):
            if i < step:
                continue
            forecasts = rows[i - step]["variants"]
            endpoint[f"n{h}"] += 1
            if not forecasts:
                endpoint[f"abstain{h}"] += 1
                continue
            for key in VARIANTS:
                endpoint[f"{key}{h}"] += int(
                    dist(forecasts[key][j], truth["ball"]) <= RADIUS
                )
    return {
        "paired": pair,
        "endpoint": endpoint,
        "routes": Counter(r["source"] for r in rows),
    }


def run(names):
    seal()
    batches = groups(read(ROOT / "info.json"))
    meta = read(ROOT / "hashes.json")
    stats = defaultdict(lambda: defaultdict(Counter))
    per = {}
    for name in names:
        commit = read(ROOT / f"{name}-commit.json")
        batch = batches[name]
        paths = [video(v).with_suffix(".json") for v in batch]
        if commit != {
            "freeze": digest(FREEZE),
            "outputs": {p.name: digest(p) for p in paths},
        }:
            raise ValueError("Modified batch")
        for v, path in zip(batch, paths, strict=True):
            r = read(path)
            csv_path = ROOT / f"{v['clip_uid']}.csv"
            fetch(
                f"{v['sport']}/all/{v['match_id']}/csv/{v['round_id']}_ball.csv",
                csv_path,
                meta,
            )
            with csv_path.open(encoding="utf-8-sig") as f:
                labels, n = align(
                    csv.DictReader(f), len(r["rows"]), (v["width"], v["height"])
                )
            report = score(r["rows"], labels, r["fps"])
            report["paired"]["annotated"] = n
            for k, counts in report.items():
                stats[v["sport"]][k].update(counts)
            per[v["clip_id"]] = report
    result = {
        "aggregate": stats,
        "clips": per,
        "freeze": digest(FREEZE),
        "scorer": digest(Path(__file__)),
    }
    bind(ROOT / ("-".join(names) + "-scores.json"), result)
    for sport, d in stats.items():
        print(sport, dict(d["paired"]), dict(d["endpoint"]), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
