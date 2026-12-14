"""Summarize the full paired test with clip-clustered uncertainty."""

import json

import numpy as np

from hoopsnext_audit import COMMIT, METHODS, ROOT, SETS, digest, output
from livehd import HORIZONS
from livehd_audit import save


def summarize():
    report = ROOT / "report.json"
    overlap = ROOT / "overlap.json"
    totals = {"evidence": {p.name: digest(p) for p in (report, overlap, COMMIT)}}
    data = json.loads(report.read_text())
    rng = np.random.default_rng(143)
    for name, ids in SETS.items():
        aggregate = data[name]
        index = rng.integers(len(ids), size=(10000, len(ids)))
        measures = {}
        for k, n in [
            ("found", "visible"),
            ("within8", "visible"),
            ("within16", "visible"),
        ] + [(f"both{h}", f"n{h}") for h in HORIZONS]:
            values = np.asarray(
                [
                    [
                        [aggregate[method]["clips"][str(i)].get(field, 0) for i in ids]
                        for field in [k, n]
                    ]
                    for method in METHODS
                ]
            )
            assert np.array_equal(values[0, 1], values[1, 1])
            difference = values[1, 0] - values[0, 0]
            count = values[0, 1]
            denom = count[index].sum(1)
            delta = 100 * difference[index].sum(1)[denom > 0] / denom[denom > 0]
            measures[k] = {
                "hits": values[:, 0].sum(1).tolist(),
                "n": int(count.sum()),
                "change_pp": float(100 * difference.sum() / count.sum()),
                "wins": int((difference > 0).sum()),
                "ties": int((difference == 0).sum()),
                "losses": int((difference < 0).sum()),
                "clip_bootstrap95_pp": np.percentile(delta, [2.5, 97.5]).tolist(),
            }
        durations = {}
        for method in METHODS:
            times = np.array(
                [
                    row["ms"]
                    for i in ids
                    for row in json.loads(output(i, method).read_text())
                ]
            )
            durations[method] = {
                "frames": len(times),
                "mean_ms": float(times.mean()),
                "p50_ms": float(np.median(times)),
                "p95_ms": float(np.percentile(times, 95)),
            }
        totals[name] = {"measures": measures, "timing": durations}
        print(name, measures["found"], durations)
    save(ROOT / "summary.json", totals)


if __name__ == "__main__":
    summarize()
