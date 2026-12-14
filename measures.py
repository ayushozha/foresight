import json
from pathlib import Path
from statistics import median

import numpy as np

base = Path("results")
# Approximate cue centers in 400 x 226 aligned crops, real vs PAN, at 0.5s then 1.5s.
points = {
    16: [[158, 81, 166, 118], [148, 55, 252, 101]],
    17: [[230, 77, 217, 74], [274, 78, 264, 89]],
    18: [[223, 96, 242, 85], [183, 104, 260, 101]],
    19: [[173, 151, 154, 145], [170, 148, 166, 149]],
    20: [[241, 90, 289, 101], [164, 67, 291, 96]],
    21: [[228, 63, 228, 61], [269, 94, 264, 86]],
    22: [[155, 89, 171, 87], [165, 102, 161, 114]],
    23: [[206, 95, 248, 104], [158, 100, 224, 113]],
    24: [[208, 117, 247, 100], [161, 118, 251, 69]],
    25: [[263, 139, 218, 108], [145, 183, 248, 123]],
    65: [[105, 202, 79, 143], [222, 190, 160, 171]],
    75: [[212, 145, 162, 161], [269, 114, 200, 153]],
    136: [[253, 171, 174, 130], [286, 145, 244, 155]],
}


def stats():
    allerr = []
    for n, ps in points.items():
        errors = [round(np.hypot(x - u, y - v) / 4, 2) for x, y, u, v in ps]
        allerr.append(errors)
        (base / f"new{n}" / "metrics.json").write_text(
            json.dumps(dict(points=ps, errors=errors))
        )
    print("PAN median % width", np.median(allerr, axis=0))
    runs = [json.loads(f.read_text()) for f in base.glob("*/run.json")]
    print("runs", len(runs), "seconds", median(r["seconds"] for r in runs))
    t = json.load(open("results/transfer.json"))
    rows = []
    for n, r in t.items():
        valid = [a for a in r["rows"] if a["error"] is not None]
        rows += [(a, r["radius"] * 2) for a in r["rows"]]
        print(
            n,
            len(valid),
            len(r["rows"]),
            sum(a["error"] <= 2 * r["radius"] for a in valid),
            r["ms"],
        )
    for k in ["static", "linear", "fitted", "error"]:
        v = [a[k] / d for a, d in rows if a[k] is not None]
        print(k, len(v), sum(e <= 1 for e in v), np.median(v), np.mean(v))


if __name__ == "__main__":
    stats()
