"""Paired clip resampling. Treat as descriptive because clips can share players."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("results/courthd/blind")


def difference(pairs, draws):
    points = np.asarray(pairs, dtype=float)
    sample = points[draws].sum(axis=1)
    valid = sample[:, 1] > 0
    changes = 100 * sample[valid, 0] / sample[valid, 1]
    return {
        "delta_pp": 100 * points[:, 0].sum() / points[:, 1].sum(),
        "improved": int((points[:, 0] > 0).sum()),
        "regressed": int((points[:, 0] < 0).sum()),
        "valid_draws": len(changes),
        "interval_pp": np.percentile(changes, [2.5, 97.5]).tolist(),
    }


def report(path):
    data = json.loads(path.read_text())
    before = data["before"]["videos"]
    after = data["after"]["videos"]
    names = sorted(after)
    assert set(before) == set(after)
    draws = np.random.default_rng(42).integers(len(names), size=(10000, len(names)))
    detection = []
    for n in names:
        a, b = [d[n]["detection"] for d in (before, after)]
        assert a["visible"] == b["visible"]
        detection.append([b["found"] - a["found"], b["visible"]])
    forecasts = {}
    for h in data["after"]["aggregate"]["horizons"]:
        forecasts[h] = {}
        for control in ("linear", "physics", "real", "fastpan2", "pan2"):
            pairs = []
            for n in names:
                trial = after[n]["horizons"][h]
                v = trial["variants"]
                pairs.append(
                    [v["both"]["hits"] - v[control]["hits"], trial["eligible"]]
                )
            forecasts[h][control] = difference(pairs, draws)
    return {
        "HD_minus_previous": difference(detection, draws),
        "combined_minus_control": forecasts,
    }


if __name__ == "__main__":
    results = {key: report(ROOT / (key + ".json")) for key in ("report", "literal")}
    (Path("results/tennis_kalman") / "sensitivity.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )
    for key, r in results.items():
        print(key, r["HD_minus_previous"])
        print("100ms", r["combined_minus_control"]["100"]["real"])
