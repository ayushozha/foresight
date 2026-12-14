"""Motion-only diagnostic with perfect causal ball history. Not end-to-end testing."""

import configparser
import csv
import hashlib
import json
import math

import numpy as np

from motionhd import HORIZONS, ROOT, VARIANTS, Predictor

DEV = range(75, 78)
RADIUS = 32


def load(i):
    if i not in DEV:
        raise ValueError("This diagnostic accepts only the development clips")
    folder = ROOT.parent / "ballhd" / f"SNMOT-{i:03d}"
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read([folder / "gameinfo.ini", folder / "seqinfo.ini"])
    info = cfg["Sequence"]
    assert info["gameID"] == "4" and info["name"] == folder.name
    tracks = {
        int(k.split("_")[-1]): [None] * int(info["seqLength"])
        for k, v in info.items()
        if k.startswith("trackletid_") and v.split(";")[0].strip() == "ball"
    }
    with (folder / "gt.txt").open() as f:
        for r in csv.reader(f):
            j, k = map(int, r[:2])
            if k in tracks:
                x, y, w, h = map(float, r[2:6])
                tracks[k][j - 1] = [
                    (x + w / 2) * 1280 / int(info["imwidth"]),
                    (y + h / 2) * 720 / int(info["imheight"]),
                ]
    return float(info["frameRate"]), tracks


def score(model):
    errors = {ms: {v: [] for v in VARIANTS} for ms in HORIZONS}
    for i in DEV:
        fps, tracks = load(i)
        for track in tracks.values():
            m = Predictor(fps, model=model)
            forecasts = [m.update(point) for point in track]
            for h, ms in enumerate(HORIZONS):
                step = ms * fps / 1000
                lo, hi = math.floor(step), math.ceil(step)
                for j in range(len(track) - hi):
                    if (
                        track[j] is None
                        or track[j + lo] is None
                        or track[j + hi] is None
                    ):
                        continue
                    endpoint = np.array(track[j + lo]) * (1 - step + lo) + np.array(
                        track[j + hi]
                    ) * (step - lo)
                    for v in VARIANTS:
                        err = (
                            math.dist(forecasts[j]["variants"][v][h], endpoint)
                            if forecasts[j]
                            else np.inf
                        )
                        errors[ms][v].append(err)
    stats = {}
    for ms, group in errors.items():
        stats[ms] = {}
        for v, values in group.items():
            z = np.array(values)
            valid = z[np.isfinite(z)]
            stats[ms][v] = dict(
                n=len(z),
                missing=len(z) - len(valid),
                hits=int((z <= RADIUS).sum()),
                median_predicted_px=float(np.median(valid)),
                mean_predicted_px=float(np.mean(valid)),
            )
    return stats


def report():
    blob = (ROOT / "model.json").read_bytes()
    stats = score(json.loads(blob))
    result = dict(
        model=hashlib.sha256(blob).hexdigest(),
        clips=list(DEV),
        description="Game 4 development only. Uses exact labeled ball history, no players or camera. Linear interpolation at subframe endpoints. Missing forecasts count as misses. Distances only on emitted forecasts.",
        radius=RADIUS,
        stats=stats,
    )
    (ROOT / "dev.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("ms n misses", *VARIANTS)
    for ms, group in stats.items():
        print(
            ms,
            group["real"]["n"],
            group["real"]["missing"],
            *[g["hits"] for g in group.values()],
        )
        print("medians", *[round(g["median_predicted_px"], 1) for g in group.values()])


if __name__ == "__main__":
    report()
