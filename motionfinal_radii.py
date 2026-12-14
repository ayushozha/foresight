"""Training-only empirical error radii for the original motionhd combined predictor."""

import json
import math
from collections import Counter, defaultdict

import numpy as np

from motionfinal_fit import digest, training_arrays
from motionfinal_geometry import CAMERA, ROOT
from motionhd import HORIZONS, Predictor
from motionhd_fit import datasets, features


def quantiles(errors, eligible, reference):
    values = np.asarray(errors)
    assert len(values) == reference["n"] and np.isfinite(values).all()
    assert int((values <= 32).sum()) == reference["hits"]
    np.testing.assert_allclose(values.mean(), reference["mean_px"], atol=1e-7)
    q = np.percentile(values, [50, 80, 95], method="higher")
    return {
        "n": len(values),
        "eligible": eligible,
        "p50": float(q[0]),
        "p80": float(q[1]),
        "p95": float(q[2]),
    }


def replay(models):
    errors = defaultdict(list)
    eligible = Counter()
    with np.load(CAMERA) as frames:
        for i, track, boxes, _ in training_arrays():
            shifts = frames[f"camera{i}"]
            idx = np.flatnonzero(np.isfinite(shifts).all(1))
            prev = -2
            for j in sorted(set(idx) | set(idx - 1)):
                if prev + 1 != j:
                    engine = Predictor(fps=25, model=models[(i - 60) // 3])
                prev = j
                players = [
                    {"id": k, "x": x, "y": y, "w": w, "h": h}
                    for k, (x, y, w, h) in enumerate(boxes[j])
                    if np.isfinite(x)
                ]
                p = track[j] if np.isfinite(track[j]).all() else None
                row = engine.update(
                    p, players=players, shift=np.nan_to_num(shifts[j], nan=0.0)
                )
                if p is None:
                    continue
                for h, ms in enumerate(HORIZONS):
                    step = ms * 25 / 1000
                    a, b = math.floor(step), math.ceil(step)
                    if j + b >= len(track):
                        continue
                    goal = track[j + a] + (step - a) * (track[j + b] - track[j + a])
                    if not np.isfinite(goal).all():
                        continue
                    eligible[ms] += 1
                    if row is not None:
                        errors[ms].append(
                            float(np.linalg.norm(row["variants"]["both"][h] - goal))
                        )
    return errors, eligible


def export():
    cv = json.loads((ROOT / "cv.json").read_text())
    report = json.loads((ROOT / "replay.json").read_text())
    models = json.loads((ROOT / "fold_models.json").read_text())
    errors, n = replay(models)
    observed = {}
    grouped = {}
    for i, (h, groups, folds) in enumerate(datasets()):
        old = report["metrics"][str(h)]["both"]["prior"]
        assert n[h] == old["eligible"]
        observed[str(h)] = quantiles(errors[h], n[h], old)
        x, y = features(groups["real"], h, False)
        predicted = np.empty_like(y)
        for f, model in enumerate(models):
            predicted[folds == f] = x[folds == f] @ np.asarray(model["coef"]["both"][i])
        res = np.linalg.norm(predicted - y * (h * 0.4), axis=1)
        grouped[str(h)] = quantiles(
            res, len(res), cv["metrics"][str(h)]["both"]["prior"]
        )
    data = {
        "source": "SoccerNet SN-Tracking-2023 train.zip, game 4, SNMOT-060 through SNMOT-074. Five held-out folds within the training game.",
        "width": 1280,
        "height": 720,
        "fps": 25,
        "folds": cv["folds"],
        "model": "motionhd.Predictor / both (prior), refit per fold",
        "horizons": observed,
        "grouped": grouped,
        "units": "Euclidean displacement from forecast to labeled center in reference pixels. Horizon keys are milliseconds. Empirical order-statistic percentile using higher interpolation.",
        "limits": "Training-game reference only. Camera replay uses labeled past ball and player centers, optical flow and contiguous training-image windows. Subframe targets are interpolated. Radii are conditional on a forecast being emitted. n counts emitted forecasts. eligible includes missing forecasts. Repeated frames are correlated. These are not coverage guarantees, detector errors or cross-sport probabilities.",
        "grouped_note": "Separate training-game five-fold fit with up to 2 px Gaussian input jitter, 160ms labeled history and all valid training windows.",
        "evidence": {
            f: digest(ROOT / f)
            for f in ("fold_models.json", "cv.json", "replay.json", "geometry.json")
        },
    }
    (ROOT / "radii.json").write_text(json.dumps(data, allow_nan=False, indent=1))
    print(observed)


if __name__ == "__main__":
    export()
