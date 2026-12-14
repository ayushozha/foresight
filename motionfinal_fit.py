"""Compare two designs within the same five pre-existing train-only folds.
No development or holdout file enters the training procedure.
"""

import hashlib
import json

import numpy as np

from motionfinal import HORIZONS, ROOT, context, pressure, support
from motionfinal_geometry import CAMERA
from motionhd import ROOT as PRIOR
from motionhd_fit import FOLDS, MIXES, datasets, features, fit, windows


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def training_arrays():
    info = json.loads((PRIOR / "sources.json").read_text())
    if json.loads((ROOT / "geometry.json").read_text())["data"] != digest(CAMERA):
        raise ValueError("geometry changed")
    with np.load(CAMERA) as z:
        geometry = {k: z[k] for k in z.files}
    out = []
    with np.load(PRIOR / "tracks.npz") as tracks:
        for e in info["tracks"]["real"]:
            i = int(e["key"].split("-")[1])
            if not 60 <= i <= 74 or e["fps"] != 25:
                raise ValueError("training clips only")
            boxes = geometry[f"boxes{i}"]
            shift = geometry[f"camera{i}"]
            # Camera proxy uses observations up to this frame only.
            delta = (boxes[4:, :, :2] - boxes[:-4, :, :2]) / 0.16
            camera = np.zeros((len(boxes), 2))
            for t, v in enumerate(delta, 4):
                live = v[np.isfinite(v).all(1)]
                flow = shift[t - 3 : t + 1]
                ok = np.isfinite(flow).all()
                if len(live) >= 4:
                    actor = np.median(live, axis=0)
                    camera[t] = 0.75 * flow.mean(0) * 25 + 0.25 * actor if ok else actor
                elif ok:
                    camera[t] = flow.mean(0) * 25
            out.append((i, tracks[e["key"]], boxes, camera))
    return out


def scene_features(tracks, h, z):
    # Recover the exact timestamps used by motionhd_fit.windows. Never use the
    # endpoint for context, except to identify whether a target is available.
    rng = np.random.default_rng(526 + h)
    noise = rng.normal(size=z[:, :4].shape) * rng.uniform(0, 2, (len(z), 1, 1))
    x = z[:, :4] + noise
    pieces = []
    risks = []
    start = 0
    for _, pts, actors, camera in tracks:
        timed = np.column_stack([pts, np.arange(len(pts))])
        stamp = windows(timed, 25, h)
        k = stamp[:, 3, 2].astype(int)
        end = start + len(k)
        np.testing.assert_allclose(stamp[:, :, :2], z[start:end])
        past = x[start:end]
        risk = pressure(past, camera[k], actors[k])
        context_rows = context(past, camera[k], risk)
        count = np.isfinite(actors[k, :, 0]).sum(1)
        context_rows[count < 4] = 0.0
        pieces.append(context_rows)
        risks.append(risk)
        start = end
    assert start == len(z)
    extra = np.concatenate(pieces)
    return (
        np.concatenate([extra, extra * np.tile([-1.0, 1.0], extra.shape[1] // 2)]),
        np.concatenate(risks),
        support(x),
    )


def summarize(e):
    return {
        "mean_px": float(np.mean(e)),
        "median_px": float(np.median(e)),
        "n": len(e),
        "hits": int((e <= 32).sum()),
    }


def cross_validate():
    prior = json.loads((PRIOR / "model.json").read_text())
    tracks = training_arrays()
    metrics = {}
    candidate = {k: [] for k in MIXES}
    oof = [
        {
            "coef": {k: [] for k in MIXES},
            "context_coef": {k: [] for k in MIXES},
            "horizons": HORIZONS,
        }
        for _ in range(FOLDS)
    ]
    marginals = {"prior": {"near": [], "far": []}, "context": {"near": [], "far": []}}
    for hi, (h, groups, folds) in enumerate(datasets()):
        groups.pop("guard")
        baseline = {src: features(v, h, True) for src, v in groups.items()}
        extra, risk, reliability = scene_features(tracks, h, groups["real"])
        aware = {
            src: (
                np.column_stack(
                    [x, extra if src == "real" else np.zeros((len(x), extra.shape[1]))]
                ),
                y,
            )
            for src, (x, y) in baseline.items()
        }
        metrics[h] = {}
        for name, mix in MIXES.items():
            metrics[h][name] = {}
            base = np.asarray(prior["coef"][name][hi])
            actual = fit(baseline, mix) * h * 0.4
            np.testing.assert_allclose(base, actual, atol=1e-7)
            coefs = fit(aware, mix) * h * 0.4
            coefs[: len(base)] -= base
            candidate[name].append(coefs.tolist())
            for label, rows in [("prior", baseline), ("context", aware)]:
                residual = np.full(len(folds), np.nan)
                for k in range(FOLDS):
                    training = rows.copy()
                    mask = np.tile(folds != k, 2)
                    training["real"] = tuple(v[mask] for v in rows["real"])
                    w = fit(training, mix) * h * 0.4
                    if label == "prior":
                        oof[k]["coef"][name].append(w.tolist())
                    else:
                        change = w.copy()
                        change[: len(base)] -= np.asarray(oof[k]["coef"][name][hi])
                        oof[k]["context_coef"][name].append(change.tolist())
                    a, b = (v[: len(folds)][folds == k] for v in rows["real"])
                    pred = a @ w
                    if label == "context":
                        prior_pred = a[:, : len(base)] @ np.array(
                            oof[k]["coef"][name][hi]
                        )
                        pred = (
                            prior_pred
                            + (pred - prior_pred) * reliability[folds == k, None]
                        )
                    residual[folds == k] = np.linalg.norm(pred - b * (h * 0.4), axis=1)
                assert np.isfinite(residual).all()
                metrics[h][name][label] = {
                    **summarize(residual),
                    "by_fold": [summarize(residual[folds == k]) for k in range(FOLDS)],
                }
                if name == "both":
                    for subset, mask in [("near", risk > 0.4), ("far", risk <= 0.4)]:
                        marginals[label][subset].append(
                            float(np.quantile(residual[mask], 0.8))
                        )
        print(
            h,
            {label: round(x["mean_px"], 2) for label, x in metrics[h]["both"].items()},
            flush=True,
        )
    report = {
        "selection": "For each horizon, retain the context correction only if both grouped and camera replay joint mean error decrease and hits do not decline. Use the same rule for damped physics in camera replay. Report all candidates.",
        "folds": [[60 + 3 * k + j for j in range(3)] for k in range(FOLDS)],
        "metrics": metrics,
        "radius": marginals,
    }
    (ROOT / "cv.json").write_text(json.dumps(report, allow_nan=False, indent=1))
    (ROOT / "fold_models.json").write_text(json.dumps(oof, allow_nan=False))
    (ROOT / "candidate.json").write_text(
        json.dumps({**prior, "context_coef": candidate}, allow_nan=False)
    )


if __name__ == "__main__":
    cross_validate()
