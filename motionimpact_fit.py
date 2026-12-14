"""Cross-fitted moving contact and curved flight residuals on the five original folds."""

import json

import numpy as np
from scipy.optimize import nnls

from motionfinal import ROOT as PRIOR
from motionfinal import WEIGHTS as PARENT
from motionfinal import Predictor as Baseline
from motionfinal_fit import digest, summarize, training_arrays
from motionfinal_geometry import CAMERA
from motionhd import TIMES
from motionhd_fit import FOLDS, archive_sha
from motionimpact import (
    BRANCHES,
    HORIZONS,
    ROOT,
    VARIANTS,
    WEIGHTS,
    alternatives,
    corrections,
)


def fit(x, y, h):
    # One nonnegative coefficient per vector branch, shared between axes.
    # Bound total influence so that at least 40% of each parent student remains.
    unit = 400 * h
    a = x.transpose(0, 2, 1).reshape(-1, len(BRANCHES)) / unit
    b = y.ravel() / unit
    ridge = np.sqrt(0.004 * len(y)) * np.eye(len(BRANCHES))
    importance = np.ones(len(y))
    for _ in range(5):
        scale = np.sqrt(np.repeat(importance, 2))
        w = nnls(
            np.vstack((a * scale[:, None], ridge)),
            np.r_[b * scale, np.zeros(len(BRANCHES))],
        )[0]
        w /= max(1.0, w.sum() / 0.6)
        error = np.linalg.norm((a @ w - b).reshape(-1, 2), axis=1)
        importance = 1 / np.maximum(1.0, error / 0.35)
    return w


def observations(tracks):
    with np.load(CAMERA) as z:
        for i, track, boxes, _ in tracks:
            shift = z[f"camera{i}"]
            indices = np.flatnonzero(np.isfinite(shift).all(1))
            prev = -2
            for j in sorted(set(indices) | set(indices - 1)):
                player = [
                    dict(id=k, x=x, y=y, w=w, h=h)
                    for k, (x, y, w, h) in enumerate(boxes[j])
                    if np.isfinite(x)
                ]
                point = track[j] if np.isfinite(track[j]).all() else None
                target = np.full((len(TIMES), 2), np.nan)
                if point is not None:
                    for ix, t in enumerate(TIMES * 25):
                        a, b = int(np.floor(t)), int(np.ceil(t))
                        if j + b < len(track):
                            target[ix] = track[j + a] + (t - a) * (
                                track[j + b] - track[j + a]
                            )
                yield (
                    (i - 60) // 3,
                    j != prev + 1,
                    point,
                    player,
                    np.nan_to_num(shift[j]),
                    target,
                )
                prev = j


def replay(records, model):
    for _, reset, p, players, shift, _ in records:
        if reset:
            predictor = Baseline(model=model)
        row = predictor.update(p, players, shift)
        if row is not None:
            yield (
                np.asarray([row["variants"][v] for v in VARIANTS]),
                alternatives(
                    p, row, predictor.people, predictor.camera_v, predictor.scale
                )
                if predictor.people
                else (
                    np.zeros((len(BRANCHES), len(TIMES), 2)),
                    np.zeros(len(BRANCHES)),
                ),
            )
        else:
            yield None


def collect(records, model):
    kept = []
    base = []
    data = []
    support = []
    for i, out in enumerate(replay(records, model)):
        if out is None:
            continue
        pred, (paths, gates) = out
        kept.append(i)
        base.append(pred)
        support.append(gates[1])
        data.append([corrections(row, paths, gates, 1.0) for row in pred[2:]])
    return np.asarray(kept), np.stack(base), np.stack(data), np.array(support)


def apply(base, data, truth, learn):
    pred = base.copy()
    coefs = {}
    for j, v in enumerate(VARIANTS[2:]):
        coefs[v] = []
        for hi, t in enumerate(TIMES):
            x = data[:, j, hi]
            y = truth[:, hi] - base[:, j + 2, hi]
            train = learn & np.isfinite(y).all(1)
            w = fit(x[train], y[train], t)
            pred[:, j + 2, hi] += np.einsum("b,nbd->nd", w, x)
            coefs[v].append(w.tolist())
    return pred, coefs


def run():
    parent = json.loads(PARENT.read_text())
    if archive_sha() != parent["archive_sha256"]:
        raise ValueError("Track archive changed")
    folds_path = PRIOR / "fold_models.json"
    folds = json.loads(folds_path.read_text())
    proof = json.loads((PRIOR / "replay.json").read_text())["hashes"]
    for p in (folds_path, CAMERA, PARENT):
        if proof[p.name] != digest(p):
            raise ValueError("Parent freeze mismatch")
    records = list(observations(training_arrays()))
    group = np.array([r[0] for r in records])
    targets = np.array([r[-1] for r in records])
    assert len(folds) == FOLDS and set(group) == set(range(FOLDS))
    indices, base, features, risk = collect(records, parent)
    truth = targets[indices]
    _, weights = apply(base, features, truth, np.ones(len(indices), bool))
    cv_base = np.full_like(base, np.nan)
    cv_pred = cv_base.copy()
    cv_group = group[indices]
    for k, fold in enumerate(folds):
        for matrix in fold["context_coef"].values():
            for hi, use in enumerate(parent["use_context"]):
                if not use:
                    matrix[hi] = np.zeros_like(matrix[hi]).tolist()
        idx, old, x, _ = collect(records, {**parent, **fold})
        assert np.array_equal(indices, idx)
        mask = cv_group == k
        pred, _ = apply(old, x, truth, ~mask)
        cv_base[mask] = old[mask]
        cv_pred[mask] = pred[mask]
        print("completed fold", k, flush=True)
    assert np.isfinite(cv_base).all() and np.isfinite(cv_pred).all()
    metrics = {}
    used = []
    radii = {"near": [], "far": []}
    for h, ms in enumerate(HORIZONS):
        metrics[ms] = {}
        valid = np.isfinite(truth[:, h]).all(1)
        eligible = np.isfinite(targets[:, h]).all(1)
        for j, v in enumerate(VARIANTS):
            values = {}
            for tag, estimate in [("baseline", cv_base), ("candidate", cv_pred)]:
                error = np.linalg.norm(estimate[:, j, h] - truth[:, h], axis=1)
                values[tag] = dict(
                    **summarize(error[valid]),
                    eligible=int(eligible.sum()),
                    by_fold=[
                        dict(
                            **summarize(error[valid & (cv_group == k)]),
                            eligible=int((eligible & (group == k)).sum()),
                        )
                        for k in range(FOLDS)
                    ],
                )
            metrics[ms][v] = values
        b, c = metrics[ms]["both"].values()
        use = c["mean_px"] < b["mean_px"] and c["hits"] >= b["hits"]
        used.append(use)
        if not use:
            for v in weights:
                weights[v][h] = np.zeros(len(BRANCHES)).tolist()
        err = np.linalg.norm(
            (cv_pred if use else cv_base)[:, -1, h] - truth[:, h], axis=1
        )
        for label, sub in [("near", risk > 0.4), ("far", risk <= 0.4)]:
            radii[label].append(float(np.quantile(err[valid & sub], 0.8)))
        print(ms, b["mean_px"], c["mean_px"], b["hits"], c["hits"], use)
    model = dict(
        **parent,
        impact=dict(weights=weights, branches=BRANCHES, radii=radii, selected=used),
    )
    WEIGHTS.write_text(json.dumps(model, allow_nan=False))
    report = dict(
        metrics=metrics,
        selected=used,
        files={
            str(p.name): digest(p)
            for p in (PARENT, folds_path, CAMERA, ROOT / "plan.md")
        },
        model_sha=digest(WEIGHTS),
    )
    (ROOT / "cv.json").write_text(json.dumps(report, indent=1, allow_nan=False))


if __name__ == "__main__":
    run()
