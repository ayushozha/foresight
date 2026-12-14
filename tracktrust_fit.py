"""Leave each entire development source out, then fit for advisory use only."""

import hashlib
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from tracktrust import KEYS, MODEL, ROOT, warning


def fit(x, y):
    if set(y) != {False, True}:
        raise ValueError("Both successes and misses required")
    return LogisticRegression(alpha=1.0, max_iter=500).fit(x, y)


def blend(x, y, groups):
    """Fit a convex mixture against out-of-fold predictions only."""
    delta = np.full(len(y), np.nan)
    for k in np.unique(groups):
        mask = groups == k
        delta[mask] = fit(x[~mask], y[~mask]).predict_proba(x[mask])[:, 1] - x[mask, 0]
    return float(np.clip(delta @ (y - x[:, 0]) / max(1e-9, delta @ delta), 0, 1))


def stats(x, y, p, prior):
    ok = np.array([warning(f, s)["status"] == "ok" for f, s in zip(x, p, strict=True)])

    def summarize(mask):
        n = int(mask.sum())
        return dict(
            n=n,
            correct=int(y[mask].sum()),
            errors=int((~y[mask]).sum()),
            mean_estimate=float(p[mask].mean()) if n else None,
        )

    return dict(
        n=len(y),
        correct=int(y.sum()),
        review=summarize(~ok),
        no_warning=summarize(ok),
        coverage=float(ok.mean()),
        brier={
            k: float(np.mean((v - y) ** 2))
            for k, v in [("detector", x[:, 0]), ("constant", prior), ("advisory", p)]
        },
        bins=[summarize((np.minimum((p * 5).astype(int), 4) == i)) for i in range(5)],
    )


def validate(x, y, groups):
    out = np.full(len(y), np.nan)
    reference = out.copy()
    detail = {}
    for k in sorted(set(groups)):
        valid = groups == k
        model = fit(x[~valid], y[~valid])
        alpha = blend(x[~valid], y[~valid], groups[~valid])
        out[valid] = x[valid, 0] + alpha * (
            model.predict_proba(x[valid])[:, 1] - x[valid, 0]
        )
        reference[valid] = y[~valid].mean()
        detail[str(k)] = stats(x[valid], y[valid], out[valid], reference[valid])
        detail[str(k)]["blend"] = alpha
    assert np.isfinite(out).all()
    return stats(x, y, out, reference), detail, out


def run():
    source = ROOT / "development.json"
    d = json.loads(source.read_text())
    assert tuple(d["features"]) == KEYS
    rows = d["rows"]
    labeled = [r for r in rows if r["labels"] == 1]
    avail = [r for r in labeled if r["features"] is not None]
    x = np.array([r["features"] for r in avail])
    y = np.array([r["correct"] for r in avail], bool)
    groups = np.array([r["source"] for r in avail])
    summary, detail, out = validate(x, y, groups)
    sport = np.array(
        [
            g.split("-")[1]
            if g.startswith("train-")
            else ("football" if g.startswith("SNMOT-") else "cricket")
            for g in groups
        ]
    )
    transfer, sports, _ = validate(x, y, sport)
    report = dict(
        all_frames=len(rows),
        single_label=len(labeled),
        missing=len(labeled) - len(avail),
        summary=summary,
        leave_sport_out=dict(summary=transfer, sports=sports),
        groups=detail,
    )
    model = fit(x, y)
    data = dict(
        features=KEYS,
        blend=blend(x, y, groups),
        coef=model.coef_[0].tolist(),
        bias=float(model.intercept_[0]),
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    MODEL.write_text(json.dumps(data, allow_nan=False, indent=1))
    (ROOT / "report.json").write_text(json.dumps(report, allow_nan=False, indent=1))
    (ROOT / "fold_predictions.json").write_text(
        json.dumps(out.tolist(), allow_nan=False)
    )
    print(report["summary"])


if __name__ == "__main__":
    run()
