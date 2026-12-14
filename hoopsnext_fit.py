"""Use TrackNetBasketball training shards 1–4 to fit a light proposal ranker and 5 to decide whether to keep it."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from hoopsnext import MODEL, ROOT, BasketballDetector, features, proposals
from livehd_audit import digest
from rematch_specialist import hoop
from sprint_data import D, sequence


def fit():
    x = []
    y = []
    proof = {}
    clips = {}
    for i in range(1, 6):
        path = D / f"train-basket-{i}-1.npz"
        proof[str(path)] = digest(path)
        frames, points = sequence(path)
        rows = []
        for im, t in zip(frames[..., ::-1].copy(), points, strict=True):
            c = proposals(im)
            if i < 5:
                x.extend(features(im, c))
                y.extend((np.linalg.norm(c[:, :2] - t, axis=1) < 12.8) & (t[0] >= 0))
            rows.append((im, t, c, hoop(im)))
        clips[i] = rows
    m = LogisticRegression(class_weight="balanced").fit(x, y)
    coef = np.r_[m.coef_[0], m.intercept_]
    reports = {}
    for i, rows in clips.items():
        trained = BasketballDetector(coef)
        untrained = BasketballDetector(np.zeros_like(coef))
        hits = np.zeros(3, dtype=int)
        counts = np.zeros(3, dtype=int)
        visible = 0
        for im, t, c, old in rows:
            visible += int(t[0] >= 0)
            for j, p in enumerate(
                [
                    old[0] if old else None,
                    untrained.choose(im, c, np.zeros(2)),
                    trained.choose(im, c, np.zeros(2)),
                ]
            ):
                if p is not None:
                    counts[j] += 1
                    hits[j] += int(
                        t[0] >= 0 and np.linalg.norm(np.array(p[:2]) - t) <= 12.8
                    )
        reports[i] = {
            "frames": len(rows),
            "visible": visible,
            "hits": hits.tolist(),
            "outputs": counts.tolist(),
        }
    keep = reports[5]["hits"][2] >= reports[5]["hits"][1]
    report = {
        "shards": proof,
        "order": ["legacy", "multiscale", "ranked"],
        "clips": reports,
        "n_proposals": len(y),
        "n_positive": int(sum(y)),
        "weights": (coef if keep else np.zeros_like(coef)).tolist(),
        "ranked": keep,
        "dev": 5,
    }
    ROOT.mkdir(exist_ok=True)
    with MODEL.open("x") as file:
        json.dump(report, file, indent=1)
    print(report)


if __name__ == "__main__":
    fit()
