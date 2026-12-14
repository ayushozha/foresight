"""Cross-validation on the training game only. Folds never split a clip.
Compare fixed candidates by mean final displacement error across all
training comparisons (4 students, each at all five horizons), using noisy
history. No development or evaluation files are read.
"""

import json

import numpy as np

from motionhd import ROOT
from motionhd_fit import CANDIDATES, FOLDS, MIXES, archive_sha, datasets, features, fit


def compare():
    scores = {}
    for h, groups, folds in datasets():
        hs = {}
        for mirror in (False, True):
            data = {k: features(v, h, mirror) for k, v in groups.items()}
            for guarded in (False, True):
                name = CANDIDATES[2 * int(mirror) + int(guarded)]
                chosen = {k: data[k] for k in MIXES["both"]}
                if guarded:
                    chosen["fastpan2"] = data["guard"]
                errors = {k: [] for k in MIXES}
                for fold in range(FOLDS):
                    train = folds != fold
                    test = ~train
                    X, y = [a[: len(folds)][test] for a in data["real"]]
                    if mirror:
                        train = np.tile(train, 2)
                    chosen["real"] = tuple(a[train] for a in data["real"])
                    for k, mix in MIXES.items():
                        coefs = fit(chosen, mix)
                        err = np.linalg.norm(X @ coefs - y, axis=1) * (h * 0.4)
                        errors[k].append(err)
                hs[name] = {
                    k: float(np.concatenate(v).mean()) for k, v in errors.items()
                }
        scores[h] = hs
        print(
            h,
            len(groups["guard"]),
            {k: round(np.mean(list(v.values())), 3) for k, v in hs.items()},
            flush=True,
        )
    means = {
        k: float(np.mean([list(z[k].values()) for z in scores.values()]))
        for k in CANDIDATES
    }
    print("Mean pixel error", means)
    (ROOT / "cv.json").write_text(
        json.dumps(
            dict(
                selection=min(means, key=means.get),
                mean_px=means,
                by_horizon=scores,
                archive_sha256=archive_sha(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    compare()
