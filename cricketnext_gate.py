"""Visual routing for the frozen cricket specialist. Inputs are BGR pixels only."""

import hashlib
import json
from collections import Counter
from functools import lru_cache

import cv2 as cv
import joblib
import numpy as np

from cricketnext_data import ROOT, paths, plan
from sprint_data import D, sequence
from sprint_route import descriptor

MODEL = ROOT / "gate.joblib"
SOURCES = ROOT / "gate_train.json"
CUTOFF = 0.5


def examples():
    for r in plan():
        if r["split"] == "train":
            yield paths(r)[0], "cricket"
    for i in range(60, 75):
        game = ROOT.parent / "ballhd" / f"SNMOT-{i:03d}"
        if "gameID=4\n" not in (game / "gameinfo.ini").read_text():
            raise ValueError("game ID")
        for p in sorted(game.glob("*.jpg"))[::5]:
            yield p, "football"
    for sport in ("basket", "tennis"):
        for p in sorted(D.glob(f"train-{sport}-*.npz")):
            yield p, sport


def features(im):
    # Standardize geometry and suppress broadcast overlays along outer edges.
    h, w = im.shape[:2]
    roi = im[h // 16 : h - h // 8, w // 16 : w - w // 16]
    image = cv.resize(roi, (160, 90), interpolation=cv.INTER_LINEAR)
    small = cv.GaussianBlur(image, (3, 3), 0.65)
    color = cv.resize(small, (6, 4), interpolation=cv.INTER_AREA)
    return np.r_[descriptor(small), color.ravel()].astype(np.float32)


def train():
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cv.setNumThreads(1)
    rng = np.random.default_rng(3209)
    data = []
    categories = []
    manifest = {}
    for path, category in examples():
        manifest[str(path.resolve().relative_to(ROOT.parents[1]))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        seq = sequence(path)[0] if path.suffix == ".npz" else [cv.imread(str(path))]
        for frame in seq:
            if path.suffix == ".npz":
                frame = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
            data.append(features(frame))
            categories.append(category)
            # Apply the same nuisance transform distribution to every source.
            h = int(rng.integers(110, 300))
            varied = cv.resize(
                frame,
                (round(h * rng.uniform(1.1, 1.9)), h),
                interpolation=cv.INTER_LINEAR,
            )
            varied = cv.convertScaleAbs(
                cv.flip(varied, 1),
                alpha=rng.uniform(0.75, 1.15),
                beta=rng.uniform(-15, 15),
            )
            data.append(features(varied))
            categories.append(category)
    hist = Counter(categories)
    X = np.stack(data)
    y = np.array(categories) == "cricket"
    weights = np.array(
        [
            (0.5 if cat == "cricket" else 0.5 / 3) * len(y) / hist[cat]
            for cat in categories
        ]
    )
    # Account for repeated augmented samples in class weighting.
    trees = ExtraTreesClassifier(
        n_estimators=120, max_depth=16, min_samples_leaf=2, random_state=121
    )
    logit = make_pipeline(
        StandardScaler(), LogisticRegression(alpha=40.0, max_iter=600)
    )
    trees.fit(X, y, sample_weight=weights)
    logit.fit(X, y, logisticregression__sample_weight=weights)
    joblib.dump((trees, logit), MODEL)
    counts = {k: v // 2 for k, v in hist.items()}
    SOURCES.write_text(
        json.dumps(
            {"n_frames": counts, "hashes": manifest, "threshold": CUTOFF}, indent=1
        )
    )
    print(counts, flush=True)


@lru_cache
def models():
    return joblib.load(MODEL)


def cricket_score(frame):
    x = features(frame)[None]
    return float(np.mean([m.predict_proba(x)[0, 1] for m in models()]))


if __name__ == "__main__":
    train()
