"""Freeze one alternative model on development before opening either external corpus."""

import json
import sys
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from basketflow import Detector
from basketflow_data import ROOT, digest, labels, save, sets
from basketflow_fit import COMMIT, FROZEN, dist, load, report, verify
from basketflow_patch import PATCH, PatchDetector, describe, encode, pick, probability
from hoopsfast import AcceleratedBasketballDetector

LOCK = ROOT / "final_freeze.json"


def train():
    from sklearn.ensemble import GradientBoostingClassifier

    verify(FROZEN)
    assert not (ROOT / "nba/valid").exists() and not (ROOT / "other").exists()
    names = sets()["train"] + sets()["dev"]
    data = load(names)
    truth = labels(names)
    attrs = {
        n: describe(cv.imread(str(ROOT / n)), r["rows"], r["attrs"])
        for n, r in data.items()
    }
    X = np.vstack([attrs[n] for n in sets()["train"]])
    y = np.array(
        [
            int(any(dist(data[n]["shape"], row[:2], g) <= 32 for g in truth[n]))
            for n in sets()["train"]
            for row in data[n]["rows"]
        ]
    )
    classifier = GradientBoostingClassifier(
        n_estimators=64,
        max_depth=3,
        min_samples_leaf=15,
        learning_rate=0.08,
        random_state=42,
    )
    classifier.fit(X, y)
    patch = encode(classifier, X)
    np.testing.assert_allclose(
        probability(patch, X), classifier.predict_proba(X)[:, 1], atol=1e-6
    )
    pred = {n: pick(data[n]["rows"], attrs[n], patch) for n in sets()["dev"]}
    r = report(pred, truth, data)
    old = json.loads((ROOT / "dev.json").read_text())
    winner = "patch" if r["hits"] > old["dev"][old["winner"]]["hits"] else "candidate"
    print("development", r, winner, flush=True)
    save(PATCH, patch)
    save(
        ROOT / "patch_dev.json",
        {
            "dev": r,
            "winner": winner,
            "train_positives": int(y.sum()),
            "train_total": len(y),
        },
    )
    save(
        LOCK,
        {
            str(p): digest(p)
            for p in [
                FROZEN,
                ROOT / "patch_dev.json",
                PATCH,
                Path("basketflow_patch.py"),
                Path(__file__),
            ]
        },
    )


def evaluate():
    verify(FROZEN)
    verify(LOCK)
    names = sets()["orlando"] + sets()["other"]
    history = set(json.loads((ROOT / "dev.json").read_text())["dev_images"].values())
    hashes = {str(ROOT / n): digest(ROOT / n) for n in names}
    assert not set(hashes.values()) & history
    assert len(set(hashes.values())) == len(names)
    models = {
        "baseline": AcceleratedBasketballDetector(),
        "candidate": Detector(),
        "patch": PatchDetector(),
    }
    pred = {k: {} for k in models}
    shapes = {}
    for i, name in enumerate(names):
        image = cv.imread(str(ROOT / name))
        shapes[name] = {"shape": image.shape[:2]}
        order = list(models)
        k = i % len(order)
        for key in order[k:] + order[:k]:
            detector = models[key]
            detector.reset()
            tic = perf_counter()
            p = detector.update(image)
            pred[key][name] = {"p": p, "ms": 1000 * (perf_counter() - tic)}
    path = ROOT / "predictions.json"
    save(path, {"models": pred, "shapes": shapes})
    verify(FROZEN)
    verify(LOCK)
    save(COMMIT, {**hashes, str(LOCK): digest(LOCK), str(path): digest(path)})


if __name__ == "__main__":
    cv.setNumThreads(1)
    if sys.argv[1] == "fit":
        train()
    elif sys.argv[1] == "eval":
        evaluate()
