"""Source-separated development, freeze all artifacts before external label retrieval."""

import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from basketflow import MODEL, appearance, extra, score
from basketflow_data import PLAN, ROOT, annotation, digest, labels, save, sets
from hoopsfast import GENERAL, HOOP, AcceleratedBasketballDetector, candidates

FROZEN = ROOT / "freeze.json"
COMMIT = ROOT / "commit.json"


def extract(names):
    (ROOT / "proposals").mkdir(exist_ok=True)
    accel = AcceleratedBasketballDetector()
    assert accel.accelerated
    for idx, name in enumerate(names):
        path = ROOT / "proposals" / (Path(name).name + ".json")
        if path.exists():
            continue
        im = cv.imread(str(ROOT / name))
        tic = perf_counter()
        rows = candidates(im, accel.specialist, accel.general)
        base_ms = 1000 * (perf_counter() - tic)
        n = len(rows)
        started = perf_counter()
        rows = np.vstack((rows, extra(im, accel.specialist)))
        features = np.asarray(appearance(im, rows))
        extra_ms = 1000 * (perf_counter() - started)
        save(
            path,
            {
                "image": digest(ROOT / name),
                "base_ms": base_ms,
                "extra_ms": extra_ms,
                "n": n,
                "rows": rows.tolist(),
                "shape": list(im.shape[:2]),
                "attrs": features.tolist(),
            },
        )
        if idx % 50 == 0:
            print(idx, flush=True)


def load(names):
    return {
        n: json.loads((ROOT / "proposals" / (Path(n).name + ".json")).read_text())
        for n in names
    }


def dist(shape, xy, gt):
    return np.linalg.norm(
        (np.asarray(xy) - np.asarray(gt[:2]))
        * np.array([1280 / shape[1], 720 / shape[0]])
    )


def train(data, truth, tiles):
    x, y = [], []
    for name, item in data.items():
        for i, row in enumerate(item["rows"]):
            if not tiles and i >= item["n"]:
                break
            x.append(item["attrs"][i])
            y.append(
                int(any(dist(item["shape"], row[:2], gt) <= 32 for gt in truth[name]))
            )
    X = np.asarray(x)
    y = np.asarray(y)
    mean = X.mean(0)
    std = np.maximum(X.std(0), 0.1)
    Z = np.column_stack(((X - mean) / std, np.ones(len(X))))

    def loss(w):
        logits = Z @ w
        penalty = w.copy()
        penalty[-1] = 0
        return np.sum(np.logaddexp(0, logits) - y * logits) + penalty @ penalty, Z.T @ (
            expit(logits) - y
        ) + 2 * penalty

    fit = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B")
    assert fit.success
    weights = fit.x[:-1] / std
    return {
        "coef": weights.tolist(),
        "bias": float(fit.x[-1] - mean @ weights),
        "threshold": 0.1,
        "positives": int(sum(y)),
        "proposals": len(y),
    }


def predict(data, model):
    out = {}
    for name, r in data.items():
        count = None if model["tiles"] else r["n"]
        out[name] = score(
            np.asarray(r["rows"][:count]), np.asarray(r["attrs"][:count]), model["fit"]
        )
    return out


def report(pred, truth, data, radius=32):
    c = Counter()
    for name, point in pred.items():
        refs = truth[name]
        c["frames"] += 1
        if not refs:
            c["unlabeled"] += 1
            c["unverified"] += int(point is not None)
            continue
        c["visible"] += 1
        if point is None:
            c["missing"] += 1
        elif min(dist(data[name]["shape"], point[:2], g) for g in refs) <= radius:
            c["hits"] += 1
        else:
            c["wrong"] += 1
    return dict(c)


def fit():
    names = sets()["train"] + sets()["dev"]
    assert len(set(names)) == len(names)
    data = load(names)
    assert all(digest(ROOT / n) == data[n]["image"] for n in names)
    assert len({d["image"] for d in data.values()}) == len(names)
    truth = labels(names)
    t = {k: data[k] for k in sets()["train"]}
    d = {k: data[k] for k in sets()["dev"]}
    configs = {
        "baseline": {"tiles": False, "fit": None},
        "rank": {"tiles": False, "fit": train(t, truth, False)},
        "tiles": {"tiles": True, "fit": None},
        "both": {"tiles": True, "fit": train(t, truth, True)},
    }
    dev = {k: report(predict(d, cfg), truth, d) for k, cfg in configs.items()}
    winner = max(dev, key=lambda k: dev[k].get("hits", 0))
    print(dev, winner, flush=True)
    save(
        ROOT / "dev.json",
        {
            "dev": dev,
            "configs": configs,
            "winner": winner,
            "train_frames": len(t),
            "dev_images": {n: v["image"] for n, v in data.items()},
        },
    )
    save(MODEL, configs[winner])
    paths = [
        MODEL,
        PLAN,
        ROOT / "dev.json",
        ROOT / annotation(names[0]),
        GENERAL,
        HOOP,
        Path("results/hoopsnext/final.json"),
        *[
            Path(n + ".py")
            for n in (
                "basketflow",
                "basketflow_fit",
                "basketflow_data",
                "basketflow_review",
                "hoopsfast",
                "hoopsnext",
            )
        ],
    ]
    save(FROZEN, {str(p): digest(p) for p in paths})


def verify(path):
    for name, sha in json.loads(path.read_text()).items():
        assert digest(name) == sha, name


def evaluate():
    verify(FROZEN)
    names = sets()["orlando"] + sets()["other"]
    history = set(json.loads((ROOT / "dev.json").read_text())["dev_images"].values())
    hashes = {str(ROOT / n): digest(ROOT / n) for n in names}
    assert not set(hashes.values()) & history
    assert len(set(hashes.values())) == len(names)
    models = {"baseline": AcceleratedBasketballDetector()}
    from basketflow import Detector

    models["candidate"] = Detector()
    pred = {k: {} for k in models}
    shapes = {}
    for i, name in enumerate(names):
        image = cv.imread(str(ROOT / name))
        shapes[name] = {"shape": image.shape[:2]}
        for key in list(models)[:: 1 if i % 2 else -1]:
            detector = models[key]
            detector.reset()
            tic = perf_counter()
            p = detector.update(image)
            pred[key][name] = {"p": p, "ms": 1000 * (perf_counter() - tic)}
    path = ROOT / "predictions.json"
    save(path, {"models": pred, "shapes": shapes})
    verify(FROZEN)
    save(COMMIT, {**hashes, str(FROZEN): digest(FROZEN), str(path): digest(path)})


def score_external():
    verify(FROZEN)
    verify(COMMIT)
    logs = json.loads((ROOT / "predictions.json").read_text())
    results = {}
    for split in ["orlando", "other"]:
        names = sets()[split]
        truth = labels(names)
        strict = labels(names, ("ball",))
        for key, preds in logs["models"].items():
            r = report({n: preds[n]["p"] for n in names}, truth, logs["shapes"])
            r["ms_median_p95"] = np.percentile(
                [preds[n]["ms"] for n in names], [50, 95]
            ).tolist()
            r["ball_only_16px"] = report(
                {n: preds[n]["p"] for n in names}, strict, logs["shapes"], radius=16
            )
            results[split + "_" + key] = r
    print(results, flush=True)
    save(ROOT / "report.json", results)


if __name__ == "__main__":
    cv.setNumThreads(1)
    if sys.argv[1] == "extract":
        extract(sets()["train"] + sets()["dev"])
    elif sys.argv[1] == "fit":
        fit()
    elif sys.argv[1] == "eval":
        evaluate()
    elif sys.argv[1] == "score":
        score_external()
