"""Four-way scene classifier. Uses only the current image and fixed training files."""

import json
from collections import Counter
from functools import lru_cache

import cv2 as cv
import joblib
import numpy as np

from court_training_data import DEV, ROOT, TRAIN
from cricketnext_gate import examples, features
from sprint_data import sequence

MODEL = ROOT / "scene.joblib"
CELLS = (np.arange(80)[:, None] // 16 * 8 + np.arange(128) // 16) * 9


def histogram(gray):
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1)
    mag, theta = cv.cartToPolar(dx, dy, angleInDegrees=True)
    bins = CELLS + np.rint(theta / 20).astype(int) % 9
    counts = np.bincount(bins.ravel(), mag.ravel(), minlength=360).reshape(-1, 9)
    return counts / (np.linalg.norm(counts, axis=1, keepdims=True) + 1)


def describe(frame):
    small = cv.resize(frame, (256, 160), interpolation=cv.INTER_LINEAR)
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    gradient = histogram(cv.resize(gray, (128, 80))).ravel()
    lines = cv.morphologyEx(gray, cv.MORPH_TOPHAT, np.ones((5, 5), np.uint8))
    return np.concatenate(
        (gradient, histogram(cv.resize(lines, (128, 80))).ravel(), features(small))
    )


def records():
    for path, category in examples():
        if path.suffix == ".npz":
            game = int(path.stem.split("-")[2])
            assert category != "tennis" or game in TRAIN + DEV
            dev = game in DEV if category == "tennis" else game == 5
            frames = sequence(path)[0][::3, ..., ::-1].copy()
        else:
            dev = False
            frames = [cv.imread(str(path))]
        yield frames, category, dev
    base = ROOT.parent / "ballnext"
    plan = json.loads((base / "plan.json").read_text())["split"]
    for split in ("train", "dev"):
        for entry in plan[split].values():
            for path in entry["frames"][::2]:
                yield [cv.imread(str(base / path))], "football", split == "dev"


def train():
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cv.setNumThreads(1)
    rng = np.random.default_rng(121)
    x = []
    y = []
    test = []
    truth = []
    for frames, category, dev in records():
        for frame in frames:
            if dev:
                test.append(describe(frame))
                truth.append(category)
                continue
            for j in range(10 if category in ("basket", "tennis") else 2):
                if j:
                    h, w = frame.shape[:2]
                    i = int(h * rng.uniform(0, 0.13))
                    k = int(w * rng.uniform(0, 0.10))
                    roi = cv.resize(frame[i : h - i, k : w - k], (512, 288))
                    hsv = cv.cvtColor(roi, cv.COLOR_BGR2HSV)
                    hsv[:, :, 0] = (
                        hsv[:, :, 0].astype(int) + int(rng.integers(-80, 80))
                    ) % 180
                    im = cv.convertScaleAbs(
                        cv.cvtColor(hsv, cv.COLOR_HSV2BGR),
                        alpha=rng.uniform(0.72, 1.2),
                        beta=rng.uniform(-10, 10),
                    )
                    if j % 2:
                        im = cv.flip(im, 1)
                else:
                    im = frame
                x.append(describe(im))
                y.append(category)
    trees = ExtraTreesClassifier(
        n_estimators=96,
        max_depth=18,
        min_samples_leaf=2,
        random_state=20,
        class_weight="balanced",
    ).fit(x, y)
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=20.0, max_iter=400, class_weight="balanced"),
    ).fit(x, y)
    assert np.array_equal(lr.classes_, trees.classes_)
    joblib.dump((trees, lr), MODEL)
    preds = lr.classes_[(lr.predict_proba(test) + trees.predict_proba(test)).argmax(1)]
    report = dict(
        train=Counter(y),
        dev={
            k: dict(Counter(v for a, v in zip(truth, preds) if a == k))
            for k in sorted(set(truth))
        },
    )
    (ROOT / "scene.json").write_text(json.dumps(report, indent=1))
    print(report)


@lru_cache
def load():
    return joblib.load(MODEL)


def route(image):
    trees, lr = load()
    x = describe(image)[None]
    return str(trees.classes_[(trees.predict_proba(x) + lr.predict_proba(x)).argmax()])


if __name__ == "__main__":
    train()
