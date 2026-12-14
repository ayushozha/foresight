"""Ball-only proposal classifier. No source ID or court coordinates as inputs."""

from functools import lru_cache

import cv2 as cv
import numpy as np

from sprint_data import ROOT, D, sequence


def features(im, previous):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    g = gray.astype(np.float32)
    diff = cv.absdiff(gray, cv.cvtColor(previous, cv.COLOR_BGR2GRAY)).astype(np.float32)
    means = [cv.blur(g, (s, s)) for s in (3, 7, 15, 25)]
    peaks = []
    for f in (g - means[1], means[0] - means[2], means[1] - means[3]):
        hot = np.abs(f) * (1 + np.minimum(diff, 80) / 32)
        y, x = np.where(cv.dilate(hot, np.ones((9, 9), "uint8")) == hot)
        best = np.argsort(-hot[y, x])[:65]
        peaks.extend(zip(x[best], y[best]))
    p = np.unique(np.asarray(peaks), axis=0)
    x, y = p.T
    b, gc, r = im[y, x].astype(float).T
    cols = [b, gc, r, gc - b, r - b, diff[y, x]]
    for m, s in zip(means, (3, 7, 15, 25)):
        cols.extend(
            [
                m[y, x],
                g[y, x] - m[y, x],
                cv.blur(diff, (s, s))[y, x],
                cv.blur(g * g, (s, s))[y, x] - m[y, x] ** 2,
            ]
        )
    for radius in (2, 4, 7, 11):
        dx = np.array([1, 0, -1, 0, 1, 1, -1, -1]) * radius
        dy = np.array([0, 1, 0, -1, 1, -1, 1, -1]) * radius
        ix = (x[:, None] + dx).clip(0, 511)
        iy = (y[:, None] + dy).clip(0, 287)
        for a in (g, diff):
            ring = a[iy, ix]
            cols.extend(
                [
                    ring.std(1),
                    ring.mean(1),
                    ring.min(1),
                    ring.max(1),
                    np.abs(ring[:, :2] - ring[:, 2:4]).mean(1),
                ]
            )
    return p, np.column_stack(cols).astype("float32")


def training():
    import joblib
    from sklearn.ensemble import ExtraTreesClassifier

    xs = []
    ys = []

    def add(im, old, xy):
        p, f = features(im, old)
        d = np.linalg.norm(p - xy, axis=1) if min(xy) >= 0 else np.full(len(p), 1000)
        keep = (d <= 5) | (d > 13)
        xs.append(f[keep])
        ys.append(d[keep] <= 5)

    for path in sorted(D.glob("train-*.npz")):
        frames, labels = sequence(path)
        for i, xy in enumerate(labels):
            add(frames[i], frames[max(i - 1, 0)], xy)
    demo = np.load(ROOT / "demo.npz")["negative"]
    fast = np.load(ROOT / "fast.npz")
    assert len(demo) and len(fast["coords"])
    for im, old in demo:
        add(im, old, [-1, -1])
    for (im, old), xy in zip(fast["pairs"], fast["coords"], strict=True):
        add(im, old, xy)
    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    clf = ExtraTreesClassifier(
        n_estimators=96,
        max_depth=18,
        min_samples_leaf=3,
        class_weight={0: 1, 1: 16},
        random_state=19,
        n_jobs=6,
    )
    clf.fit(X, Y)
    clf.n_jobs = 1
    joblib.dump(clf, ROOT / "ball.joblib")
    print(len(xs), len(Y), Y.sum(), flush=True)
    return dict(frames=len(xs), examples=len(Y), positive=int(Y.sum()))


@lru_cache
def model():
    import joblib

    return joblib.load(ROOT / "ball.joblib")


def find(im, previous, prior=None):
    p, f = features(im, previous)
    prob = model().predict_proba(f)[:, 1]
    score = prob.copy()
    if prior is not None:
        d = np.linalg.norm(p - prior, axis=1)
        score *= 1 + 1.6 * np.exp(-d * d / 1200)
    i = score.argmax()
    return (p[i].astype(float).tolist() if score[i] >= 0.19 else None), float(prob[i])


if __name__ == "__main__":
    training()
