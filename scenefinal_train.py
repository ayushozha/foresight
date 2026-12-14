"""Fit on train images only. Dev records are used solely for diagnostics."""

import hashlib
import json
import time
from collections import Counter

import cv2 as cv
import numpy as np
from sklearn.linear_model import LogisticRegression

from court_gate import records
from cricketnext_data import paths, plan
from scenefinal import ROOT, encode, predict
from scenefinal_data import images


def sources():
    for frames, label, dev in records():
        for frame in frames:
            yield frame, label, dev, "local"
    for row in plan():
        if row["split"] == "dev":
            yield cv.imread(str(paths(row)[0])), "cricket", True, "local"
    for data, label, dev in images():
        yield (
            cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR),
            label,
            dev,
            "sports100",
        )


def augment(frame, rng):
    h, w = frame.shape[:2]
    a, b, c, d = rng.uniform(0, 0.17, 4)
    crop = frame[int(h * a) : int(h * (1 - b)), int(w * c) : int(w * (1 - d))]
    image = cv.resize(crop, (320, 256))
    if rng.random() < 0.5:
        image = cv.flip(image, 1)
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + rng.integers(-75, 76)) % 180
    return cv.convertScaleAbs(
        cv.cvtColor(hsv, cv.COLOR_HSV2BGR),
        alpha=rng.uniform(0.65, 1.25),
        beta=rng.uniform(-15, 15),
    )


def train():
    cv.setNumThreads(1)
    rng = np.random.default_rng(391)
    x, y, groups = [], [], []
    dev = []
    proofs = []
    counts = Counter()
    for image, label, valid, source in sources():
        signature = hashlib.sha256(image).hexdigest()
        proofs.append((source, label, valid, signature))
        if valid:
            dev.append((image, label, source))
            continue
        group = (label, source)
        counts[group] += 1
        extra = (
            9
            if source == "local" and label in {"basket", "tennis"}
            else int(source == "sports100")
        )
        for i in range(1 + extra):
            x.append(encode(image if not i else augment(image, rng)))
            y.append(label)
            groups.append(group)
    if {h for _, _, v, h in proofs if v} & {h for _, _, v, h in proofs if not v}:
        raise ValueError("Train/dev overlap")
    (ROOT / "manifest.json").write_text(json.dumps(proofs))
    # Equal sport weight, then equal source weight within each sport.
    freq = Counter(groups)
    n = Counter(k for k, s in freq)
    weight = np.array([len(x) / (len(n) * n[k] * freq[(k, s)]) for k, s in groups])
    model = LogisticRegression(alpha=0.05, max_iter=500, tol=1e-6).fit(
        np.array(x), y, sample_weight=weight
    )
    np.savez(
        ROOT / "head.npz",
        weights=model.coef_.astype("float32"),
        bias=model.intercept_.astype("float32"),
        classes=model.classes_,
    )
    outcomes = []
    for image, label, source in dev:
        t = time.perf_counter()
        row = predict(image)
        outcomes.append(
            dict(ms=1e3 * (time.perf_counter() - t), truth=label, source=source, **row)
        )
    (ROOT / "predictions.json").write_text(json.dumps(outcomes, indent=1))
    stats = {}
    for source in ["local", "sports100"]:
        vals = [r for r in outcomes if r["source"] == source]
        stats[source] = dict(
            correct=sum(r["label"] == r["truth"] for r in vals),
            n=len(vals),
            uncertain=sum(r["uncertain"] for r in vals),
            matrix={k: Counter(r["label"] for r in vals if r["truth"] == k) for k in n},
            median_p95_ms=np.percentile([r["ms"] for r in vals], [50, 95]).tolist(),
        )
    report = dict(
        train={f"{k}-{s}": count for (k, s), count in counts.items()},
        augmented=Counter(y),
        dev=stats,
        sha256={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in ROOT.glob("*")
            if f.suffix in (".onnx", ".npz", ".bytes") or f.name == "manifest.json"
        },
    )
    (ROOT / "report.json").write_text(json.dumps(report, indent=1))
    print(stats)


if __name__ == "__main__":
    train()
