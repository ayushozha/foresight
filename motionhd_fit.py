"""Fit one robust regression per horizon for each predeclared teacher mix."""

import hashlib
import json

import numpy as np

from motionhd import HORIZONS, LAGS, ROOT, VARIANTS, design
from motionhd_data import TRAIN

# Fixed, unoptimized source fractions. Each optional teacher adds an equal
# term to the same real training objective. No test split files accessed.
MIXES = {
    "real": {"real": 1.0},
    "fastpan2": {"real": 1.0, "fastpan2": 0.2},
    "pan2": {"real": 1.0, "demo": 0.16, "published": 0.04},
    "both": {"real": 1.0, "fastpan2": 0.2, "demo": 0.16, "published": 0.04},
}


def windows(z, fps, horizon):
    # Interpolate sub-frame times only within the same identity track.
    future = horizon * fps / 1000
    times = np.arange(int(np.ceil(-LAGS[0] * fps)), len(z) - int(np.ceil(future)))
    idx = times[:, None] + np.r_[LAGS * fps, future]
    a = np.floor(idx).astype(int)
    b = np.ceil(idx).astype(int)
    rows = z[a] + (idx - a)[..., None] * (z[b] - z[a])
    return rows[np.isfinite(rows).all((1, 2))]


def fit(rows, mix):
    X = np.concatenate([rows[k][0] for k in mix])
    y = np.concatenate([rows[k][1] for k in mix])
    base = np.concatenate(
        [np.full(len(rows[k][0]), w / len(rows[k][0])) for k, w in mix.items()]
    )
    wt = base
    for _ in range(5):
        q = X.T * wt
        coef = np.linalg.solve(q @ X + np.eye(X.shape[1]) * 0.004, q @ y)
        residual = np.linalg.norm(y - X @ coef, axis=1)
        wt = base / np.maximum(1.0, residual / 0.35)
    return coef


def archive_sha():
    return hashlib.sha256((ROOT / "tracks.npz").read_bytes()).hexdigest()


FOLDS = 5
MAX_TEMPLATE_STEP = 40.0
CANDIDATES = ("original", "identity_guard", "mirror", "mirror_guard")


def guard(points):
    # Jumps larger than ~1/3 of the search radius indicate potential
    # template identity swaps. Never resume without re-identification.
    jumps = np.flatnonzero(
        np.linalg.norm(np.diff(points, axis=0), axis=1) > MAX_TEMPLATE_STEP
    )
    return points[: jumps[0] + 1] if len(jumps) else points


def datasets():
    manifest = json.loads((ROOT / "sources.json").read_text())
    if archive_sha() != manifest["sha256"]["results/motionhd/tracks.npz"]:
        raise ValueError("Training data changed")
    with np.load(ROOT / "tracks.npz") as src:
        data = {
            k: [(e["key"], e["fps"], src[e["key"]]) for e in v]
            for k, v in manifest["tracks"].items()
        }
    if {int(name.split("-")[1]) for name, _, _ in data["real"]} != set(TRAIN):
        raise ValueError("Non-training clip")
    for h in HORIZONS:
        samples = {}
        for kind, group in data.items():
            values = [windows(pts, fps, h) for _, fps, pts in group]
            if kind == "real":
                ids = np.repeat(
                    [int(name.split("-")[1]) for name, _, _ in group],
                    list(map(len, values)),
                )
                folds = (ids - min(TRAIN)) // (len(TRAIN) // FOLDS)
            samples[kind] = np.concatenate(values)
            if kind == "fastpan2":
                samples["guard"] = np.concatenate(
                    [windows(guard(pts), fps, h) for _, fps, pts in group]
                )
        yield h, samples, folds


def features(z, h, mirror=False):
    rng = np.random.default_rng(526 + h)
    noise = rng.normal(size=z[:, :4].shape) * rng.uniform(0, 2, (len(z), 1, 1))
    past = z[:, :4] + noise
    y = (z[:, -1] - past[:, -1]) / (h * 0.4)
    if mirror:
        past = np.concatenate([past, past * [-1, 1]])
        y = np.concatenate([y, y * [-1, 1]])
    return design(past), y


def train():
    cv = json.loads((ROOT / "cv.json").read_text())
    if cv["archive_sha256"] != archive_sha():
        raise ValueError("Repeat training-only cross-validation for the current data")
    augmentation = cv["selection"]
    if augmentation not in CANDIDATES:
        raise ValueError("Unknown augmentation")
    coefs = {k: [] for k in VARIANTS[2:]}
    counts = {}
    for h, groups, _ in datasets():
        guard_group = groups.pop("guard")
        if "guard" in augmentation:
            groups["fastpan2"] = guard_group
        counts[h] = {k: len(z) for k, z in groups.items()}
        rows = {k: features(z, h, "mirror" in augmentation) for k, z in groups.items()}
        for k, mix in MIXES.items():
            coefs[k].append((fit(rows, mix) * h * 0.4).tolist())
        print(h, counts[h], flush=True)
    model = dict(
        horizons=HORIZONS,
        coef=coefs,
        samples=counts,
        mix=MIXES,
        archive_sha256=archive_sha(),
        augmentation=augmentation,
        pan2_source="IFM/PAN2 published assets/video.mp4 feature motion and BennyDaBall/PAN2-NVFP4-ComfyUI published dog catch ball tracks. No match inference.",
        fast_source="Reactor FastPAN2 cached generated clips, template-matched ball proxies.",
        real_source="SNMOT-060 to SNMOT-074, training game 4 only.",
    )
    temp = ROOT / "model.tmp"
    temp.write_text(json.dumps(model, allow_nan=False))
    temp.replace(ROOT / "model.json")


if __name__ == "__main__":
    train()
