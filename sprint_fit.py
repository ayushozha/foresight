"""Joint student, screen coordinates at nominal 24 Hz. Never import test outcomes."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from sprint_data import ROOT, D, sequence

HORIZONS = (1, 3, 6, 12, 24)


def physics(n=250000):
    """Paired nearby 3D initial conditions with drag, floor, and stochastic contact."""
    rng = np.random.default_rng(820)

    def rand(lo, hi):
        return np.repeat(rng.uniform(lo, hi, n // 2), 2)

    pos = np.stack([rand(-3, 3), rand(0.1, 4), rand(5, 32)], axis=1)
    vel = np.stack([rand(-18, 18), rand(-8, 12), rand(-5, 6)], axis=1)
    vel[1::2, 0] += 0.05
    elasticity = rand(0.4, 0.95)
    drag = rand(0.02, 0.3)
    contact = rand(2, 85).astype(int)
    kick = np.stack([rand(-14, 14), rand(-8, 12), rand(-4, 4)], axis=1)
    out = []
    for i in range(max(HORIZONS) + 3):
        out.append(
            np.column_stack(
                [
                    256 + 360 * pos[:, 0] / pos[:, 2],
                    144 + 360 * (1.5 - pos[:, 1]) / pos[:, 2],
                ]
            )
        )
        vel[contact == i] += kick[contact == i]
        vel[:, 1] -= 9.81 / 24
        vel *= 1 - drag[:, None] / 24
        pos += vel / 24
        floor = pos[:, 1] < 0
        pos[floor, 1] *= -1
        vel[floor, 1] *= -elasticity[floor]
    tracks = np.stack(out, axis=1)
    keep = (np.abs(tracks - [256, 144]) < [256, 144]).all((1, 2))
    pairs = tracks.reshape(-1, 2, len(out), 2)[keep.reshape(-1, 2).all(1)]
    # Perturbation sensitivity before sensor noise.
    sensitivity = np.median(np.linalg.norm(pairs[:, 1] - pairs[:, 0], axis=-1), axis=0)
    tracks = tracks[keep]
    tracks[:, :3] += rng.normal(0, 0.65, tracks[:, :3].shape)
    return tracks, sensitivity


def design(history):
    a, b, c = history.transpose(1, 0, 2)
    u = c - b
    v = (c - a) * 0.5
    delta = u - v
    speed = np.minimum(np.linalg.norm(v, axis=1) / 12, 2)
    turn = np.minimum(
        np.linalg.norm(delta, axis=1) / (1 + np.linalg.norm(v, axis=1)), 1
    )
    return np.column_stack(
        [np.ones(len(c)), v, u, v * speed[:, None], v * turn[:, None], speed, turn]
    )


def samples(tracks, h):
    rows = []
    for z in tracks:
        if len(z) < h + 3:
            continue
        x = np.stack([z[: -(h + 2)], z[1 : -(h + 1)], z[2:-h], z[2 + h :]], axis=1)
        rows.append(x[(x >= 0).all((1, 2))])
    return np.concatenate(rows)


def fit():
    tracks, sensitivity = physics()
    real = [sequence(p)[1] for p in sorted(D.glob("train-*.npz"))]
    demo = np.load(ROOT / "demo.npz")["tracks"]
    fast = [
        np.array(d["positions"]) for d in json.loads((ROOT / "fast.json").read_text())
    ]
    cameras = np.load(ROOT / "demo.npz")["cameras"]
    pan_gains = []
    weights = []
    sizes = []
    bands = []
    for h in HORIZONS:
        # Learn the persistence of camera panning from the PAN 2 demo.
        past = cameras[:, 2:-h] - cameras[:, : -(h + 2)]
        future = cameras[:, 2 + h :] - cameras[:, 2:-h]
        pan_gains.append(
            float(np.clip(2 * (future * past).sum() / ((past**2).sum() + 0.01), 0, h))
        )
        groups = [
            samples(real, h),
            samples(fast, h),
            samples(demo, h),
            tracks[:, [0, 1, 2, 2 + h]],
        ]
        sizes.append([len(g) for g in groups])
        assert all(map(len, groups))
        z = np.concatenate(groups)
        X = design(z[:, :3])
        y = z[:, 3] - z[:, 2]
        base = np.concatenate(
            [
                np.full(len(g), w / len(g))
                for g, w in zip(groups, [0.4, 0.2, 0.15, 0.25], strict=True)
            ]
        )
        w = base
        for _ in range(5):
            m = X.T * w
            coef = np.linalg.solve(m @ X + 0.005 * np.eye(X.shape[1]), m @ y)
            err = np.linalg.norm(X @ coef - y, axis=1)
            w = base / np.maximum(1, err / (5 + 2 * h))
        weights.append(coef.tolist())
        bands.append(float(np.quantile(err[: len(groups[0])], 0.9)))
    model = dict(
        steps=HORIZONS,
        camera=pan_gains,
        coef=weights,
        train_counts=sizes,
        sensitivity=sensitivity.tolist(),
        bands=bands,
        inputs=["labeled", "FastPAN2", "PAN2 published demo flow", "3D projected"],
    )
    (ROOT / "joint.json").write_text(json.dumps(model))
    print(sizes, bands)
    files = [
        ROOT / "joint.json",
        ROOT / "ball.joblib",
        ROOT / "fast.json",
        ROOT / "demo.npz",
        *sorted(D.glob("train*.npz")),
        *[
            Path("sprint_" + n + ".py")
            for n in ("data", "fit", "teacher", "ball", "eval", "motion")
        ],
    ]
    (ROOT / "freeze.json").write_text(
        json.dumps(
            {str(p): sha256(p.read_bytes()).hexdigest() for p in files}, indent=2
        )
    )


if __name__ == "__main__":
    fit()
