"""Train-only replay of available image windows with true past coordinates.
Optical flow runs only on training frames. Endpoints use labeled ball IDs.
"""

import json
from collections import defaultdict

import numpy as np

from motionfinal import HORIZONS, ROOT, VARIANTS, WEIGHTS, Predictor
from motionfinal_fit import digest, summarize, training_arrays
from motionfinal_geometry import CAMERA
from motionhd import Predictor as Previous


def replay():
    folds = json.loads((ROOT / "fold_models.json").read_text())
    cv = json.loads((ROOT / "cv.json").read_text())
    errors = defaultdict(list)
    n = defaultdict(int)
    available = 0
    with np.load(CAMERA) as z:
        for i, track, boxes, _ in training_arrays():
            shifts = z[f"camera{i}"]
            indices = np.flatnonzero(np.isfinite(shifts).all(1))
            ids = sorted(set(indices) | set(indices - 1))
            model = folds[(i - 60) // 3]
            prev = -2
            for j in ids:
                if prev + 1 != j:
                    old = Previous(model=model)
                    new = Predictor(
                        model={
                            **model,
                            "oof_radius": cv["radius"]["context"],
                            "adjust_physics": True,
                        }
                    )
                prev = j
                frame = boxes[j]
                players = [
                    {"id": k, "x": x, "y": y, "w": w, "h": h}
                    for k, (x, y, w, h) in enumerate(frame)
                    if np.isfinite(x)
                ]
                point = track[j] if np.isfinite(track[j]).all() else None
                shift = np.nan_to_num(shifts[j], nan=0.0)
                estimates = [
                    p.update(point, players=players, shift=shift) for p in (old, new)
                ]
                assert (estimates[0] is None) == (estimates[1] is None)
                if point is None:
                    continue
                available += 1
                for hi, h in enumerate(HORIZONS):
                    step = h * 25 / 1000
                    a = int(np.floor(step))
                    b = int(np.ceil(step))
                    if j + b >= len(track):
                        continue
                    truth = track[j + a] + (step - a) * (track[j + b] - track[j + a])
                    if not np.isfinite(truth).all():
                        continue
                    n[h] += 1
                    if estimates[0] is None:
                        continue
                    for label, pred in zip(
                        ("prior", "context"), estimates, strict=True
                    ):
                        for v in VARIANTS:
                            errors[h, v, label].append(
                                float(np.linalg.norm(pred["variants"][v][hi] - truth))
                            )
    stats = {}
    for h in HORIZONS:
        stats[h] = {
            v: {
                k: {**summarize(np.asarray(errors[h, v, k])), "eligible": n[h]}
                for k in ("prior", "context")
            }
            for v in VARIANTS
        }

    def better(result):
        return (
            result["context"]["mean_px"] < result["prior"]["mean_px"]
            and result["context"]["hits"] >= result["prior"]["hits"]
        )

    use = [
        better(stats[h]["both"]) and better(cv["metrics"][str(h)]["both"])
        for h in HORIZONS
    ]
    physics = all(better(stats[h]["physics"]) for h in HORIZONS)
    candidate = json.loads((ROOT / "candidate.json").read_text())
    for matrix in candidate["context_coef"].values():
        for i, ok in enumerate(use):
            if not ok:
                matrix[i] = np.zeros_like(np.array(matrix[i])).tolist()
    radii = {
        k: [
            cv["radius"]["context" if ok else "prior"][k][i] for i, ok in enumerate(use)
        ]
        for k in ("near", "far")
    }
    candidate.update(adjust_physics=physics, oof_radius=radii, use_context=use)
    WEIGHTS.write_text(json.dumps(candidate, allow_nan=False))
    report = {
        "available": available,
        "metrics": stats,
        "use_context": use,
        "adjust_physics": physics,
        "hashes": {
            p: digest(ROOT / p)
            for p in (
                "model.json",
                "camera.npz",
                "cv.json",
                "fold_models.json",
                "candidate.json",
            )
        },
    }
    (ROOT / "replay.json").write_text(json.dumps(report, indent=1, allow_nan=False))
    for v in VARIANTS:
        print(
            v,
            [
                [round(stats[h][v][k]["mean_px"], 1) for k in ("prior", "context")]
                for h in HORIZONS
            ],
        )
    print("use", use, "physics", physics)


if __name__ == "__main__":
    replay()
