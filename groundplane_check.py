"""Training-only diagnostics defined in results/groundplane/protocol.md."""

import hashlib
import json
import time

import cv2 as cv
import numpy as np

from groundplane import PitchDetector, fit, landmarks
from groundplane_data import ROOT


def labels():
    paths = sorted((ROOT / "labels").glob("*.txt"))
    assert len(paths) == 255
    world = landmarks()
    rows = []
    frames = 0
    for path in paths:
        data = np.loadtxt(path, ndmin=2)
        for item in data:
            p = item[5:].reshape(32, 3)
            p[:, 2] = (p[:, 2] == 2) & (p[:, :2] >= 0).all(1) & (p[:, :2] <= 1).all(1)
            p[:, :2] *= [1280, 720]
            frames += fit(p) is not None
            for i in np.flatnonzero(p[:, 2]):
                remaining = p.copy()
                remaining[i, 2] = 0
                model = fit(remaining)
                xy = model.project(p[i, :2]) if model else None
                e = float(np.linalg.norm(xy - world[i])) if xy is not None else None
                rows.append({"label": path.name, "index": int(i + 1), "error_m": e})
    errors = np.array([r["error_m"] for r in rows if r["error_m"] is not None])
    (ROOT / "residuals.json").write_text(json.dumps(rows))
    return {
        "records": len(paths),
        "fit_count": frames,
        "visible": len(rows),
        "returned": len(errors),
        "failures": len(rows) - len(errors),
        "le2": int((errors <= 2).sum()),
        "median_m": float(np.median(errors)),
        "p90_m": float(np.percentile(errors, 90)),
        "mean_m": float(errors.mean()),
        "max_m": float(errors.max()),
    }


def game4():
    from motionfinal_geometry import FOLDER, people
    from motionhd_data import TRAIN

    net = PitchDetector(ROOT / "pitch.onnx")
    rows = []
    for n in TRAIN:
        boxes, _ = people(n)
        path = min((FOLDER / f"SNMOT-{n:03}").glob("*.jpg"))
        box = boxes[int(path.stem) - 1]
        objects = [
            {"id": i, "x": float(x), "y": float(y), "h": float(h), "w": float(w)}
            for i, (x, y, w, h) in enumerate(box)
            if np.isfinite(h)
        ]
        bgr = cv.resize(cv.imread(str(path)), (1280, 720))
        tick = time.perf_counter()
        p = net(bgr)
        model = fit(p)
        ms = 1000 * (time.perf_counter() - tick)
        players = model.players(objects) if model else []
        rows.append(
            {
                "clip": n,
                "frame": path.name,
                "ms": ms,
                "landmarks": p.tolist(),
                "boxes": len(objects),
                "players": players,
                "inliers": model.inliers if model else [],
                "fit_rms_m": model.fit_rms_m if model else None,
            }
        )
    (ROOT / "game4.json").write_text(json.dumps(rows, indent=1))
    players = [p for r in rows for p in r["players"]]
    return {
        "frames": len(rows),
        "fit_count": sum(bool(r["inliers"]) for r in rows),
        "boxes": sum(r["boxes"] for r in rows),
        "inside": sum(p["xy_m"] is not None for p in players),
        "supported": sum(p["supported"] for p in players),
        "median_ms": float(np.median([r["ms"] for r in rows])),
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            ROOT / "protocol.md",
            ROOT.parent.parent / "groundplane.py",
            ROOT.parent.parent / "groundplane_check.py",
        ]
    }
    result = {"freeze": hashes, "landmarks": labels(), "game4": game4()}
    (ROOT / "report.json").write_text(json.dumps(result, indent=2))
    print(result)
