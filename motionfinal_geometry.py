"""Camera motion and geometry diagnostics on game 4 training images only."""

import configparser
import csv
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from motionhd_data import TRAIN
from sprint_motion import movement

BASE = Path(__file__).resolve().parent
ROOT = BASE / "results/motionfinal"
FOLDER = BASE / "results/ballhd"
CAMERA = ROOT / "camera.npz"


def people(i):
    if i not in TRAIN:
        raise ValueError("not in training partition")
    folder = FOLDER / f"SNMOT-{i:03d}"
    meta = configparser.ConfigParser(interpolation=None)
    paths = [folder / "gameinfo.ini", folder / "seqinfo.ini", folder / "gt.txt"]
    meta.read(paths[:2])
    info = meta["Sequence"]
    if (
        info["gameID"] != "4"
        or info["name"] != folder.name
        or info["frameRate"] != "25"
    ):
        raise ValueError("not training game 4")
    ids = [
        int(k.split("_")[-1])
        for k, v in info.items()
        if k.startswith("trackletid_")
        and v.strip().startswith(("player", "goalkeeper", "referee"))
    ]
    boxes = np.full((int(info["seqLength"]), max(ids) + 1, 4), np.nan)
    with paths[-1].open() as f:
        for line in csv.reader(f):
            t, key = map(int, line[:2])
            if key in ids:
                x, y, w, h = map(float, line[2:6])
                boxes[t - 1, key] = [x + 0.5 * w, y + 0.5 * h, w, h]
    boxes *= np.array([1280 / int(info["imWidth"]), 720 / int(info["imHeight"])] * 2)
    return boxes, paths


def diagnostic():
    cv.setNumThreads(1)
    arrays = {}
    hashes = {}
    apparent = []
    measured = []
    depth = []
    for i in TRAIN:
        boxes, files = people(i)
        folder = files[0].parent
        frames = sorted(folder.glob("*.jpg"))
        for f in files + frames:
            hashes[str(f.relative_to(BASE))] = hashlib.sha256(
                f.read_bytes()
            ).hexdigest()
        shifts = np.full((len(boxes), 2), np.nan)
        previous = None
        num = -2
        for p in frames:
            j = int(p.stem) - 1
            im = cv.resize(cv.imread(str(p)), (512, 288), interpolation=cv.INTER_AREA)
            if j == num + 1:
                shifts[j] = np.array(movement(previous, im)) * 2.5
                delta = boxes[j, :, :2] - boxes[j - 1, :, :2]
                delta = delta[np.isfinite(delta).all(1)]
                if len(delta) >= 4:
                    apparent.append(np.median(delta, axis=0))
                    measured.append(shifts[j])
            num = j
            previous = im
            valid = boxes[j][np.isfinite(boxes[j, :, 0])]
            if len(valid) >= 5:
                a, b = np.percentile(valid[:, 3], [20, 80])
                if a > 0:
                    depth.append(b / a)
        arrays[f"camera{i}"] = shifts
        arrays[f"boxes{i}"] = boxes
        print(i, len(frames), flush=True)
    np.savez_compressed(CAMERA, **arrays)
    d = np.linalg.norm(np.array(apparent) - measured, axis=1)
    report = {
        "comparable_pairs": len(d),
        "median_p90_disagreement_px": np.percentile(d, [50, 90]).tolist(),
        "median_p90_height_ratio": np.percentile(depth, [50, 90]).tolist(),
        "hashes": hashes,
        "data": hashlib.sha256(CAMERA.read_bytes()).hexdigest(),
    }
    (ROOT / "geometry.json").write_text(json.dumps(report, indent=1))
    print(
        len(d), report["median_p90_disagreement_px"], report["median_p90_height_ratio"]
    )


if __name__ == "__main__":
    diagnostic()
