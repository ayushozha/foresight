"""Pixel overlap sanity check. Never excludes any frame or changes predictions."""

import json

import cv2 as cv
import numpy as np

from courthd_blind import FOLDER, ROOT
from gsr_predict import bind
from livehd_audit import digest
from sprint_data import D, sequence


def thumb(im):
    return cv.resize(im, (32, 18), interpolation=cv.INTER_AREA).reshape(-1)


def library(plan):
    for group in plan["clips"].values():
        for path in group:
            im = cv.imread(str(ROOT / path), cv.IMREAD_REDUCED_COLOR_4)
            yield path, thumb(im)
    for game in plan["train"] + plan["development"]:
        f = D / f"train-tennis-{game}-1.npz"
        frames = sequence(f)[0]
        for i, im in enumerate(frames):
            yield f"{f.name}/{i}", thumb(im[..., ::-1])


def minimum(x, y):
    # L2 distance after area downsampling in 32 x 18 x 3 BGR.
    a, b = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)
    squared = (a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1)[None] - 2 * (a @ b.T)
    i, j = np.unravel_index(squared.argmin(), squared.shape)
    return int(i), int(j), float(np.sqrt(np.mean((a[i] - b[j]) ** 2)))


def run():
    cv.setNumThreads(1)
    plan = json.loads((ROOT / "plan.json").read_text())
    names, images = zip(*library(plan), strict=True)
    video = {}
    out = {}
    for name in plan["unseen"]:
        cap = cv.VideoCapture(str(ROOT / name))
        x = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            x.append(thumb(frame))
        cap.release()
        video[name] = np.stack(x)
        i, j, rmse = minimum(video[name], images)
        out[name] = dict(frames=len(x), index=i, nearest=names[j], rmse=rmse)
        print(name, len(x), rmse, flush=True)
    pairs = []
    for k, (name, x) in enumerate(video.items()):
        for other in list(video)[:k]:
            i, j, rmse = minimum(x, video[other])
            pairs.append(dict(a=name, b=other, i=i, j=j, rmse=rmse))
    bind(
        FOLDER / "visual_overlap.json",
        dict(
            plan=digest(ROOT / "plan.json"),
            library=len(images),
            videos=out,
            pairs=pairs,
            method="Minimum 32x18 BGR RMSE. Compared with every staged TrackNet training and development image plus Sprint training shards using the same games. JPEG inputs use 1/4 IDCT. Similar venues or unknown pretraining cannot be ruled out.",
        ),
    )


if __name__ == "__main__":
    run()
