"""Pixel-similarity check for duplicate anchors. Does not certify unseen matches."""

from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from tennisfresh_data import PLAN, ROOT, put, read

BASE = Path("results")


def tiny(image):
    return cv.resize(image, (80, 45), interpolation=cv.INTER_AREA)


def previous():
    for p in sorted((BASE / "sprint/data").glob("*-tennis-*.npz")):
        with np.load(p) as source:
            for i, f in enumerate(source["frames"]):
                yield "sprint", str(p), i, tiny(f)
    for p in sorted((BASE / "livehd").glob("tennis-*/frames.npy")):
        for i, f in enumerate(np.load(p, mmap_mode="r")):
            yield "TrackNet", str(p), i, tiny(f)
    for p in sorted((BASE / "rematch").glob("m*.mp4")):
        cap = cv.VideoCapture(str(p))
        size = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        for i in sorted(
            {0, size // 2, min(size - 1, round(cap.get(cv.CAP_PROP_FPS) * 2))}
        ):
            cap.set(cv.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if ok:
                yield "rematch", str(p), i, tiny(frame)
        cap.release()


def check():
    images = list(previous())
    result = {}
    for row in read(PLAN)["windows"]:
        key = row["key"]
        ref = tiny(cv.imread(str(ROOT / (key + ".jpg"))))
        best = min(
            (
                min(
                    cv.norm(ref, a, cv.NORM_L2), cv.norm(ref, a[:, :, ::-1], cv.NORM_L2)
                )
                / np.sqrt(ref.size),
                source,
                k,
                i,
            )
            for source, k, i, a in images
        )
        result[key] = dict(
            rmse=float(best[0]), source=best[1], path=best[2], frame=best[3]
        )
    counts = Counter(k for k, _, _, _ in images)
    counts["rematch_files"] = len(
        {p for source, p, i, a in images if source == "rematch"}
    )
    print(counts, result)
    put(
        ROOT / "overlap.json",
        dict(
            counts=counts,
            closest=result,
            method="One anchor per test game versus every cached TrackNet and Sprint tennis frame and three timepoints per rematch video, at 80x45 RGB and BGR. Cannot exclude other source or pretraining overlaps.",
        ),
    )


if __name__ == "__main__":
    check()
