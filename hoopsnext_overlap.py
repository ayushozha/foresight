"""Screen new frames against local prior source frames and other new sequences."""

import time

import cv2 as cv
import numpy as np

from hoopsfresh import SPLIT, imgs
from hoopsfresh_overlap import fingerprint, previous
from hoopsnext_data import COUNT, IDS, ROOT
from livehd_audit import save


def run():
    cache = ROOT / "previous.npy"
    if not cache.exists():
        hashes = [fingerprint(im) for _, _, im in previous()]
        hashes.extend(fingerprint(cv.imread(str(p))) for i in SPLIT for p in imgs(i))
        np.save(cache, hashes)
    old = np.load(cache)
    assert len(old) == 38747 + sum(len(imgs(i)) for i in SPLIT)
    while len(list(ROOT.glob("*/img/*.jpg"))) < COUNT * len(IDS):
        time.sleep(3)
    new = np.stack(
        [
            fingerprint(cv.imread(str(ROOT / f"basketball-{i}/img/{j:08d}.jpg")))
            for i in IDS
            for j in range(1, COUNT + 1)
        ]
    )
    distances = {}
    matcher = cv.BFMatcher(cv.NORM_HAMMING)
    for k, i in enumerate(IDS):
        a = new[k * COUNT : (k + 1) * COUNT]
        b = np.delete(new, np.s_[k * COUNT : (k + 1) * COUNT], axis=0)
        distances[i] = {}
        for name, ref in [("prior", old), ("other", b)]:
            d = np.array([m.distance for m in matcher.match(a, ref)])
            distances[i][name] = {"closest": int(d.min()), "flags": int((d <= 6).sum())}
    save(
        ROOT / "overlap.json", {"prior": len(old), "new": len(new), "clips": distances}
    )
    print(distances)


if __name__ == "__main__":
    run()
