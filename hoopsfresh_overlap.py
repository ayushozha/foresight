"""Compare every new frame with local basketball and prior rematch videos."""

from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from hoopsfresh_data import COUNT, ROOT, SPLIT
from livehd_audit import save


def fingerprint(im):
    small = cv.resize(im, (32, 32), interpolation=cv.INTER_AREA)
    low = cv.dct(cv.cvtColor(small, cv.COLOR_BGR2GRAY).astype(np.float32))[:8, :8]
    return np.packbits(low > np.median(low))


def previous():
    results = Path("results")
    for p in sorted(results.glob("sprint/*/*basket*.npz")):
        for i, im in enumerate(np.load(p)["frames"]):
            yield p, i, cv.cvtColor(im, cv.COLOR_RGB2BGR)
    for p in sorted(results.glob("livehd/basket-*/frames.npy")):
        for i, im in enumerate(np.load(p, mmap_mode="r")):
            yield p, i, im
    for p in sorted(results.glob("rematch/*.mp4")):
        v = cv.VideoCapture(str(p))
        i = 0
        while True:
            ok, im = v.read()
            if not ok:
                break
            yield p, i, im
            i += 1
        v.release()
        assert i > 0, p


def review():
    counts = Counter()
    hashes = []
    labels = []
    for p, i, im in previous():
        counts[str(p)] += 1
        hashes.append(fingerprint(im))
        labels.append((str(p), i))
    prior = np.stack(hashes)
    new = np.stack(
        [
            fingerprint(cv.imread(str(ROOT / f"basketball-{s}/img/{i:08d}.jpg")))
            for s in SPLIT
            for i in range(1, COUNT + 1)
        ]
    )
    matches = cv.BFMatcher(cv.NORM_HAMMING).match(new, prior)
    assert len(matches) == len(new)
    closest = min(matches, key=lambda x: x.distance)
    between = {}
    for i, s in enumerate(SPLIT):
        a = new[i * COUNT : (i + 1) * COUNT]
        b = np.delete(new, np.s_[i * COUNT : (i + 1) * COUNT], axis=0)
        between[s] = min(x.distance for x in cv.BFMatcher(cv.NORM_HAMMING).match(a, b))
    save(
        ROOT / "overlap.json",
        {
            "previous": counts,
            "total_previous": len(prior),
            "total_new": len(new),
            "distance": "64-bit DCT median pHash Hamming, all frames. <= 6 flags near-duplicates. This cannot exclude different excerpts of the same production or third party pretraining overlap.",
            "closest": closest.distance,
            "nearest_old": labels[closest.trainIdx],
            "nearest_new_index": closest.queryIdx,
            "flags": sum(m.distance <= 6 for m in matches),
            "between_new_sequences": between,
        },
    )
    print(len(prior), closest.distance, between)


if __name__ == "__main__":
    review()
