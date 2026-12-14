"""Descriptive duplicate review and paired gains after frozen scoring. No exclusions."""

import json

import cv2 as cv
import numpy as np

from basketflow_data import ROOT, labels, save, sets
from basketflow_fit import COMMIT, FROZEN, report, verify
from hoopsfresh_overlap import fingerprint


def main():
    cv.setNumThreads(1)
    verify(FROZEN)
    verify(COMMIT)
    splits = sets()
    data = json.loads((ROOT / "predictions.json").read_text())
    hashes = {
        k: np.stack([fingerprint(cv.imread(str(ROOT / name))) for name in names])
        for k, names in splits.items()
    }
    hashes["archive"] = np.load(ROOT.parent / "hoopsnext/previous.npy")
    matcher = cv.BFMatcher(cv.NORM_HAMMING)
    results = {}
    for key in ["orlando", "other"]:
        names = splits[key]
        refs = labels(names)
        flags = {}
        for group, old in hashes.items():
            if group == key:
                continue
            d = np.array([m.distance for m in matcher.match(hashes[key], old)])
            flags[group] = {
                "count": len(old),
                "closest": int(d.min()),
                "within_6": int((d <= 6).sum()),
            }
        deltas = []
        for n in names:
            matched = [
                int(report({n: pred[n]["p"]}, refs, data["shapes"]).get("hits", 0))
                for pred in data["models"].values()
            ]
            deltas.append(matched[1] - matched[0])
        results[key] = {
            "duplicate_screen": flags,
            "gains": deltas.count(1),
            "losses": deltas.count(-1),
            "changes": {n: d for n, d in zip(names, deltas, strict=True) if d},
        }
    save(ROOT / "review.json", results)
    print(
        [
            (s, v["duplicate_screen"], v["gains"], v["losses"])
            for s, v in results.items()
        ]
    )


if __name__ == "__main__":
    main()
