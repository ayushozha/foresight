"""Check near-player movement after generation. Never feed replay frames to the prompt."""

import json

import cv2 as cv
import numpy as np

from detect import boxes
from hd_branches import ACTIONS, OUT


def compare():
    stats = {}
    for k in ["real", *ACTIONS]:
        path = OUT / ("real.mp4" if k == "real" else k + "-matched/output.mp4")
        v = cv.VideoCapture(str(path))
        track = []
        for t in np.arange(0, 3.51, 0.25):
            v.set(1, round(t * v.get(5)))
            ok, im = v.read()
            assert ok
            people = [
                p
                for p in boxes(im)
                if p["kind"] == "person" and p["h"] > im.shape[0] * 0.22
            ]
            near = max(people, key=lambda p: p["h"], default=None)
            track.append(round(near["x"] / im.shape[1] * 100, 2) if near else None)
        v.release()
        stats[k] = track
    valid = [
        j
        for j in range(len(stats["real"]))
        if all(a[j] is not None for a in stats.values())
    ]
    errors = (
        {
            k: round(
                float(np.mean([abs(stats[k][j] - stats["real"][j]) for j in valid])), 2
            )
            for k in ACTIONS
        }
        if valid
        else {}
    )
    out = dict(
        xPercent=stats, common=len(valid), meanErrorPercent=errors, interval=0.25
    )
    print(out)
    (OUT / "comparison.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    compare()
