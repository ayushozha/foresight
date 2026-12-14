"""Preregistered windows. No scoring labels imported by this file."""

import hashlib
import json
from pathlib import Path

import cv2 as cv

from ball import process
from detect import detect, link, predict

DIR = Path("results/blind")
GROUPS = {
    "Basketball": [120, 121, 125, 133],
    "Tennis": [96, 97, 138, 139],
    "Volleyball": [88, 89, 110, 111],
    "Soccer": [140],
}
ANCHORS = [0.5, 0.75, 1, 1.25, 1.5]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def path(i):
    return Path(f"clips/blind{i}.mp4")


def video(i):
    return cv.VideoCapture(str(path(i)))


def current(items):
    return next((o for o in items if o["kind"] == "ball"), None)


def evaluate(i, sport):
    v = video(i)
    fps = v.get(5)
    indexes = [round(t * fps) for t in ANCHORS]
    gap = max(1, round(0.08 * fps))
    frames = {}
    rows = []
    for j in range(max(indexes) + 1):
        ok, f = v.read()
        if not ok:
            raise ValueError(i)
        if any(k >= j and k - j <= gap * 3 and (k - j) % gap == 0 for k in indexes):
            frames[j] = cv.resize(f, (1280, 720))
        if j not in indexes:
            continue
        prior = None
        new = []
        before = []
        for k in range(j - gap * 3, j + 1, gap):
            f = frames[k]
            prev = before
            before = detect(f, prior)
            for a, b in link(prev, before, gap / fps):
                before[b].update(predict(prev[a], before[b], gap / fps, 0.5))
            new = process(f, prior, new, gap / fps, 0.5)
            prior = f
        rows.append(
            dict(frame=j, t=j / fps, before=current(before), after=current(new))
        )
    return dict(
        id=i,
        sport=sport,
        fps=fps,
        rows=rows,
        source=path(i).with_suffix(".url").read_text(),
        sha=sha(path(i)),
    )


if __name__ == "__main__":
    assert sha(Path("detect.py")) == sha(DIR / "before.py.txt")
    existing = {
        sha(f) for f in Path("clips").glob("*.mp4") if not f.name.startswith("blind")
    }
    inputs = [(i, s) for s, ids in GROUPS.items() for i in ids]
    hashes = {sha(path(i)) for i, s in inputs}
    assert not hashes & existing and len(hashes) == len(inputs)
    results = [evaluate(i, s) for i, s in inputs]
    with (DIR / "sealed.json").open("x") as f:
        json.dump(
            dict(
                files={
                    n: sha(Path(n))
                    for n in ["detect.py", "paired.py", "ball.py", "direct.py"]
                },
                data=results,
            ),
            f,
            indent=2,
        )
