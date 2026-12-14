"""Offline teacher observations. IFM's demo is a motion prior, never a paired sports run."""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from sprint_data import ROOT


def pan_demo():
    movie = ROOT / "pan2.mp4"
    assert (
        hashlib.sha256(movie.read_bytes()).hexdigest()
        == "538786a8efcf4a71bff8f0cf405b6daae1bba7d16b8753bf922d073c2c0d9cab"
    )
    cap = cv.VideoCapture(str(movie))
    cameras = []
    tracks = []
    negative = []
    # Separate continuous shots, excluding the bowl of round objects, titles and cuts.
    for start in (6, 9, 12, 17, 20, 36, 39, 42, 45, 48, 54, 57, 60, 65, 68, 71, 74):
        cap.set(1, start * 60)
        old = None
        past = None
        segments = []
        for i in range(37):
            j = round(i * 60 / 24)
            if i:
                for _ in range(j - round((i - 1) * 60 / 24) - 1):
                    cap.grab()
            ok, f = cap.read()
            assert ok
            im = cv.resize(f, (512, 288), interpolation=cv.INTER_AREA)
            g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            if past is None:
                p = cv.goodFeaturesToTrack(g, 120, 0.01, 12)
                valid = np.ones(len(p), bool)
            else:
                q, a, _ = cv.calcOpticalFlowPyrLK(past, g, p, None)
                back, b, _ = cv.calcOpticalFlowPyrLK(g, past, q, None)
                valid &= (
                    (a.ravel() > 0)
                    & (b.ravel() > 0)
                    & (np.linalg.norm((back - p)[:, 0], axis=1) < 1)
                )
                p = q
            if i in (4, 18, 32):
                negative.append((im, old))
            segments.append(p[:, 0].copy())
            past = g
            old = im
        block = np.array(segments).transpose(1, 0, 2)
        if valid.sum() < 4:
            continue
        camera = np.median(block[valid] - block[valid, :1], axis=0)
        cameras.append(camera)
        moving = valid & (np.ptp(block, axis=1).max(1) > 5)
        tracks.extend(block[moving] - camera)
    np.savez_compressed(
        ROOT / "demo.npz", tracks=tracks, negative=negative, cameras=cameras
    )
    print("PAN2 demo moving patches", len(tracks), flush=True)


def fast():
    positive = []
    tracks = []
    for folder in sorted(Path("results/horizon").glob("*")):
        if not (folder / "locked.json").exists():
            continue
        seed = json.loads((folder / "seed.json").read_text())
        # Track the initial ball template, excluding low correlation and jumps.
        ref = cv.imread(str(folder / "input.png"))
        x, y = np.rint(seed["center"]).astype(int)
        r = max(4, int(seed["radius"] * 1.35))
        left, t = max(x - r, 0), max(y - r, 0)
        patch = ref[t : y + r, left : x + r]
        cap = cv.VideoCapture(str(folder / "output.mp4"))
        from horizon import normalize

        path = []
        center = np.array([x, y])
        old = None
        for i in range(37):
            ok, f = cap.read()
            if not ok:
                break
            frame = normalize(f)[0]
            a, b = np.maximum(center - 85, 0)
            area = frame[b : center[1] + 85, a : center[0] + 85]
            _, conf, _, loc = cv.minMaxLoc(
                cv.matchTemplate(area, patch, cv.TM_CCOEFF_NORMED)
            )
            if conf < 0.6:
                break
            center = np.array(loc) + [a + x - left, b + y - t]
            point = center * 512 / 960
            path.append(point)
            im = cv.resize(frame, (512, 288), interpolation=cv.INTER_AREA)
            if old is not None and i % 2 == 1:
                positive.append((im, old, point))
            old = im
        tracks.append(
            dict(
                name=folder.name,
                positions=np.array(path).tolist(),
                v=(np.array(seed["velocity"]) * 512 / 960).tolist(),
            )
        )
    (ROOT / "fast.json").write_text(json.dumps(tracks))
    np.savez_compressed(
        ROOT / "fast.npz",
        pairs=[x[:2] for x in positive],
        coords=[x[2] for x in positive],
    )
    print(
        "FastPAN2 tracks",
        [(x["name"], len(x["positions"])) for x in tracks],
        flush=True,
    )


if __name__ == "__main__":
    pan_demo()
    fast()
