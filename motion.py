"""One shared constant velocity calibration. No sport parameter."""

import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from engine import analyse
from tracking import track


def fit():
    rows = []
    for n in [2, 3, 5, 6, 7, 9, 10, 13, 15, 16, 17, 19, 20, 21]:
        path = Path("clips/%d.mp4" % n)
        r = analyse(path)
        tr = track(path, r)
        if not tr.get("cue"):
            continue
        pts = np.vstack([r["start"], tr["cue"]])
        d = np.diff(pts, axis=0)
        for prev, nxt in zip(d, d[1:]):
            if np.linalg.norm(prev) > 2:
                rows.append((prev, nxt))
    a, b = np.array(rows).transpose(1, 0, 2)
    coef = float((a * b).sum() / (a * a).sum())
    Path("results/weights.json").write_text(json.dumps(dict(gain=coef, pairs=len(a))))
    print(coef, len(a))


def forecast(a, b, k, gain):
    return b + (b - a) * gain * k


def match(prev, cur, last, expected, radius):
    # Match local contrast and shape, allowing a small displacement around projected motion.
    x, y = np.rint(last).astype(int)
    u, v = np.rint(expected).astype(int)
    h, w = cur.shape
    r = radius + 2
    pad = int(r * 2.6)
    if min(x, y, w - x, h - y) <= r or min(u, v, w - u, h - v) <= 0:
        return None
    x0, y0 = max(0, u - pad), max(0, v - pad)
    patch = cur[y0 : v + pad + 1, x0 : u + pad + 1]
    ref = prev[y - r : y + r + 1, x - r : x + r + 1]
    if min(patch.shape) < 2 * r + 1:
        return None
    scores = cv.matchTemplate(patch, ref, cv.TM_CCOEFF_NORMED)
    yy, xx = np.ogrid[: scores.shape[0], : scores.shape[1]]
    weighted = scores - 0.09 * ((xx + x0 + r - u) ** 2 + (yy + y0 + r - v) ** 2) / r**2
    _, score, _, loc = cv.minMaxLoc(weighted)
    if score < 0.24:
        return None
    return np.array([x0 + r + loc[0], y0 + r + loc[1]], float)


def stream(path, a, b, start, gap, radius, count=60):
    gain = json.loads(Path("results/weights.json").read_text())["gain"]
    v = cv.VideoCapture(str(path))
    v.set(1, start)
    fps = v.get(5)
    points = {start: np.array(a, float), start + gap: np.array(b, float)}
    frames = []
    times = []
    calls = []
    begin = time.perf_counter()
    for j in range(start, start + count + 1):
        t = time.perf_counter()
        ok, f = v.read()
        if not ok:
            break
        gray = cv.cvtColor(f, cv.COLOR_BGR2GRAY)
        frames.append(gray)
        frames = frames[-gap - 1 :]
        if (j - start) % gap:
            continue
        if j > start + gap:
            hit = match(
                frames[-1 - gap],
                gray,
                points[j - gap],
                np.array(calls[-1]["pred"]),
                radius,
            )
            if hit is None:
                break
            points[j] = hit
        if j >= start + gap:
            pred = forecast(points[j - gap], points[j], 1, gain)
            calls.append(
                dict(frame=j, xy=points[j].tolist(), pred=pred.tolist(), due=j + gap)
            )
        times.append(time.perf_counter() - t)
    elapsed = time.perf_counter() - begin
    return dict(
        fps=fps,
        calls=calls,
        ms=1000 * elapsed / max(1, len(times)),
        gap=gap,
        start=start,
        width=int(v.get(3)),
        height=int(v.get(4)),
        radius=radius,
    )


if __name__ == "__main__":
    fit()
