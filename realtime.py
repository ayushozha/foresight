"""Replay frames in timestamp order. Predictions are emitted before the next read."""

import base64
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from motion import forecast, match


def video_info(path):
    v = cv.VideoCapture(str(path))
    if not v.isOpened():
        raise ValueError("Cannot read clip")
    return dict(
        width=int(v.get(3)), height=int(v.get(4)), fps=v.get(5), frames=int(v.get(7))
    )


def packet(f, quality=88):
    if f.shape[1] > 960:
        f = cv.resize(f, (960, round(960 * f.shape[0] / f.shape[1])))
    return base64.b64encode(
        cv.imencode(".jpg", f, [cv.IMWRITE_JPEG_QUALITY, quality])[1]
    ).decode()


def play(path, start, gap, radius, seeds, count, gain, pace=1, images=True):
    v = cv.VideoCapture(str(path))
    v.set(1, start)
    v.get(5)
    last = prev = pred = None
    active = True
    origin = None
    for k in range(count + 1):
        begin = time.perf_counter()
        for _ in range(gap if k else 1):
            ok, f = v.read()
            if not ok:
                return
        ts = v.get(cv.CAP_PROP_POS_MSEC) / 1000
        if origin is None:
            origin = ts
            wall = time.perf_counter()
        gray = cv.cvtColor(f, cv.COLOR_BGR2GRAY)
        if k < 2:
            z = np.array(seeds[k], float)
        else:
            z = match(prev, gray, last, pred, radius) if active else None
        if z is None:
            active = False
        msg = dict(
            index=k,
            frame=start + k * gap,
            ts=ts - origin,
            xy=z.tolist() if active else None,
            prior=pred.tolist() if pred is not None else None,
        )
        if active and k:
            pred = forecast(last, z, 1, gain)
            msg["prediction"] = pred.tolist()
            msg["residual"] = (
                float(np.linalg.norm(z - np.array(msg["prior"])))
                if msg["prior"]
                else None
            )
        else:
            pred = None
        last = z
        prev = gray
        msg["ms"] = 1000 * (time.perf_counter() - begin)
        if images:
            msg["image"] = packet(f)
        if pace:
            time.sleep(max(0, wall + (ts - origin) / pace - time.perf_counter()))
        yield msg


def test():
    results = {}
    gain = json.loads(Path("results/weights.json").read_text())["gain"]
    for n, r in json.loads(Path("results/transfer.json").read_text()).items():
        out = list(
            play(
                "clips/cricket" + n + ".mp4",
                r["start"],
                r["gap"],
                r["radius"],
                r["labels"][:2],
                len(r["labels"]) - 1,
                gain,
                1,
                False,
            )
        )
        for a, b in zip(out[2:], r["rows"], strict=True):
            assert (a["prior"] is None and b["error"] is None) or abs(
                np.linalg.norm(np.array(a["prior"]) - b["observed"]) - b["error"]
            ) < 0.01
        results[n] = out
    Path("results/timed.json").write_text(json.dumps(results, indent=2))
    t = [
        (b["ts"] - a["ts"]) * 1000
        for rows in results.values()
        for a, b in zip(rows[1:], rows[2:])
        if b["prior"]
    ]
    print(
        "horizons",
        np.percentile(t, [0, 50, 100]),
        "total",
        sum(rows[-1]["ts"] - rows[1]["ts"] for rows in results.values()),
        "ms",
        np.percentile(
            [a["ms"] for rows in results.values() for a in rows[1:]], [50, 95]
        ),
    )


if __name__ == "__main__":
    test()
