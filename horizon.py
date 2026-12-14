"""Forecast one selected ball in normalized image coordinates."""

import hashlib
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

import pan

ROOT = Path("results/horizon")
TIMES = (0.1, 0.25, 0.5, 1.0)
W, H = 960, 540


def normalize(f):
    h, w = f.shape[:2]
    s = min(W / w, H / h)
    a = cv.resize(f, (round(w * s), round(h * s)))
    x, y = (W - a.shape[1]) // 2, (H - a.shape[0]) // 2
    out = np.zeros((H, W, 3), np.uint8)
    out[y : y + a.shape[0], x : x + a.shape[1]] = a
    return out, s, x, y


def prepare(name, sport, j, gap, marks, radius):
    path = Path("clips") / (name + ".mp4")
    v = cv.VideoCapture(str(path))
    v.set(1, j - gap)
    ts = []
    for k in range(gap + 1):
        ok, f = v.read()
        if not ok:
            raise ValueError("Insufficient frames")
        ts.append(v.get(0) / 1000)
    dt = ts[-1] - ts[0]
    if dt <= 0:
        raise ValueError("Frame timestamps unavailable")
    frame, s, x, y = normalize(f)
    a, b = np.array(marks) * s + [x, y]
    velocity = (b - a) / dt
    dest = ROOT / name
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "run.json").exists():
        raise ValueError("Locked clip")
    cv.imwrite(str(dest / "input.png"), frame)
    prompt = f"Continue this {sport} shot in real time, same camera framing. The ball at {b[0] / W:.0%} from the left and {b[1] / H:.0%} from the top is already moving {abs(velocity[0]) / W:.0%} of the frame width {'right' if velocity[0] > 0 else 'left'} and {abs(velocity[1]) / H:.0%} of frame height {'down' if velocity[1] > 0 else 'up'} per second. Continue its motion, obey gravity and physical contacts. Preserve the scene and ball identity. No cuts."
    url = path.with_suffix(".url")
    data = dict(
        name=name,
        sport=sport,
        frame=j,
        gap=gap,
        ts=ts[-1],
        dt=dt,
        center=b.tolist(),
        velocity=velocity.tolist(),
        radius=radius * s,
        prompt=prompt,
        source=url.read_text().strip() if url.exists() else None,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (dest / "seed.json").write_text(json.dumps(data, indent=2))
    return dest


def render(dest):
    data = json.loads((dest / "seed.json").read_text())
    if (dest / "output.mp4").exists():
        return
    before = pan.balance()
    if before < 10:
        raise ValueError("Credit reserve")
    start = time.monotonic()
    pan.reactor.render(data["prompt"], dest, start_image=dest / "input.png")
    (dest / "run.json").write_text(
        json.dumps(
            dict(seconds=time.monotonic() - start, before=before, after=pan.balance())
        )
    )


def sample(path, origin=0, j=0):
    v = cv.VideoCapture(str(path))
    v.set(1, j)
    images = []
    while True:
        ok, f = v.read()
        if not ok:
            break
        t = v.get(0) / 1000 - origin
        images.append((t, normalize(f)[0]))
        if t >= max(TIMES):
            break
    if not images:
        return [None] * len(TIMES)
    arr = []
    for t in TIMES:
        ts, f = min(images, key=lambda p: abs(t - p[0]))
        arr.append((ts, f) if abs(ts - t) < 0.05 else None)
    return arr


def extract(d):
    seed = json.loads((d / "seed.json").read_text())
    ref = cv.imread(str(d / "input.png"))
    x, y = np.rint(seed["center"]).astype(int)
    r = round(1.35 * seed["radius"])
    patch = ref[max(y - r, 0) : y + r, max(x - r, 0) : x + r]
    a = np.array(seed["center"])
    v = np.array(seed["velocity"])
    outputs = []
    for i, (t, future) in enumerate(zip(TIMES, sample(d / "output.mp4"), strict=True)):
        p = None
        confidence = None
        ts = None
        if future:
            ts, frame = future
            cv.imwrite(str(d / f"pan{i}.jpg"), frame)
            scores = cv.matchTemplate(frame, patch, cv.TM_CCOEFF_NORMED)
            _, confidence, _, loc = cv.minMaxLoc(scores)
            if confidence >= 0.55:
                p = np.array(loc) + [min(x, r), min(y, r)]
        base = np.clip(a + v * t, [0, 0], [W - 1, H - 1])
        mix = base if p is None else (p + base) / 2
        outputs.append(
            dict(
                t=t,
                panTime=ts,
                confidence=confidence,
                hold=a.tolist(),
                basic=base.tolist(),
                pan=None if p is None else p.tolist(),
                mix=mix.tolist(),
            )
        )
    (d / "locked.json").write_text(json.dumps(outputs, indent=2))
    return outputs


def actual(d):
    seed = json.loads((d / "seed.json").read_text())
    times = []
    for i, pair in enumerate(
        sample(Path("clips") / (d.name + ".mp4"), seed["ts"], seed["frame"])
    ):
        times.append(pair[0] if pair else None)
        if pair:
            cv.imwrite(str(d / f"real{i}.jpg"), pair[1])
    (d / "timestamps.json").write_text(json.dumps(times))


METHODS = ["hold", "basic", "pan", "mix"]


def score(outputs, labels, radius):
    rows = []
    for row, truth in zip(outputs, labels, strict=True):
        errors = {
            k: float(np.linalg.norm(np.subtract(row[k], truth)))
            if truth is not None and row[k] is not None
            else None
            for k in METHODS
        }
        rows.append(dict(**row, truth=truth, errors=errors, diameter=2 * radius))
    return rows


def evaluate():
    results = []
    for n, marks in json.loads(Path("horizon_labels.json").read_text()).items():
        d = ROOT / n
        seed = json.loads((d / "seed.json").read_text())
        calls = json.loads((d / "locked.json").read_text())
        labels = [None if m is None else (np.array(m) * 3).tolist() for m in marks]
        rows = score(calls, labels, seed["radius"])
        results.append(
            dict(
                **seed,
                rows=rows,
                timestamps=json.loads((d / "timestamps.json").read_text()),
                seconds=json.loads((d / "run.json").read_text())["seconds"],
            )
        )
    (ROOT / "benchmark.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    results = evaluate()
    for t in (*TIMES, None):
        rows = [
            r
            for d in results
            for r in d["rows"]
            if r["truth"] and (not t or r["t"] == t)
        ]
        print(t, len(rows))
        for m in METHODS:
            e = [r["errors"][m] for r in rows if r[m] is not None]
            print(
                m,
                len(e),
                round(np.mean(e) / 9.6, 2),
                sum(r[m] is not None and r["errors"][m] <= r["diameter"] for r in rows),
            )
        print("paired", np.mean([r["errors"]["basic"] for r in rows if r["pan"]]) / 9.6)
    print("seconds", np.median([d["seconds"] for d in results]))
    for d in results:
        print(d["name"], [r["pan"] for r in d["rows"]])
