"""Fixed-camera pool shot analysis. All measurements in rectified table units."""

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
LENGTH = 800
D = 18
norm = np.linalg.norm


def order(p):
    p = np.float32(p)
    a = p.mean(0)
    v = p - a
    p = p[np.argsort(np.arctan2(v[:, 1], v[:, 0]))]
    return np.roll(p, -np.argmin(p.sum(1)), axis=0)


def corners(f):
    h, w = f.shape[:2]
    img = cv.resize(f, (640, round(h * 640 / w)))
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    H, S, V = cv.split(hsv)
    good = (S > 65) & (V > 55)
    hist = np.bincount(H[good], minlength=180)
    peak = np.argmax(sum(np.roll(hist, i) for i in range(-4, 5)))
    diff = abs(H.astype(int) - peak)
    mask = ((np.minimum(diff, 180 - diff) < 15) & (S > 45) & (V > 48)).astype("uint8")
    if np.median(S[len(S) * 2 // 5 : len(S) * 3 // 5, 240:400]) < 44:
        mask = ((S < 54) & (V > 138) & (V < 215)).astype("uint8")
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((5, 5), "uint8"))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((7, 7), "uint8"))
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        raise ValueError("Mark the four table corners.")
    hull = cv.convexHull(max(contours, key=cv.contourArea))
    if cv.contourArea(hull) < 0.14 * mask.size:
        raise ValueError("Table unclear. Mark corners.")
    for eps in np.arange(0.01, 0.12, 0.005):
        q = cv.approxPolyDP(hull, eps * cv.arcLength(hull, True), True)
        if len(q) == 4:
            q = order(q[:, 0])
            # Fit the fence edges robustly to reduce bias from cut-out pockets.
            lines = []
            edge = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
            points = max(edge, key=cv.contourArea)[:, 0].astype(float)
            for a, b in zip(q, np.roll(q, -1, axis=0)):
                u = (b - a) / norm(b - a)
                along = (points - a) @ u
                keep = points[
                    (along > 10)
                    & (along < norm(b - a) - 10)
                    & (abs((points - a) @ [-u[1], u[0]]) < 22)
                ]
                if len(keep) < 20:
                    break
                dx, dy, x, y = cv.fitLine(keep, cv.DIST_WELSCH, 0, 0.01, 0.01).ravel()
                lines.append([dy, -dx, dx * y - dy * x])
            if len(lines) == 4:
                inter = np.cross(np.roll(lines, 1, axis=0), lines)
                pts = inter[:, :2] / (inter[:, 2:] + 1e-9)
                if np.max(abs(pts - q)) < 40:
                    q = pts
            return order(q * w / 640)
    raise ValueError("Mark corners to calibrate.")


def setup(q, mode="auto"):
    q = order(q)
    a, b, c, d = q
    ratio = (norm(b - a) + norm(c - d)) / (norm(c - b) + norm(d - a))
    wide = (
        (ratio > 1.68 or (abs((b - a)[1]) > abs((b - a)[0]) * 0.35 and ratio > 1))
        if mode == "auto"
        else mode == "wide"
    )
    w, h = (800, 400) if wide else (400, 800)
    dest = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    pockets = np.vstack(
        [dest, [w / 2, 0], [w / 2, h]] if wide else [dest, [0, h / 2], [w, h / 2]]
    )
    return cv.getPerspectiveTransform(q, dest), (w, h), pockets


def objects(im):
    # find compact regions that contrast with the local felt
    h, w = im.shape[:2]
    sm = cv.GaussianBlur(im, (5, 5), 1)
    bg = cv.blur(sm, (43, 43))
    dist = np.max(cv.absdiff(sm, bg), axis=2)
    mask = (dist > 50).astype("uint8")
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((4, 4), "uint8"))
    out = []
    for cont in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        (x, y), r = cv.minEnclosingCircle(cont)
        if (
            5 < r < 29
            and 55 < cv.contourArea(cont) < 960
            and 8 < x < w - 8
            and 8 < y < h - 8
        ):
            out.append(np.array([x - 1, y - 1]))
    return out


def whites(im):
    b, g, r = cv.split(im)
    bright = np.minimum(np.minimum(b, g), r)
    mask = (bright > (211 if np.median(bright[::16, ::16]) > 130 else 153)).astype(
        "uint8"
    )
    n, lab, stats, pts = cv.connectedComponentsWithStats(mask)
    return [
        (p, float(np.mean(bright[lab == k])) * min(a, 205) ** 0.35)
        for k, (p, (x, y, w, h, a)) in enumerate(zip(pts, stats))
        if k and 22 < a < 650 and max(w, h) < 59 and min(w, h) >= 5
    ]


def ray(p, u, targets):
    u = u / norm(u)
    candidates = []
    for j, t in enumerate(targets):
        d = (t - p) @ u
        off = t - p - d * u
        if d <= 0 or norm(off) >= D:
            continue
        length = d - np.sqrt(D**2 - off @ off)
        candidates.append((length, j, (t - p - length * u) / D))
    return min(candidates, key=lambda e: e[0]) if candidates else None


def project(t, v, pockets):
    v = v / norm(v)
    delta = pockets - t
    dist = delta @ v
    miss = norm(delta - dist[:, None] * v, axis=1)
    pick = np.argmin(np.where(dist > 0, miss, np.inf))
    return int(pick) if dist[pick] > 0 and miss[pick] < 24 else -1


def forecast(start, pt, targets, pockets):
    hit = ray(start, pt - start, targets)
    if hit is None or hit[0] < norm(pt - start) - 2:
        return None
    length, j, v = hit
    return dict(
        target=j,
        pocket=project(targets[j], v, pockets),
        direction=v,
        contact=targets[j] - D * v,
    )


def analyse(path, q=None, mode="auto", offset=0):
    cap = cv.VideoCapture(str(path))
    fps = cap.get(cv.CAP_PROP_FPS)
    if not fps:
        raise ValueError("Cannot open video")
    if offset:
        cap.set(cv.CAP_PROP_POS_FRAMES, offset)
    ok, f = cap.read()
    if not ok:
        raise ValueError("Cannot read first frame")
    q = corners(f) if q is None else order(q)
    mat, size, pockets = setup(q, mode)

    def warp(f):
        return cv.warpPerspective(f, mat, size)

    im = warp(f)
    balls = objects(im)
    opts = whites(im)
    result = dict(
        corners=q,
        size=size,
        pockets=pockets,
        fps=fps,
        targets=balls,
        offset=offset,
        updates=[],
        status="Cue ball unclear",
    )
    if not opts:
        return result
    opts = [(z, a) for z, a in opts if min(*z, *(size - z)) > 6]
    if not opts:
        return result
    start = max(opts, key=lambda p: p[1])[0]
    targets = [z for z in balls if norm(z - start) > D * 0.8]
    result.update(start=start, targets=targets, status="No clean stroke")
    origins = sorted(
        [(z, a) for z, a in opts if a > 0.79 * max(b for _, b in opts)],
        key=lambda pair: -pair[1],
    )[:6]
    for j in range(1, int(fps * 15)):
        ok, f = cap.read()
        if not ok:
            break
        g = warp(f)
        moved = None
        for start, weight in origins:
            x, y = start.round().astype(int)
            if g[y, x].min() > 140:
                continue
            if moved is None:
                moved = whites(g)
            opts = [
                v
                for v, a in moved
                if 8 < norm(v - start) < 100
                and not any(
                    norm(v - t) < 10 for t in balls if norm(t - start) > D * 0.8
                )
                and all(norm(v - z) > 7 for z, _ in origins)
            ]
            if not opts:
                continue
            pt = max(opts, key=lambda z: next(a for v, a in moved if v is z))
            targets = [z for z in balls if norm(z - start) > D * 0.8]
            first = forecast(start, pt, targets, pockets)
            result.update(
                start=start,
                targets=targets,
                frame=j + offset,
                pt=pt,
                pred=first,
                status="Forecast" if first else "No direct target",
            )
            return result
    return result


def plain(obj):
    import json

    return json.loads(json.dumps(obj, default=lambda v: v.tolist()))


if __name__ == "__main__":
    import sys

    for n in sys.argv[1:]:
        try:
            r = plain(analyse("clips/" + n + ".mp4"))
            print(
                n,
                r["size"],
                len(r["targets"]),
                np.round(r.get("start", [])),
                r.get("frame"),
                np.round(r.get("pt", [])),
                r["status"],
                r.get("pred")
                and (np.round(r["targets"][r["pred"]["target"]]), r["pred"]["pocket"]),
                flush=True,
            )
        except Exception as e:
            print(n, e)
