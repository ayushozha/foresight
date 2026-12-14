"""Causal revisions. Track moving cue and then object from a fixed template."""

import cv2 as cv
import numpy as np

from engine import D, forecast, norm, project, setup, whites


def track(path, r, synthetic=False):
    if "frame" not in r:
        return {}
    v = cv.VideoCapture(str(path))
    if not v.isOpened():
        return {}
    fps = v.get(5)
    q = np.array(r["corners"])
    if synthetic:
        from PIL import Image

        with Image.open(path.parent / "input.png") as image:
            ratio = max(v.get(3) / image.width, v.get(4) / image.height)
            q = (
                q * ratio
                - (
                    [image.width, image.height] * np.float64(ratio)
                    - [v.get(3), v.get(4)]
                )
                / 2
            )
    m, s, p = setup(q, "wide" if r["size"][0] > r["size"][1] else "long")
    frame = 0 if synthetic else r["frame"]
    v.set(1, frame)
    ok, g = v.read()
    if not ok:
        return {}
    im = cv.warpPerspective(g, m, s)
    ts = np.array(r["targets"])
    start = np.array(r["start"])
    pt = np.array(r["pt"])
    pred = r.get("pred")
    cue = [pt]
    vel = pt - start
    revisions = []
    positions = []
    committed = False
    active = None
    reference = []
    for z in ts:
        x, y = np.round(z).astype(int)
        reference.append(im[y - 6 : y + 7, x - 6 : x + 7].copy())
    last = pt
    for j in range(1, int(fps * 4) + 1):
        ok, g = v.read()
        if not ok:
            break
        a = cv.warpPerspective(g, m, s)
        if active is None:
            if norm(last - pt) > 840 or j > fps * 2.8:
                break
            # Match a departing object only near the incoming cue path.
            candidates = []
            for k, t in enumerate(ts):
                if norm(t - last) > max(52, norm(vel) * 1.75) or norm(t - pt) < 11:
                    continue
                x, y = t.round().astype(int)
                ref = reference[k]
                if ref.shape != (13, 13, 3):
                    continue
                diff = cv.absdiff(a[y - 6 : y + 7, x - 6 : x + 7], ref).mean()
                if diff < 24:
                    continue
                dist = abs((t - last) @ np.array([-vel[1], vel[0]])) / max(1, norm(vel))
                if dist > 34 or (t - last) @ vel < -12 * norm(vel):
                    continue
                candidates.append((dist + norm(t - last) * 0.15, k))
            if candidates:
                _, active = min(candidates)
                prev = ts[active]
                speed = np.zeros(2)
                at = j
                template = reference[active]
            else:
                w = [
                    z
                    for z, b in whites(a)
                    if norm(z - last - vel) < max(20, norm(vel) * 0.85)
                    and norm(z - last) < 110
                    and b > 380
                ]
                if not w:
                    break
                z = min(w, key=lambda z: norm(z - last - vel))
                if norm(z - last) < 1.0:
                    break
                if norm(z - start) < norm(last - start):
                    break
                if j == 1:
                    err = norm(z - (pt + vel)) / 800 * 100
                vel = z - last
                last = z
                cue.append(z)
                if not synthetic and norm(z - start) > D:
                    nxt = forecast(start, z, ts, p)
                    if nxt and (
                        not revisions
                        or (nxt["target"], nxt["pocket"])
                        != (revisions[-1]["target"], revisions[-1]["pocket"])
                    ):
                        revisions.append(
                            dict(frame=frame + j, phase="In flight", **nxt)
                        )
                continue
        center = prev + speed
        rad = 66 if len(positions) < 2 else 24
        x, y = np.maximum(center.astype(int) - rad, 0)
        patch = a[
            y : min(s[1], int(center[1]) + rad), x : min(s[0], int(center[0]) + rad)
        ]
        if min(patch.shape[:2]) < 13:
            break
        res = cv.matchTemplate(patch, template, cv.TM_SQDIFF)
        cost, _, loc, _ = cv.minMaxLoc(res)
        z = np.array(loc) + [x + 6, y + 6]
        if np.sqrt(max(0, cost) / template.size) > 52 or norm(z - prev) > 88:
            break
        speed = z - prev
        prev = z
        positions.append([frame + j, *z.tolist()])
        delta = z - ts[active]
        if not committed and norm(delta) > 34 and len(positions) >= 2:
            committed = True
            revisions.append(
                dict(
                    frame=frame + j,
                    phase="After contact",
                    target=active,
                    pocket=project(z, delta, p),
                    direction=delta / norm(delta),
                    contact=ts[active],
                )
            )
        if np.min(norm(z - p, axis=1)) < 16:
            break
        if j - at > 40:
            break
    result = dict(
        updates=revisions,
        positions=positions,
        cue=cue,
        detected=active
        if len(positions) >= 2 and norm(positions[1][1:] - ts[active]) > 6
        else None,
        stepError=locals().get("err"),
    )
    if positions:
        dist = norm(p - positions[-1][1:], axis=1)
        if min(dist) < 24:
            result["nearPocket"] = int(dist.argmin())
    return result
