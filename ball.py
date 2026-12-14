"""Prioritize moving small objects over static logos. No sport or clip IDs."""

import cv2 as cv
import numpy as np

from detect import GAINS, boxes, link, moving_ball, on_court, predict, surface


def small_ball(frame, old, previous, dt):
    if old is None:
        return []
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    # Fluorescent fuzz, including motion-blurred specks on a court.
    mask = cv.inRange(hsv, (20, 32, 110), (65, 255, 255))
    white = cv.inRange(hsv, (0, 0, 172), (179, 75, 255))
    mask |= white
    h, w = mask.shape
    mask[: int(0.12 * h)] = 0
    y0 = cv.cvtColor(old, cv.COLOR_BGR2GRAY)
    y1 = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    out = []
    for cnt in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        x, y, a, b = cv.boundingRect(cnt)
        if max(a, b) > 18 or min(a, b) < 2 or min(a, b) / max(a, b) < 0.19:
            continue
        area = cv.contourArea(cnt)
        if area < 1 or area < a * b * 0.20:
            continue
        pad = 5
        if x <= pad or y <= pad or x + a + pad >= w or y + b + pad >= h:
            continue
        cx, cy = x + a / 2, y + b / 2
        local = y1[y - pad : y + b + pad, x - pad : x + a + pad]
        ring = np.concatenate(
            (
                local[:3].ravel(),
                local[-3:].ravel(),
                local[:, 0:3].ravel(),
                local[:, -3:].ravel(),
            )
        )
        if ring.std() > 22:
            continue
        on = mask[y : y + b, x : x + a] > 0
        diff = y1[y : y + b, x : x + a][on].mean() - max(
            float(ring.mean()), float(y0[y : y + b, x : x + a][on].mean())
        )
        if diff < 22:
            continue
        score = 0.32 + min(diff / 190, 0.35) + min(area / 100, 0.08) - ring.std() / 110
        if previous and np.hypot(previous["x"] - cx, previous["y"] - cy) < max(
            45, dt * 1300
        ):
            score += 0.18
        out.append(
            (
                float(score),
                dict(kind="ball", source="contrast", x=cx, y=cy, w=a, h=b, conf=0),
            )
        )
    return out


def refine(f, old, people, candidates, previous, dt):
    opts = small_ball(f, old, previous, dt)
    if old is not None:
        color = moving_ball(f, old)
        if color:
            opts.append((0.60, color))
    for o in candidates:
        if max(o["w"], o["h"]) > 0.2 * f.shape[1]:
            continue
        score = 0.42 + o["conf"]
        if old is not None:
            x, y = round(o["x"]), round(o["y"])
            r = max(2, round(o["w"] * 0.45))
            if (
                y > r
                and x > r
                and cv.absdiff(
                    f[y - r : y + r, x - r : x + r], old[y - r : y + r, x - r : x + r]
                ).mean()
                < 10
            ):
                score -= 0.42
        if previous and np.hypot(o["x"] - previous["x"], o["y"] - previous["y"]) < max(
            35, dt * 1150
        ):
            score += 0.18
        if 0.08 * f.shape[1] < o["x"] < 0.92 * f.shape[1]:
            opts.append((score, o))
        elif score > 0.6:
            opts.append((score, o))
    if previous and old is not None and 0 < dt <= 0.2:
        # Reacquire the last appearance nearby when a neural detection drops.
        x, y = round(previous["x"]), round(previous["y"])
        r = min(30, max(4, round(previous["w"] * 0.67)))
        search = min(100, max(25, int(dt * 850)))
        if r < x < f.shape[1] - r and r < y < f.shape[0] - r:
            x0, y0 = max(x - search, 0), max(y - search, 0)
            patch = old[y - r : y + r + 1, x - r : x + r + 1]
            area = f[y0 : y + search + 1, x0 : x + search + 1]
            if patch.std() > 8:
                _, c, _, p = cv.minMaxLoc(
                    cv.matchTemplate(area, patch, cv.TM_CCOEFF_NORMED)
                )
                if (
                    c > 0.72
                    and (
                        np.hypot(x0 + p[0] + r - x, y0 + p[1] + r - y) > 1
                        or previous.get("conf", 0) > 0.5
                    )
                    and previous.get("age", 0) < 2
                ):
                    opts.append(
                        (
                            c * 0.56,
                            dict(
                                kind="ball",
                                source="patch",
                                x=x0 + p[0] + r,
                                y=y0 + p[1] + r,
                                w=previous["w"],
                                h=previous["h"],
                                age=previous.get("age", 0) + 1,
                                conf=0,
                            ),
                        )
                    )
    if not opts:
        return None
    score, ball = max(opts, key=lambda v: v[0])
    return ball if score >= 0.45 else None


def process(f, old, prev, dt, t, raw=None):
    items = boxes(f) if raw is None else raw
    mask = surface(f)
    h, w = f.shape[:2]
    people = [
        o.copy() for o in items if o["kind"] == "person" and on_court(mask, o, w, h)
    ]
    prior = next((o for o in prev if o["kind"] == "ball"), None)
    ball = refine(
        f, old, people, [o.copy() for o in items if o["kind"] == "ball"], prior, dt
    )
    found = (people + ([ball] if ball else []))[:128]
    for a, b in link(prev, found, dt):
        p, q = prev[a], found[b]
        q.update(prev=a, **predict(p, q, dt, t))
        delta = np.array([q["x"] - p["x"], q["y"] - p["y"]]) / dt
        last = np.array(p.get("v", delta))
        stable = np.dot(delta, last) > 0 and np.linalg.norm(delta - last) < max(
            90, np.linalg.norm(last) * 0.7
        )
        v = delta * 0.68 + last * 0.32 if stable else delta
        q["v"] = v.tolist()
        q["change"] = bool(
            "v" in p and not stable and np.linalg.norm(last - delta) > 160
        )
        # Keep velocity for steady motion and damp it toward the simulation on unstable turns.
        gain = GAINS["gains"][GAINS["times"].index(t)]
        weight = 0.18 if stable else 0.65
        q["hybrid"] = (
            np.array([q["x"], q["y"]]) + t * v * (1 - weight + weight * gain)
        ).tolist()
    return found
