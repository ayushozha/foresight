"""Use a basketball-specific YOLOv8n and temporal contrast for small court balls."""

import cv2 as cv
import numpy as np

from rematch import locate
from sprint_ball import find
from sprint_heat import net
from sprint_route import court, descriptor, gate


def hoop(frame):
    # MTerryJack/Element-Detect-Basketball. Class zero is ball.
    m = net("../rematch/hoop")
    im = cv.copyMakeBorder(
        cv.resize(frame, (640, 360)),
        140,
        140,
        0,
        0,
        cv.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    raw = m.run(
        None, {m.get_inputs()[0].name: cv.dnn.blobFromImage(im, 1 / 255, swapRB=True)}
    )[0][0]
    i = raw[4].argmax()
    x, y, w, h, c = raw[:5, i].tolist()
    if c > 0.12 and 140 < y < 500 and max(w, h) < 70:
        return [x * 0.8, (y - 140) * 0.8], c, "Basketball"
    return None


def rally(frame, last, prior):
    # Small, isolated positive luminance changes on a mostly stationary court.
    g = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    diff = cv.subtract(g, cv.cvtColor(last, cv.COLOR_BGR2GRAY))
    change = cv.absdiff(g, cv.cvtColor(last, cv.COLOR_BGR2GRAY))
    bright = cv.morphologyEx(g, cv.MORPH_TOPHAT, np.ones((11, 11), np.uint8))
    peak = cv.min(diff, bright)
    mask = (peak > 30).astype("uint8")
    mask[:65] = 0
    mask[640:] = 0
    mask[:, :125] = 0
    mask[:, 1155:] = 0
    n, _, stat, centers = cv.connectedComponentsWithStats(mask)
    activity = cv.boxFilter((change > 23).astype("float32"), -1, (35, 35))
    best = 0
    point = None
    for (x, y, w, h, size), xy in zip(stat[1:], centers[1:]):
        if not 3 <= size <= 100 or max(w, h) > 17:
            continue
        quiet = activity[y, x]
        if quiet > 0.145:
            continue
        score = (
            float(peak[y : y + h, x : x + w].max())
            * min(1, size / 7)
            / (1 + quiet * 12)
        )
        if prior is not None:
            score *= 1 + 2 * np.exp(-np.sum((xy / 2.5 - prior) ** 2) / 950)
        if score > best:
            best = score
            point = (xy / 2.5).tolist()
    if best > 30:
        return point, min(0.99, float(best / 200)), "Court motion"


def specialist(frame, last, im, past, prev, objects):
    if court(im):
        q = rally(frame, last, prev)
        if q:
            return q
        point, c = find(im, past, prev)
        if point is not None:
            return point, c, "Tree"
    elif not gate().predict([descriptor(im)])[0]:
        q = hoop(frame)
        if q:
            return q
    return locate(im, past, prev, objects)
