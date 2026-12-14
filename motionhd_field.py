"""Visible playing-surface extent from the dominant central color.
Crop boundaries are not assumed to be court lines. One row's width uses nearby
player heights as an approximate image scale. No inferred full pitch length.
"""

import cv2 as cv
import numpy as np

from motionhd import PLAYER_HEIGHT


def estimate(small, players=(), width=1280, height=720):
    result = dict(
        surface_bounds=None,
        surface_outline=[],
        visible_size_px=None,
        width_m_est=None,
        clipped=False,
    )
    # Use a fixed low resolution for bounded latency and morphological scale.
    ycc = cv.cvtColor(
        cv.resize(small, (256, 144), interpolation=cv.INTER_AREA), cv.COLOR_BGR2YCrCb
    )
    mid = ycc[44:124, 20:236]
    hist = cv.calcHist([mid], [1, 2], None, [32, 32], [0, 256, 0, 256])
    cr, cb = (np.array(np.unravel_index(np.argmax(hist), hist.shape)) * 8 + 4).tolist()
    if (cr - 128) ** 2 + (cb - 128) ** 2 < 10**2:
        return result
    color = cv.inRange(ycc, (32, cr - 14, cb - 14), (255, cr + 14, cb + 14))
    if np.count_nonzero(color[44:124, 20:236]) < 0.25 * mid.shape[0] * mid.shape[1]:
        return result
    clean = cv.morphologyEx(
        color, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
    )
    clean = cv.morphologyEx(
        clean, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_RECT, (9, 7))
    )
    contours, _ = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return result
    contour = max(contours, key=cv.contourArea)
    if cv.contourArea(contour) < 0.16 * clean.size:
        return result
    poly = cv.approxPolyDP(cv.convexHull(contour), 2, True)[:, 0]
    u, v = width / 256, height / 144
    x, y, w, h = cv.boundingRect(contour)
    result.update(
        surface_bounds=[
            round(x * u),
            round(y * v),
            round((x + w) * u),
            round((y + h) * v),
        ],
        surface_outline=np.rint(poly * [u, v]).astype(int).tolist(),
        visible_size_px=[round(w * u), round(h * v)],
        clipped=x == 0 or y == 0 or x + w >= 256 or y + h >= 144,
    )
    mask = np.zeros_like(clean)
    cv.fillConvexPoly(mask, poly, 1)
    valid = []
    for person in players:
        if person.get("kind", "person") not in ("person", "player"):
            continue
        feet = person["y"] + 0.5 * person["h"]
        i, j = int(feet / v), int(person["x"] / u)
        if (
            0 <= i < 144
            and 0 <= j < 256
            and mask[i, j]
            and height * 0.025 < person["h"] < height * 0.55
        ):
            valid.append((i, person["h"]))
    if len(valid) >= 3:
        center = int(np.median([i for i, _ in valid]))
        refs = [h for i, h in valid if abs(i - center) < 18]
        if len(refs) >= 3:
            result["width_m_est"] = round(
                float(mask[center].sum() * u * PLAYER_HEIGHT / np.median(refs)), 1
            )
    return result
