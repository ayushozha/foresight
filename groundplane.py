"""Single-frame ground projection, coordinate order per roboflow/sports soccer.py.
Origin is the far left corner. x increases rightward, y towards camera.
No interpolation across frames and no depth estimates for airborne objects.
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

TEMPLATE = (105.0, 68.0)
TOLERANCE = 1.5


def landmarks(size=TEMPLATE):
    """IFAB marking centres in metres, assuming rectangular level pitch."""
    length, width = size
    if not np.isfinite(size).all() or not (
        90 <= length <= 120 and 45 <= width <= 90 and length > width
    ):
        raise ValueError("invalid pitch dimensions")
    a, b = length / 2, width / 2
    radius = 9.15
    arc = np.sqrt(radius**2 - (16.5 - 11) ** 2)
    penalty = 16.5 + 7.32 / 2
    goal = 5.5 + 7.32 / 2
    left = [
        (0, 0),
        (0, b - penalty),
        (0, b - goal),
        (0, b + goal),
        (0, b + penalty),
        (0, width),
        (5.5, b - goal),
        (5.5, b + goal),
        (11, b),
        (16.5, b - penalty),
        (16.5, b - arc),
        (16.5, b + arc),
        (16.5, b + penalty),
    ]
    center = [(a, 0), (a, b - radius), (a, b + radius), (a, width)]
    right = [
        (length - left[i][0], left[i][1])
        for i in [9, 10, 11, 12, 8, 6, 7, 0, 1, 2, 3, 4, 5]
    ]
    return np.asarray(
        left + center + right + [(a - radius, b), (a + radius, b)], dtype=float
    )


@dataclass
class Projection:
    matrix: np.ndarray
    size: tuple
    inliers: list
    hull: np.ndarray
    fit_rms_m: float

    def project(self, xy):
        """Project one screen point. Returns None if on or beyond horizon."""
        p = self.matrix @ np.array([*xy, 1.0])
        if not np.isfinite(p).all() or p[2] <= 1e-7:
            return None
        return p[:2] / p[2]

    def players(self, people):
        """Bottom centre of each screen box (x,y centre, w,h pixels). Preserve failures."""
        result = []
        for p in people:
            xy = (float(p["x"]), float(p["y"] + p["h"] / 2))
            q = self.project(xy) if p["h"] > 0 else None
            inside = q is not None and bool(np.all((q >= 0) & (q <= self.size)))
            supported = inside and cv.pointPolygonTest(self.hull, xy, False) >= 0
            result.append(
                {
                    "id": p.get("id"),
                    "foot_px": xy,
                    "xy_m": q.tolist() if inside else None,
                    "supported": bool(supported),
                }
            )
        return result


def fit(points, size=TEMPLATE, threshold=0.5):
    """32 (x,y,confidence) landmarks in source pixels, 0 for missing. None if unsafe."""
    dst = landmarks(size)
    points = np.asarray(points, float)
    if points.shape != (32, 3):
        raise ValueError("expected (32,3) landmarks in Roboflow order")
    valid = np.flatnonzero(np.isfinite(points).all(1) & (points[:, 2] >= threshold))
    if len(valid) < 5:
        return None
    source = points[:, :2]
    H, mask = cv.findHomography(source[valid], dst[valid], cv.RANSAC, TOLERANCE)
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        return None
    ids = valid[mask.ravel().astype(bool)]
    if len(ids) < max(5, 0.65 * len(valid)):
        return None
    if cv.contourArea(cv.convexHull(dst[ids].astype("f"))) < 60:
        return None
    # A projectivity needs four points with no three collinear. In particular
    # a halfway line plus only one off-line landmark cannot determine it.
    ref = dst[ids]
    for a, b in ((ref[0], ref[1]), (ref[1], ref[2]), (ref[0], ref[2])):
        line = (ref[:, 0] - a[0]) * (b[1] - a[1]) - (ref[:, 1] - a[1]) * (b[0] - a[0])
        if np.count_nonzero(np.abs(line) > 1e-6) < 2:
            return None
    uv = np.c_[source[ids], np.ones(len(ids))] @ H.T
    scale = np.median(uv[:, 2])
    if abs(scale) < 1e-9:
        return None
    uv /= scale
    if uv[:, 2].min() <= 1e-7:
        return None
    residual = np.linalg.norm(uv[:, :2] / uv[:, 2, None] - dst[ids], axis=1)
    if residual.max() > TOLERANCE + 1e-6:
        return None
    return Projection(
        H / scale,
        size,
        (ids + 1).tolist(),
        cv.convexHull(source[ids].astype("f")),
        float(np.sqrt(np.mean(residual**2))),
    )


class PitchDetector:
    """Optional AGPL Roboflow pose ONNX on CPU, one thread."""

    def __init__(self, path):
        import onnxruntime as ort

        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 1
        settings.inter_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(path), settings, providers=["CPUExecutionProvider"]
        )
        self.input = self.net.get_inputs()[0]

    def __call__(self, bgr):
        height, width = bgr.shape[:2]
        _, _, h, w = self.input.shape
        image = cv.dnn.blobFromImage(bgr, 1 / 255, (w, h), swapRB=True)
        out = self.net.run(None, {self.input.name: image})[0][0]
        j = np.argmax(out[4])
        points = out[5:, j].reshape(32, 3) * [width / w, height / h, 1]
        points[
            (points[:, :2] < 0).any(1) | (points[:, :2] > [width, height]).any(1), 2
        ] = 0
        if out[4, j] < 0.5:
            points[:, 2] = 0
        return points
