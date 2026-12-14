"""Estimate lengths from known penalty markings alone, with no assumed full dimensions.
An intermediate template supplies only a translated origin. Distances to that
origin are subtracted before measuring the halfway line and touchlines.
"""

import numpy as np

from groundplane import TEMPLATE, fit, landmarks


def estimate(points):
    """Raw estimates in metres. Requires one sufficiently visible penalty area.
    Keep implausible estimates flagged rather than clipping to a regulation range.
    """
    p = np.asarray(points, float)
    length, width = TEMPLATE
    center = landmarks()[:, 0] - length / 2
    estimates = [[], []]
    # Fit only to fixed local goal, penalty area and penalty mark distances.
    for ids, x0, direction in (
        (list(range(1, 5)) + list(range(6, 13)), 0.0, 1),
        (list(range(17, 24)) + list(range(25, 29)), length, -1),
    ):
        local = np.zeros_like(p)
        local[ids] = p[ids]
        plane = fit(local)
        if plane is None:
            continue
        for k, indices in enumerate(([13, 14, 15, 16, 30, 31], [0, 13, 24, 5, 16, 29])):
            for i in indices:
                if not (p[i, 2] >= 0.5):
                    continue
                q = plane.project(p[i, :2])
                if q is None:
                    continue
                if k == 0:
                    value = 2 * direction * (q[0] - x0 - center[i])
                else:
                    value = 2 * (q[1] - width / 2) * (-1 if i in (0, 13, 24) else 1)
                estimates[k].append(float(value))
    result = {}
    for votes, axis, limits in zip(
        estimates, ("length", "width"), ((90, 120), (45, 90))
    ):
        median = float(np.median(votes)) if len(votes) >= 2 else None
        result[axis] = {
            "raw_m": median,
            "votes": votes,
            "plausible": median is not None and limits[0] <= median <= limits[1],
        }
    return result


if __name__ == "__main__":
    import json

    from groundplane_data import ROOT

    source = {}
    for path in sorted((ROOT / "labels").glob("*.txt")):
        p = np.loadtxt(path)[5:].reshape(32, 3)
        p[:, 2] = (p[:, 2] == 2) & (p[:, :2] >= 0).all(1) & (p[:, :2] <= 1).all(1)
        p[:, :2] *= [1280, 720]
        source[path.name] = estimate(p)
    (ROOT / "sizes.json").write_text(json.dumps(source, indent=1))
    for axis in ("length", "width"):
        raw = [
            r[axis]["raw_m"] for r in source.values() if r[axis]["raw_m"] is not None
        ]
        print(
            axis,
            len(raw),
            sum(r[axis]["plausible"] for r in source.values()),
            np.percentile(raw, [0, 10, 50, 90, 100]),
        )
