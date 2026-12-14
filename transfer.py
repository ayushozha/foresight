import json
import time
from pathlib import Path

import numpy as np

from motion import forecast, stream

# Video, frame, stride, crop origin, radius in source px, manually read centers on half-scale inspection grid.
examples = [
    (
        43,
        35,
        2,
        790,
        316,
        10,
        [
            (44, 48),
            (52, 41),
            (52, 41),
            (59, 36),
            (66, 33),
            (74, 33),
            (80, 36),
            (89, 41),
            (89, 41),
            (95, 46),
            (102, 55),
            (108, 66),
            (115, 78),
            (122, 92),
        ],
    ),
    (
        46,
        72,
        3,
        1020,
        330,
        7,
        [
            (124, 127),
            (120, 125),
            (116, 125),
            (113, 126),
            (110, 129),
            (106, 137),
            (103, 144),
            (100, 152),
            (94, 170),
            (91, 181),
        ],
    ),
    (
        49,
        88,
        3,
        920,
        200,
        8,
        [
            (135, 55),
            (139, 57),
            (143, 62),
            (146, 70),
            (149, 79),
            (151, 88),
            (153, 98),
            (155, 124),
            (158, 156),
            (158, 174),
        ],
    ),
    (
        50,
        58,
        2,
        1030,
        254,
        6,
        [
            (65, 89),
            (78, 76),
            (83, 72),
            (90, 72),
            (90, 72),
            (102, 80),
            (111, 89),
            (117, 99),
            (122, 112),
            (127, 126),
        ],
    ),
    (
        51,
        46,
        2,
        980,
        235,
        6,
        [
            (159, 100),
            (164, 112),
            (169, 130),
            (173, 147),
            (178, 165),
            (181, 158),
            (183, 138),
            (183, 119),
            (183, 121),
            (178, 145),
            (177, 139),
            (174, 129),
            (170, 126),
            (168, 126),
        ],
    ),
    (
        52,
        62,
        2,
        1010,
        244,
        6,
        [
            (82, 111),
            (84, 105),
            (86, 105),
            (88, 106),
            (90, 109),
            (91, 115),
            (93, 127),
            (94, 139),
            (95, 152),
            (98, 135),
            (100, 130),
        ],
    ),
]


def test():
    gain = json.load(open("results/weights.json"))["gain"]
    out = {}
    for n, j, g, x, y, r, coords in examples:
        path = Path("clips/cricket%d.mp4" % n)
        pts = np.array(coords) * 2 + [x, y]
        t = time.perf_counter()
        res = stream(path, pts[0], pts[1], j, g, r, (len(pts) - 1) * g)
        res["latency"] = time.perf_counter() - t
        res["radius"] = r
        res["labels"] = pts.tolist()
        res["source"] = path.with_suffix(".url").read_text()
        res["rows"] = []
        for k in range(2, len(pts)):
            f = forecast(pts[k - 2], pts[k - 1], 1, gain)
            c = next((a for a in res["calls"] if a["due"] == j + k * g), None)

            def err(p):
                return float(np.linalg.norm(p - pts[k]))

            res["rows"].append(
                dict(
                    frame=j + k * g,
                    observed=pts[k].tolist(),
                    fitted=err(f),
                    static=err(pts[k - 1]),
                    linear=err(2 * pts[k - 1] - pts[k - 2]),
                    error=err(c["pred"]) if c else None,
                )
            )
        out[str(n)] = res
        print(
            n,
            res["ms"],
            [round(d["error"]) if d["error"] is not None else "-" for d in res["rows"]],
        )
    Path("results/transfer.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    test()
