"""Join external CSV by exact zero-based frame identifiers after both engine commits."""

import csv
import re
from math import dist
from pathlib import Path

from courthd_coverage import FOLDER, METRICS, RADIUS, bind, digest, read, report, verify


def labels(file, shape, count):
    h, w = shape
    literal = [{} for _ in range(count)]
    active = [{} for _ in range(count)]
    corner = []
    away = []
    with file.open(encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != ["frame", "ball_x", "ball_y"]:
            raise ValueError("Unexpected CSV header")
        for r in rows:
            m = re.fullmatch(r"frame_(\d+)", r["frame"])
            if not m:
                raise ValueError("Invalid frame ID")
            k = int(m[1])
            if k >= count or literal[k]:
                raise ValueError("Bad or duplicate frame ID")
            x, y = float(r["ball_x"]) * 1280 / w, float(r["ball_y"]) * 720 / h
            if not (0 <= x <= 1280 and 0 <= y <= 720):
                raise ValueError("Out-of-bounds point")
            literal[k] = dict(ball=[x, y])
            d = dist((x, y), (1280, 0))
            if d <= RADIUS:
                corner.append(d)
            else:
                active[k] = literal[k]
                away.append(d)
    return (
        active,
        literal,
        dict(
            displayed=count,
            noncorner=len(away),
            corner=len(corner),
            missing=[i for i, r in enumerate(literal) if not r],
            closest_noncorner=min(away, default=None),
            farthest_corner=max(corner, default=None),
        ),
    )


def run():
    names = verify(True)
    inputs = {}
    raw = {}
    details = {}
    for n in names:
        d = read(FOLDER / (n + ".json"))
        if d["name"] != n:
            raise ValueError("Wrong clip name")
        active, literal, info = labels(
            FOLDER / (Path(n).stem + "_ball.csv"), d["shape"], len(d["times"])
        )
        details[n] = info
        inputs[n] = (d, active)
        raw[n] = (d, literal)
    audit = report(inputs)
    complete = report(raw)
    for mode in ("before", "after"):
        for label, summary in [("noncorner", audit), ("literal", complete)]:
            print(mode, label, summary[mode]["aggregate"]["detection"])
    hashes = {
        p.name: digest(p)
        for p in (
            Path(__file__),
            FOLDER / "references.json",
            METRICS,
            FOLDER / "display_commit.json",
        )
    }
    bind(
        FOLDER / "label_policy.json",
        dict(
            files=hashes,
            policy="Zero-based CSV frame ID. The upper-right cluster within 32 normalized pixels of (1280,0) is interpreted as unavailable. This interpretation is inferred, not guaranteed by the publisher. literal.json scores those coordinates too. All clocks and frames preserved.",
            videos=details,
        ),
    )
    bind(FOLDER / "literal.json", complete)
    bind(FOLDER / "report.json", audit)
    bind(
        FOLDER / "report_commit.json",
        {
            n: digest(FOLDER / n)
            for n in ["report.json", "literal.json", "label_policy.json"]
        },
    )


if __name__ == "__main__":
    run()
