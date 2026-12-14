"""Full replay comparison. No scoring until all presented frames are committed."""

from collections import Counter
from math import dist
from pathlib import Path

import numpy as np

from courthd_coverage import RADIUS, verify
from courthd_labels import labels
from tennis_tracknet import CHECKPOINT, FOLDER, ROOT, SHA, digest, read, seal


def tally(rows, reference):
    totals = Counter(visible=0, found=0, wrong=0, missing=0)
    emitted = []
    for i, (r, ref) in enumerate(zip(rows, reference, strict=True)):
        point = r["ball"]
        if r["frame"] != i or (i < 2 and point is not None):
            raise ValueError("Invalid index or causality violation")
        if point is not None and (len(point) != 2 or not np.isfinite(point).all()):
            raise ValueError("Invalid output")
        if not ref:
            continue
        totals["visible"] += 1
        if point is None:
            totals["missing"] += 1
        else:
            totals["found" if dist(point, ref["ball"]) <= RADIUS else "wrong"] += 1
            emitted.append(np.subtract(point, ref["ball"]))
    if (
        totals["visible"] != sum(bool(ref) for ref in reference)
        or totals["visible"] != totals["missing"] + totals["found"] + totals["wrong"]
    ):
        raise ValueError("Invalid accounting")
    if (
        int(
            np.sum(np.linalg.norm(np.asarray(emitted).reshape(-1, 2), axis=1) <= RADIUS)
        )
        != totals["found"]
    ):
        raise ValueError("Independent tally failed")
    return totals


def score():
    plan = read(ROOT / "freeze.json")
    commit = ROOT / "commit.json"
    seal_path = ROOT / "scores.json"
    policy = read(FOLDER / "label_policy.json")
    display = read(FOLDER / "display_commit.json")
    if (
        digest(CHECKPOINT) != plan["sha256"]
        or plan["sha256"] != SHA
        or plan["code"] != digest(Path("tennis_tracknet.py"))
    ):
        raise ValueError("Changed TrackNet model or replay code")
    if plan["clocks"] != display["clocks"] or read(commit) != dict(
        freeze=digest(ROOT / "freeze.json"),
        outputs={k: digest(ROOT / (k + ".json")) for k in plan["videos"]},
    ):
        raise ValueError("Prediction hash mismatch")
    names = verify(True)
    if set(names) != set(plan["videos"]) or policy["files"][
        "courthd_labels.py"
    ] != digest(Path("courthd_labels.py")):
        raise ValueError("Label policy or selection changed")
    groups = {"literal": {}, "report": {}}
    for name in names:
        rows = read(ROOT / (name + ".json"))
        n = len(read(FOLDER / (name + ".pts.json"))["pts"])
        data = read(FOLDER / (name + ".json"))
        if len(rows) != n:
            raise ValueError("Missing predictions")
        active, literal, info = labels(
            FOLDER / (Path(name).stem + "_ball.csv"), data["shape"], n
        )
        if policy["videos"][name] != info:
            raise ValueError("Reference policy drift")
        for key, reference in [("report", active), ("literal", literal)]:
            groups[key][name] = tally(rows, reference)
    summary = dict(commit=digest(commit))
    for key, values in groups.items():
        counts = Counter()
        for row in values.values():
            counts.update(row)
        if (
            counts["visible"]
            != read(FOLDER / (key + ".json"))["after"]["aggregate"]["detection"][
                "visible"
            ]
        ):
            raise ValueError("Denominator mismatch")
        summary[key] = dict(aggregate=counts)
    seal(
        ROOT / "details.json",
        dict(
            videos=groups,
            commit=summary["commit"],
            labels=digest(FOLDER / "label_policy.json"),
            scorer=digest(Path(__file__)),
        ),
    )
    if not seal_path.exists():
        temp = ROOT / "scores.pending"
        seal(temp, summary)
        temp.rename(seal_path)
    if read(seal_path) != summary:
        raise ValueError("Existing report mismatch")
    print(summary)


if __name__ == "__main__":
    score()
