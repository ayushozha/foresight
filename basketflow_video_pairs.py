"""Post-commit matched differences, no tuning or exclusion."""

import json
from collections import Counter
from math import dist

from basketflow_data import labels, save, sets
from basketflow_fit import verify
from basketflow_video import DATA, TEST, order
from basketflow_video_data import COMMIT, FREEZE, VIDEO, fresh


def results():
    verify(FREEZE)
    verify(COMMIT)
    summary = json.loads((VIDEO / "summary.json").read_text())
    stats = {}
    for group in ["game94", *TEST, "orlando"]:
        if group == "game94":
            refs = [[q.tolist()] if q[0] >= 0 else [] for q in fresh("y")]
        elif group == "orlando":
            truth = labels(sets()["orlando"])
            refs = [
                [[x / 1.5, y / 1.5] for x, y, w, h in truth[name]]
                for name, _ in order(group)
            ]
        else:
            refs = [
                list(r.values())
                for r in json.loads((DATA / "labels" / f"{group}.json").read_text())
            ]
        logs = json.loads((VIDEO / f"{group}.json").read_text())
        flags = {}
        for key, rows in logs.items():
            flags[key] = [
                r["ball"] is not None and any(dist(r["ball"], g) <= 32 for g in targets)
                for r, targets in zip(rows, refs, strict=True)
            ]
            assert sum(flags[key]) == summary["sources"][group][key].get("found", 0)
        stats[group] = {}
        for key in ("stream", "patch"):
            paired = Counter()
            for old, new, targets in zip(
                flags[key], flags["temporal"], refs, strict=True
            ):
                if not targets:
                    continue
                paired[
                    "both"
                    if old and new
                    else "lost"
                    if old
                    else "gained"
                    if new
                    else "neither"
                ] += 1
            stats[group][key] = paired
        print(group, stats[group])
    save(VIDEO / "paired.json", stats)


if __name__ == "__main__":
    results()
