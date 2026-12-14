"""Evaluate pre-recorded reference predictions. Never adjust models on this cohort."""

import json
import sys
from collections import Counter
from math import dist
from pathlib import Path

from courthd_labels import FOLDER, labels
from courthd_review import targets
from gsr_predict import bind
from livehd_audit import digest
from motionhd import HORIZONS

MODES = ("report", "literal")
ROOT = Path("results")
RADIUS = 32


def read(path):
    return json.loads(path.read_text())


def evaluate(ref, rows, times, outputs, forecast):
    counts = Counter()
    ends = targets(times)
    for i, (truth, row, pred) in enumerate(zip(ref, rows, outputs, strict=True)):
        if not truth:
            counts["unverified"] += (pred if forecast else pred[0]) is not None
            continue
        if not forecast:
            point = pred[0]
            counts["visible"] += 1
            if point is None:
                counts["missing"] += 1
            elif dist(truth["ball"], point) <= RADIUS:
                counts["found"] += 1
            else:
                counts["wrong"] += 1
            continue
        for j, ms in enumerate(HORIZONS):
            end = ends[i, j]
            if end < 0 or not ref[end]:
                continue
            counts[f"n{ms}"] += 1
            if pred is None:
                counts[f"abstain{ms}"] += 1
            elif (
                row["ball"] is not None
                and dist(truth["ball"], row["ball"]) <= RADIUS
                and dist(pred[j], ref[end]["ball"]) <= RADIUS
            ):
                counts[f"hits{ms}"] += 1
    return counts


def score(method):
    root = ROOT / method
    forecast = method == "tennis_kalman"
    commit = read(root / "commit.json")
    source = read(FOLDER / "commit.json")
    assert (
        commit["freeze"] == digest(root / "freeze.json")
        and commit["files"].keys() == source["files"].keys()
    )
    for name, sha in read(FOLDER / "report_commit.json").items():
        assert digest(FOLDER / name) == sha
    results = {k: {"aggregate": Counter(), "videos": {}} for k in MODES}
    for name, sha in commit["files"].items():
        path = root / (name + ".json")
        raw = FOLDER / path.name
        assert digest(path) == sha and digest(raw) == source["files"][name]
        data = read(raw)
        outputs = read(path)
        if not forecast:
            assert data["shape"] == outputs["size"]
            outputs = outputs["rows"]
        refs = labels(
            FOLDER / (Path(name).stem + "_ball.csv"), data["shape"], len(data["times"])
        )
        for k, ref in zip(MODES, refs[:2], strict=True):
            c = evaluate(ref, data["rows"]["after"], data["times"], outputs, forecast)
            results[k]["videos"][name] = c
            results[k]["aggregate"].update(c)
    for k in MODES:
        d = read(FOLDER / (k + ".json"))["after"]["aggregate"]
        counts = results[k]["aggregate"]
        if forecast:
            for h in HORIZONS:
                assert counts[f"n{h}"] == d["horizons"][str(h)]["eligible"]
        else:
            assert (
                counts["found"] + counts["missing"] + counts["wrong"]
                == d["detection"]["visible"]
            )
        print(k, dict(counts))
    bind(
        root / "scores.json",
        dict(results, script=digest(__file__), commit=digest(root / "commit.json")),
    )


if __name__ == "__main__":
    assert sys.argv[1] in ("tennis_kalman", "tennis_reference")
    score(sys.argv[1])
