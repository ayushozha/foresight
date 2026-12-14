"""Reusable external tennis audit. Score only after original and display commitments."""

import json
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

import numpy as np

import courthd_display as display
import courthd_review as review
from courthd_blind import ENGINES, FOLDER
from gsr_predict import bind
from livehd_audit import digest, measure
from motionhd import HORIZONS, VARIANTS

RADIUS = 32
METRICS = FOLDER / "metric_lock.json"


def metric_lock():
    files = [
        Path(__file__),
        Path("livehd_audit.py"),
        Path("courthd_review.py"),
        FOLDER / "display_lock.json",
    ]
    bind(
        METRICS,
        dict(
            files={str(p): digest(p) for p in files},
            radius=RADIUS,
            horizons=list(HORIZONS),
            variants=list(VARIANTS),
            metric="All labeled matches. Correct start and endpoint. No output counts as miss. Nearest displayed timestamp, ties later.",
        ),
    )


def read(path):
    return json.loads(path.read_text())


def verify(references=False):
    metric_lock()
    display.lock()
    names = review.check()
    seal = read(FOLDER / "display_commit.json")
    commit = digest(FOLDER / "commit.json")
    clocks = {}
    for n in names:
        t = FOLDER / (n + ".pts.json")
        p = FOLDER / (n + ".json")
        clocks[n] = digest(t)
        display.check(read(p), read(t))
        if read(FOLDER / (n + ".sha.json")) != dict(
            predictions=digest(p), timestamps=clocks[n]
        ):
            raise ValueError("Per-video hash mismatch")
    if seal != dict(
        commit=commit, lock=digest(FOLDER / "display_lock.json"), clocks=clocks
    ):
        raise ValueError("Display commit mismatch")
    if references:
        items = read(FOLDER / "references.json")
        files = {
            Path(n).stem + "_" + k + ".csv"
            for n in names
            for k in ("ball", "player", "court")
        }
        if items != dict(commit=commit, files={k: digest(FOLDER / k) for k in files}):
            raise ValueError("Reference commit mismatch")
    return names


def summary(values):
    if not len(values):
        return dict(n=0, mean=None, median=None, p95=None)
    return dict(
        n=len(values),
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
    )


def metrics(count, values, routes):
    visible = count["visible"]
    if (
        visible != count["found"] + count["missing"] + count["wrong"]
        or count["frames"] != count["unlabeled"] + visible
    ):
        raise ValueError("Reference accounting mismatch")
    totals = {
        key: count[key]
        for key in (
            "frames",
            "visible",
            "found",
            "wrong",
            "missing",
            "within8",
            "within16",
            "unlabeled",
            "unverified",
            "high_score",
            "high_score_wrong",
        )
    }
    result = dict(
        detection=totals,
        routes=routes,
        detected_error_px=summary(values["detection"]),
        model_ms=summary(values["ms"]),
        horizons={},
    )
    result["processing_fps"] = 1000 / result["model_ms"]["mean"]
    result["within_30fps_budget"] = int(np.sum(np.array(values["ms"]) <= 1000 / 30))
    for h in HORIZONS:
        n = count[f"n{h}"]
        abstain = count[f"abstain{h}"]
        scored = len(values["both", h])
        bad_start = n - abstain - scored
        if bad_start < 0:
            raise ValueError("Forecast accounting mismatch")
        detail = {}
        for v in VARIANTS:
            hits = count[f"{v}{h}"]
            errors = values[v, h]
            if len(errors) != scored or sum(x <= RADIUS for x in errors) != hits:
                raise ValueError("Measure disagrees with endpoint calculation")
            detail[v] = dict(
                hits=hits, misses=n - hits, endpoint_error_px=summary(errors)
            )
        result["horizons"][str(h)] = dict(
            eligible=n,
            abstain=abstain,
            wrong_start_with_forecast=bad_start,
            scored=scored,
            absolute_timing_error_ms=summary(values["dt", h]),
            variants=detail,
        )
    return result


def evaluate(datasets):
    total = Counter()
    routes = Counter()
    values = defaultdict(list)
    for rows, fps, times, labels in datasets:
        targets = review.targets(times)
        total.update(measure(rows, labels, fps, RADIUS, targets))
        for i, (row, label) in enumerate(zip(rows, labels, strict=True)):
            routes[row["source"]] += 1
            values["ms"].append(row["ms"])
            if row["variants"] and set(row["variants"]) != set(VARIANTS):
                raise ValueError("Missing ablation")
            if not label:
                continue
            if set(label) != {"ball"}:
                raise ValueError("Only unambiguous labels")
            err = None
            if row["ball"] is not None:
                err = dist(row["ball"], label["ball"])
                values["detection"].append(err)
            for j, h in enumerate(HORIZONS):
                k = targets[i, j]
                if k < 0 or not labels[k]:
                    continue
                values["dt", h].append(abs(times[k] - times[i] - h))
                if err is None or err > RADIUS or not row["variants"]:
                    continue
                for v in VARIANTS:
                    values[v, h].append(dist(row["variants"][v][j], labels[k]["ball"]))
    return metrics(total, values, routes)


def report(dataset):
    metrics = {}
    for engine in ENGINES:
        groups = {
            k: (d["rows"][engine], d["fps"], d["times"], labels)
            for k, (d, labels) in dataset.items()
        }
        metrics[engine] = dict(
            aggregate=evaluate(groups.values()),
            videos={n: evaluate([g]) for n, g in groups.items()},
        )
    return metrics


if __name__ == "__main__":
    verify()
    review.join()
    verify(True)
