"""Read-only score replay; never re-run or replace committed predictions."""

import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv

from livehd_audit import digest, measure
from motionhd import HORIZONS, VARIANTS
from tennisfresh_data import PLAN, ROOT, put, read


def windows():
    return read(PLAN)["windows"]


def predictions(row):
    path = ROOT / (row["key"] + ".predictions.json")
    commit = read(ROOT / "commit.json")
    config = read(ROOT / "freeze.json")
    if (
        commit["freeze"] != digest(ROOT / "freeze.json")
        or commit["outputs"][row["key"]] != digest(path)
        or config["selection"] != digest(PLAN)
    ):
        raise ValueError("Uncommitted input")
    d = read(path)
    if (
        d["details"]["selection"] != digest(PLAN)
        or d["details"]["freeze"] != config["models"]
    ):
        raise ValueError("Selection or model changed")
    return d


def frames(row):
    key = row["key"]
    media = read(ROOT / (key + ".json"))
    path = ROOT / (key + ".mp4")
    details = predictions(row)["details"]
    if (
        digest(path) != media["sha"]
        or media["sha"] != details["video"]
        or media["fps"] != details["fps"]
    ):
        raise ValueError("Video changed")
    start = row["first"] + details["offset"] - media["first"]
    if start < 0:
        raise ValueError("Missing frames")
    cap = cv.VideoCapture(str(path))
    try:
        for _ in range(start):
            if not cap.grab():
                raise ValueError("Lead-in missing")
        for _ in range(row["count"]):
            ok, im = cap.read()
            if not ok:
                raise ValueError("Frame missing")
            yield im
    finally:
        cap.release()


def parse(row, data):
    labels = {
        category["id"]
        for category in data["categories"]
        if category["name"].lower().strip()
        in ("ball", "sports ball", "tennis ball", "tennis_ball")
    }
    if not labels:
        raise ValueError("No recognized ball class")
    by_image = defaultdict(list)
    for mark in data["annotations"]:
        if mark["category_id"] in labels:
            by_image[mark["image_id"]].append(mark["bbox"])
    index = {}
    for im in data["images"]:
        m = re.fullmatch(
            re.escape(row["key"]) + r"-(\d+)\.jpg", Path(im["file_name"]).name
        )
        if not m:
            raise ValueError("Unmatched filename " + im["file_name"])
        i = int(m[1])
        if i in index:
            raise ValueError("Duplicate source frame")
        boxes = by_image[im["id"]]
        points = []
        for x, y, w, h in boxes:
            cx, cy = (x + w / 2) * 1280 / im["width"], (y + h / 2) * 720 / im["height"]
            if not (0 <= cx <= 1280 and 0 <= cy <= 720 and w > 0 and h > 0):
                raise ValueError("Invalid bounding box")
            points.append([cx, cy])
        index[i] = points
    summary = Counter()
    result = []
    for i in range(row["first"], row["first"] + row["count"]):
        p = index.get(i, [])
        if i not in index:
            summary["not_annotated"] += 1
        elif not p:
            summary["no_ball_label"] += 1
        elif len(p) > 1:
            summary["ambiguous"] += 1
        else:
            summary["unique"] += 1
        result.append({"ball": p[0]} if len(p) == 1 else {})
    return result, summary


def reference(row):
    path = ROOT / (row["key"] + ".coco.json")
    if digest(path) != row["labels"]["sha"]:
        raise ValueError("Annotation hash mismatch")
    return parse(row, read(path))[0]


def score():
    counts = defaultdict(Counter)
    routes = defaultdict(Counter)
    records = {}
    coverage = Counter()
    for row in windows():
        pred = predictions(row)
        fps = pred["details"]["fps"]
        labels = reference(row)
        _, n = parse(row, read(ROOT / (row["key"] + ".coco.json")))
        coverage.update(n)
        entry = dict(coverage=n, fps=fps)
        if set(pred["rows"]) != {"baseline", "unified"}:
            raise ValueError("Incomplete predictions")
        for model, vals in pred["rows"].items():
            result = measure(vals, labels, fps, read(PLAN)["radius"])
            counts[model].update(result)
            routes[model].update(r["source"] for r in vals)
            entry[model] = result
        records[row["key"]] = entry
        print(
            row["key"], dict(n), entry["baseline"]["found"], entry["unified"]["found"]
        )
    result = dict(
        before=counts["baseline"],
        after=counts["unified"],
        games=records,
        routes=routes,
        coverage=coverage,
        horizons=HORIZONS,
        variants=VARIANTS,
        source="yonggest/tennis-track-26 COCO and tennis-video-26",
        commit=digest(ROOT / "commit.json"),
        scorer=digest(Path(__file__)),
    )
    put(ROOT / "report.json", result)
    print(dict(counts["baseline"]))
    print(dict(counts["unified"]))


if __name__ == "__main__":
    score()
