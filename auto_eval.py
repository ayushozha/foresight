"""Independent reference labels are used only after detections and calls are committed."""

import json
import time

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from detect import ROOT, detect, link, predict


def getframe(v, j):
    v.set(1, j)
    ok, f = v.read()
    if not ok:
        raise ValueError("No frame")
    return cv.resize(f, (1280, 720))


CASES = [
    (1, 10, 5),
    *[(i, 10, 5) for i in [50, 51, 52, 53, 54, 55, 9, 10, 11]],
    *[(i, j, 2) for i, j in enumerate([13, 28, 16, 15, 23, 13, 34], 2)],
    (22, 20, 5),
]


def collect():
    rows = []
    for i, j, gap in CASES:
        v = cv.VideoCapture(f"clips/sport{i}.mp4")
        f0 = getframe(v, j - gap - 1)
        a = getframe(v, j - gap)
        b = getframe(v, j)
        dt = gap / v.get(5)
        p = detect(a, f0)
        begin = time.perf_counter()
        q = detect(b, a)
        for k, target_index in link(p, q, dt):
            q[target_index].update(predict(p[k], q[target_index], dt, 0.5))
        rows.append(
            dict(clip=i, frame=j, seconds=time.perf_counter() - begin, detections=q)
        )
    return rows


if __name__ == "__main__":
    rows = collect()
    with (ROOT / "predictions.json").open("x") as f:
        json.dump(rows, f, indent=2)
    for r in rows:
        print(
            r["clip"],
            len(r["detections"]),
            [
                (round(o["x"]), round(o["y"]), o.get("source", "yolo"), "linear" in o)
                for o in r["detections"]
                if o["kind"] == "ball"
            ],
        )


def refs(i):
    from field import POINTS, TENNIS

    if i == 1:
        target = json.load(open("soccer_marks.json"))["12"]
        return (
            "Soccer",
            [
                (np.array(x), np.array(y) * 1.6)
                for x, y in zip(POINTS[1:21], target[1:21], strict=True)
            ],
            (POINTS[0], np.array(target[0]) * 1.6),
        )
    if i in TENNIS:
        target = json.load(open("tennis_marks.json"))[str(i)][1]
        ball = {51: [371, 193], 52: [398, 130], 54: [495, 229], 55: [210, 215]}.get(i)
        end = {51: [397, 139], 54: [394, 153]}.get(i)
        scale = np.array([3.2, 720 / 224])
        return (
            "Tennis",
            [(x * scale, y * scale) for x, y in zip(TENNIS[i][1], target, strict=True)],
            (np.array(ball) * 2, np.array(end) * 1280 / 720 if end else None)
            if ball
            else None,
        )
    if i in [9, 10, 11]:
        a = json.load(open("basketball_marks.json"))[str(i)]

        def conv(pt):
            return None if pt is None else np.array(pt) * 1280 / 480

        return (
            "Basketball",
            [
                (conv(x), conv(y))
                for x, y in zip(a["start"], a["end"], strict=True)
                if x
            ],
            tuple(map(conv, a["ball"])),
        )
    if i == 22:
        return "Soccer close-up", [], ([576, 400], [600, 412])
    seed = json.load(open(f"results/horizon/sport{i}/seed.json"))
    mark = json.load(open("horizon_labels.json"))["sport" + str(i)][2]
    return (
        "Hoop drill",
        [],
        (
            (np.array(seed["center"]) - [155, 0]) * [1280 / 650, 720 / 540],
            (np.array(mark) * 3 - [155, 0]) * [1280 / 650, 720 / 540],
        ),
    )


def summarize():
    import hashlib

    path = ROOT / "predictions.json"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "0de83402b809d62ed29c2406b1603f5c12ef2edcc2637108f88fdb7d7fe101f1"
    )
    summary = {}
    for row in json.loads(path.read_text()):
        sport, players, ball = refs(row["clip"])
        for kind, labels in [("person", players), ("ball", [ball] if ball else [])]:
            if not labels:
                continue
            key = sport + " " + kind
            rec = summary.setdefault(
                key,
                dict(
                    sport=sport,
                    kind=kind,
                    targets=0,
                    found=0,
                    extra=0,
                    eligible=0,
                    errors=[],
                    baseline=[],
                    clips=[],
                ),
            )
            rec["clips"].append(row["clip"])
            objects = [x for x in row["detections"] if x["kind"] == kind]
            rec["targets"] += len(labels)
            rec["eligible"] += sum(y is not None for _, y in labels)
            rec["extra"] += len(objects)
            if not objects:
                continue
            cost = np.array(
                [
                    [
                        np.linalg.norm(np.subtract(a, [x["x"], x["y"]]))
                        for a, b in labels
                    ]
                    for x in objects
                ]
            )
            cost[cost > 32] = 1e6
            for k, target_index in zip(*linear_sum_assignment(cost), strict=True):
                if cost[k, target_index] > 32:
                    continue
                rec["extra"] -= 1
                rec["found"] += 1
                y = labels[target_index][1]
                o = objects[k]
                if y is not None and "derived" in o:
                    rec["errors"].append(
                        round(float(np.linalg.norm(o["derived"] - np.array(y))), 2)
                    )
                    rec["baseline"].append(
                        round(float(np.linalg.norm(o["linear"] - np.array(y))), 2)
                    )
    return list(summary.values())
