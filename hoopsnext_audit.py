"""Lock all clips and pass both known-sport detectors identical continuous streams."""

import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

import hoopsfresh as prior
from hoopsnext import MODEL, BasketballDetector
from hoopsnext_data import COUNT, FPS, IDS, PLAN, ROOT
from livehd import SIZE, Stream
from livehd_audit import digest, measure, save
from rematch_specialist import hoop

SETS = {"heldout": IDS, "regression": prior.SPLIT}
LOCK = ROOT / "freeze.json"
COMMIT = ROOT / "commit.json"
METHODS = ("legacy", "transfer")


class Replay(Stream):
    def __init__(self, method):
        super().__init__(FPS, detector=BasketballDetector())
        self.method = method

    def locate(self, frame, small, original, shift):
        if self.method == "legacy":
            result = hoop(frame)
            if result is not None:
                return (
                    [float(x) * 2.5 for x in result[0]],
                    float(result[1]),
                    "Basketball",
                )
        else:
            factor = np.asarray(SIZE) / original.shape[1::-1]
            result = self.detector.update(original, np.asarray(shift) / factor)
            if result is not None:
                return (
                    (np.array(result[:2]) * factor).tolist(),
                    float(result[2]),
                    "Basketball",
                )
        return None, 0.0, "Basketball"


def folder(i):
    return ROOT / f"basketball-{i}"


def images(i):
    return (
        prior.imgs(i)
        if i in prior.SPLIT
        else [folder(i) / "img" / f"{j:08d}.jpg" for j in range(1, COUNT + 1)]
    )


def labels(i):
    if i in prior.SPLIT:
        return prior.truth(i)
    d = folder(i)
    boxes = np.loadtxt(d / "groundtruth.txt", delimiter=",")
    full, off = [
        np.loadtxt(d / k, delimiter=",").ravel()
        for k in ("full_occlusion.txt", "out_of_view.txt")
    ]
    assert min(len(full), len(off), len(boxes)) >= COUNT
    out = []
    for j, p in enumerate(images(i)):
        height, width = cv.imread(str(p)).shape[:2]
        x, y, w, h = boxes[j]
        out.append(
            {}
            if full[j] or off[j] or min(w, h) <= 0
            else {
                "target": [
                    (x + w * 0.5) * SIZE[0] / width,
                    (y + h * 0.5) * SIZE[1] / height,
                ]
            }
        )
    return out


def seal():
    prior.seal()
    assert json.loads((ROOT / "selection.json").read_text()) == json.loads(
        json.dumps(PLAN)
    )
    assert set(IDS).isdisjoint(prior.SPLIT)
    files = [
        MODEL,
        ROOT / "selection.json",
        prior.LOCK,
        Path("results/rematch/hoop.onnx"),
        Path("results/detection/yolo11n.onnx"),
    ]
    files.extend(
        Path(k + ".py")
        for k in (
            "hoopsnext",
            "hoopsnext_data",
            "hoopsnext_fit",
            "hoopsnext_overlap",
            "hoopsnext_audit",
            "rematch_specialist",
            "sprint_heat",
            "detect",
            "livehd",
            "livehd_audit",
            "motionhd",
        )
    )
    for i in IDS:
        files.extend(images(i))
        files.extend(
            folder(i) / f
            for f in (
                "groundtruth.txt",
                "full_occlusion.txt",
                "out_of_view.txt",
                "nlp.txt",
            )
        )
    for path, expected in json.loads(MODEL.read_text())["shards"].items():
        assert digest(path) == expected
    obj = {str(p): digest(p) for p in files}
    if not LOCK.exists():
        save(LOCK, obj)
    assert json.loads(LOCK.read_text()) == obj


def output(i, method):
    return ROOT / f"{method}-{i}.json"


def run():
    seal()
    hashes = {}
    for ids in SETS.values():
        for i in ids:
            for method in METHODS:
                p = output(i, method)
                if not p.exists():
                    engine = Replay(method)
                    rows = []
                    for f in images(i):
                        o = engine.step(cv.imread(str(f)))
                        r = {k: o[k] for k in ("frame", "ball", "score", "ms")}
                        r["variants"] = (
                            o["forecast"]["variants"] if o["forecast"] else {}
                        )
                        rows.append(r)
                    save(p, rows)
                hashes[str(p)] = digest(p)
                print(i, method, flush=True)
    seal()
    record = {"lock": digest(LOCK), "outputs": hashes}
    if not COMMIT.exists():
        save(COMMIT, record)
    assert json.loads(COMMIT.read_text()) == record


def score():
    seal()
    record = json.loads(COMMIT.read_text())
    assert record["lock"] == digest(LOCK)
    report = {}
    for cohort, ids in SETS.items():
        report[cohort] = {}
        for method in METHODS:
            clips = {}
            total = Counter()
            for i in ids:
                path = output(i, method)
                assert record["outputs"][str(path)] == digest(path)
                rows = json.loads(path.read_text())
                assert [r["frame"] for r in rows] == list(range(len(images(i))))
                clips[str(i)] = measure(rows, labels(i), FPS, 32)
                total.update(clips[str(i)])
            print(cohort, method, total["found"], total["visible"])
            report[cohort][method] = {"clips": clips, "total": total}
    return report


if __name__ == "__main__":
    run()
    save(ROOT / "report.json", score())
