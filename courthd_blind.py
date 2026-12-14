"""Run every external video before accessing the newly reserved reference CSVs."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from courthd import ROOT
from courthd_select import seal
from gsr_predict import bind
from impact_stream import HDStream, ImpactStream
from livehd_audit import digest, save
from multisport_audit import DEST, lock

ENGINES = {"before": ImpactStream, "after": HDStream}
FOLDER = ROOT / "blind"


def freeze():
    FOLDER.mkdir(exist_ok=True)
    lock()
    seal()
    cfg = json.loads((ROOT / "selection.json").read_text())
    assert cfg["training"] == digest(ROOT / "training.json")
    assert all(digest(ROOT / p) == v for p, v in cfg["models"].items())
    plan = json.loads((ROOT / "plan.json").read_text())
    videos = json.loads((ROOT / "videos.json").read_text())
    assert sorted(videos) == plan["unseen"]
    assert all(digest(ROOT / k) == v for k, v in videos.items())
    paths = [
        Path(__file__),
        DEST / "freeze.json",
        ROOT / "selection.json",
        ROOT / "videos.json",
        ROOT / "plan.json",
    ]
    paths.extend(
        Path(n)
        for n in (
            "impact_stream.py",
            "ballpaths.py",
            "motionimpact.py",
            "hoopsfast.py",
            "results/motionimpact/model.json",
            "results/ballpaths/freeze.json",
        )
    )
    assert all(
        digest(k) == v for k, v in json.loads(paths[-1].read_text())["sha256"].items()
    )
    bind(
        FOLDER / "freeze.json",
        dict(
            files={str(p): digest(p) for p in paths},
            models=list(ENGINES),
            videos=videos,
        ),
    )
    return plan["unseen"]


def record(row):
    d = {
        k: row[k]
        for k in (
            "frame",
            "ball",
            "source",
            "score",
            "scene",
            "players",
            "field",
            "shift",
            "ms",
        )
    }
    d["variants"] = row["forecast"]["variants"] if row["forecast"] else {}
    return d


def predict(name):
    cap = cv.VideoCapture(str(ROOT / name))
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        assert 1 <= fps <= 240 and count > 0
        streams = {k: make(fps) for k, make in ENGINES.items()}
        rows = {k: [] for k in streams}
        times = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            times.append(cap.get(cv.CAP_PROP_POS_MSEC))
            shape = im.shape[:2]
            for k in list(streams)[:: (1 if len(times) % 2 else -1)]:
                out = record(streams[k].step(im.copy()))
                assert out["frame"] == len(times) - 1
                rows[k].append(out)
        assert len(times) == count
        if not np.all(np.diff(times) > 0):
            raise ValueError("Non-monotonic timestamps")
        print(name, count, shape, fps, flush=True)
        return dict(name=name, rows=rows, shape=shape, fps=fps, times=times)
    finally:
        cap.release()


def run():
    videos = freeze()
    files = {}
    for name in videos:
        path = FOLDER / (name + ".json")
        if not path.exists():
            save(path, predict(name))
        files[name] = digest(path)
    freeze()
    bind(
        FOLDER / "commit.json", dict(freeze=digest(FOLDER / "freeze.json"), files=files)
    )


if __name__ == "__main__":
    run()
