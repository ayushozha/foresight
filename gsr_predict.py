"""Seal each predictor and forecast on the complete selection without label access."""

import json
import time
import zlib

import cv2 as cv

from broadcast_stream import BroadcastStream
from gsr_stage import ROOT, selection
from livehd import Stream
from livehd_audit import LOCK, digest, manifest, save


def bind(path, data):
    if not path.exists():
        save(path, data)
    if json.loads(path.read_text()) != data:
        raise ValueError(f"Changed inputs: {path}")


def freeze():
    weights = ROOT.parent / "ballnext/freeze.json"
    assert manifest() == json.loads(LOCK.read_text())
    for path, sha in json.loads(weights.read_text())["sha256"].items():
        assert digest(path) == sha, path
    paths = [
        LOCK,
        weights,
        "broadcast_stream.py",
        "gsr_predict.py",
        "gsr_stage.py",
        ROOT / "selection.json",
        ROOT / "index.bin",
        ROOT / "url.txt",
    ]
    bind(ROOT / "freeze.json", {str(p): digest(p) for p in paths})


def predict(sequence, paths, fps):
    output = ROOT / sequence / "predictions.json"
    if not output.exists():
        engines = {"original": Stream(fps), "broadcast": BroadcastStream(fps)}
        pairs = []
        for p in paths:
            image = cv.imread(str(p))
            if image is None:
                raise ValueError(p)
            rows = {}
            for name, model in engines.items():
                o = model.step(image)
                rows[name] = dict(
                    ball=o["ball"],
                    shift=o["shift"],
                    score=o["score"],
                    state=o["state"],
                    ms=o["ms"],
                    people=model.people,
                    variants=o["forecast"]["variants"] if o["forecast"] else {},
                )
            pairs.append(rows)
        save(output, dict(freeze=digest(ROOT / "freeze.json"), rows=pairs))
    d = json.loads(output.read_text())
    assert d["freeze"] == digest(ROOT / "freeze.json") and len(d["rows"]) == len(paths)
    return digest(output)


def run():
    z, plan = selection()
    freeze()
    commits = {}
    for s in plan["sequences"]:
        names = [
            f"{s}/img1/{i:06d}.jpg" for i in range(plan["first"], plan["last"] + 1)
        ]
        paths = [ROOT / n for n in names]
        while not all(p.is_file() for p in paths):
            time.sleep(12)
        for p, n in zip(paths, names, strict=True):
            assert zlib.crc32(p.read_bytes()) == z.getinfo(n).CRC, n
        lock = ROOT / s / "inputs.json"
        bind(lock, {n: digest(ROOT / n) for n in names})
        commits[s] = dict(
            inputs=digest(lock), predictions=predict(s, paths, plan["fps"])
        )
        print(s, "committed", flush=True)
    freeze()
    bind(ROOT / "commit.json", commits)


if __name__ == "__main__":
    run()
