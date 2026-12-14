"""Paired, stream-level automatic basketball regression with CoreML on and off."""

import hashlib
import inspect
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import onnxruntime as ort
from flask import Flask

import hoopsnext_audit as old
import multisport_audit
from hoopsfast import AcceleratedBasketballDetector
from hoopsnext import BasketballDetector
from livehd_audit import digest, save
from livehd_web import engine_type
from multisport import MultiSport

ROOT = Path("results/hoopsauto")
LOCK = ROOT / "freeze.json"
COMMIT = ROOT / "commit.json"
METHODS = ("multi", "fastmulti")
SETS = {"repeat16": old.IDS, "repeat4": old.prior.SPLIT}
IDS = tuple(i for s in SETS.values() for i in s)
app = Flask(__name__)


def seal():
    old.seal()
    multisport_audit.lock()
    ROOT.mkdir(exist_ok=True)
    files = [
        Path(__file__),
        Path("hoopsfast.py"),
        old.LOCK,
        multisport_audit.DEST / "freeze.json",
    ]
    freeze = {
        "files": {str(p): digest(p) for p in files},
        "factory": hashlib.sha256(inspect.getsource(engine_type).encode()).hexdigest(),
        "methods": list(METHODS),
        "versions": [cv.__version__, np.__version__, ort.__version__],
        "fps_nominal": old.FPS,
        "counts": {str(i): len(old.images(i)) for i in IDS},
        "radius": 32,
        "policy": "Repeat all 16 and 4 sequences without sport hint, cold start each. One JPEG decode and matching frame copies. Alternate invocation order by frame. No tuning. Use livehd_audit.measure for every frame, preserving all failures. Compare localization and forecast disagreements in 1280x720 pixels.",
    }
    if not LOCK.exists():
        save(LOCK, freeze)
    assert json.loads(LOCK.read_text()) == freeze


def output(i):
    return ROOT / f"pair-{i}.json"


def engine(key):
    with app.test_request_context("/live/run?model=" + key):
        stream = engine_type()(old.FPS)
    assert type(stream) is MultiSport
    basket = stream.by_sport["basket"]
    if key == "multi":
        assert type(basket) is BasketballDetector
    else:
        assert isinstance(basket, AcceleratedBasketballDetector) and basket.accelerated
    return stream


def pair(i):
    streams = {}
    init = {}
    for k in METHODS:
        t = perf_counter()
        streams[k] = engine(k)
        init[k] = 1000 * (perf_counter() - t)
    a, b = [streams[k].by_sport["basket"] for k in METHODS]
    np.testing.assert_array_equal(a.coef, b.coef)
    providers = [m.get_providers() for m in (b.specialist, b.general)]
    records = {k: [] for k in METHODS}
    shapes = []
    fingerprints = []
    for n, p in enumerate(old.images(i)):
        im = cv.imread(str(p))
        assert im is not None
        fingerprints.append(hashlib.sha256(im).hexdigest())
        shapes.append(list(im.shape[:2]))
        for key in METHODS if n % 2 == 0 else METHODS[::-1]:
            row = streams[key].step(im.copy())
            assert row["frame"] == n
            record = {
                k: row[k]
                for k in ("frame", "source", "ball", "score", "shift", "state", "ms")
            }
            record["variants"] = row["forecast"]["variants"] if row["forecast"] else {}
            records[key].append(record)
    return {
        "freeze": digest(LOCK),
        "providers": providers,
        "init_ms": init,
        "shapes": shapes,
        "fingerprints": fingerprints,
        "runs": records,
    }


def run():
    seal()
    for i in IDS:
        p = output(i)
        if not p.exists():
            save(p, pair(i))
        print(i, len(old.images(i)), flush=True)
    seal()
    record = {
        "freeze": digest(LOCK),
        "outputs": {str(i): digest(output(i)) for i in IDS},
    }
    if not COMMIT.exists():
        save(COMMIT, record)
    assert json.loads(COMMIT.read_text()) == record


if __name__ == "__main__":
    run()
