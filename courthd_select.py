"""Select a deployment checkpoint on development games only."""

import json
from collections import Counter
from math import dist
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort

from court_temporal import CourtDetector
from courthd import DEV, ROOT, STEPS, TRAIN, MatchDetector, clips, sequence
from gsr_predict import bind
from livehd_audit import digest

PROVIDERS = (
    [
        (
            "CoreMLExecutionProvider",
            dict(ModelFormat="NeuralNetwork", MLComputeUnits="CPUAndNeuralEngine"),
        ),
        "CPUExecutionProvider",
    ]
    if "CoreMLExecutionProvider" in ort.get_available_providers()
    else ["CPUExecutionProvider"]
)


def seal():
    paths = [
        Path(p)
        for p in [
            "courthd.py",
            "courthd_train.py",
            "courthd_data.py",
            "courthd_select.py",
            "court_train.py",
            "court_temporal.py",
            "cricketfinal_train.py",
            "ballhd.py",
        ]
    ]
    paths.append(ROOT / "plan.json")
    for group in (TRAIN, DEV):
        for name, names in clips(group):
            paths.append(ROOT / name / "Label.csv")
            paths.extend(ROOT / k for k in names)
    bind(ROOT / "training.json", {str(p): digest(p) for p in paths})


def evaluate(detector):
    total = Counter()
    hist = []
    by = {}
    for name, names in clips(DEV):
        detector.reset()
        scores = Counter()
        for im, p in sequence(name, names):
            start = perf_counter()
            q = detector.update(im, shift=(0, 0))
            hist.append(1000 * (perf_counter() - start))
            if min(p) < 0:
                scores["unknown"] += 1
                scores["unverified"] += int(q is not None)
            else:
                scores["visible"] += 1
                if q is None:
                    scores["missing"] += 1
                else:
                    err = dist(q[:2], p)
                    scores["found" if err <= 32 else "wrong"] += 1
                    scores["tight"] += int(err <= 8)
        by[name] = scores
        total.update(scores)
    return dict(total=total, clips=by, ms=np.percentile(hist, [50, 95]).tolist())


def choose():
    seal()
    candidates = {
        f"model-{n}.onnx": MatchDetector(ROOT / f"model-{n}.onnx", PROVIDERS)
        for n in STEPS
    }
    other = ROOT.parent / "court"
    for stage in ("initial", "expanded"):
        path = other / (stage + ".json")
        if path.exists():
            name = json.loads(path.read_text())["winner"]
            candidates["../court/" + name] = CourtDetector(other / name)
    scores = {}
    for name, m in candidates.items():
        scores[name] = evaluate(m)
        print(name, scores[name]["total"], scores[name]["ms"], flush=True)

    def rank(name):
        t = scores[name]["total"]
        return t["found"], t["tight"], -t["unverified"]

    winner = max(scores, key=rank)
    bind(
        ROOT / "selection.json",
        dict(
            winner=winner,
            training=digest(ROOT / "training.json"),
            models={n: digest(ROOT / n) for n in candidates},
            providers=ort.get_available_providers(),
            scores=scores,
        ),
    )
    print("selected", winner, flush=True)


if __name__ == "__main__":
    choose()
