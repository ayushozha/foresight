"""Auditable paired replay. Only tuning stage consumes train/dev labels."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from basketflow_data import ROOT, digest, labels, save, sets
from basketflow_fit import FROZEN, load, verify
from basketflow_patch import PatchDetector
from basketflow_patch_fit import LOCK
from basketflow_temporal import CONFIG, TemporalDetector, observe
from basketflow_video_data import COMMIT, FREEZE, LENGTH, SELECT, VIDEO, fresh, stage
from hoopsfast import AcceleratedBasketballDetector
from livehd_audit import measure
from motionfinal import WEIGHTS, Predictor
from sprint_data import sequence
from sprint_motion import movement

DATA = ROOT.parent / "livehd"
DEV = ROOT.parent / "sprint/data/train-basket-5-1.npz"
TEST = [f"basket-{i}" for i in range(1, 6)]
MODELS = {
    "stream": AcceleratedBasketballDetector,
    "patch": PatchDetector,
    "temporal": TemporalDetector,
}


def order(split):
    groups = defaultdict(dict)
    for name in sets()[split]:
        seq, idx = name.split("_png.")[0].rsplit("-", 1)
        groups[seq][int(idx)] = name
    assert sum(map(len, groups.values())) == len(sets()[split])
    for group in groups.values():
        prev = -100
        for idx, name in sorted(group.items()):
            yield name, idx - prev > 5
            prev = idx


def tiny(frame):
    return cv.resize(frame, (512, 288)) if frame.shape[:2] != (288, 512) else frame


def motion(prev, current):
    return np.zeros(2) if prev is None else np.array(movement(prev, current))


def train():
    verify(FROZEN)
    verify(LOCK)
    models = {str(k): TemporalDetector(k) for k in (0.35, 0.65, 0.9)}
    base = AcceleratedBasketballDetector()
    cache = load(sets()["dev"])

    def nba():
        truth = labels(sets()["dev"])
        for name, reset in order("dev"):
            item = cache[name]
            rows = np.asarray(item["rows"]).reshape(-1, 6)
            im = cv.imread(str(ROOT / name))
            yield im, reset, truth[name], rows, item["n"], np.asarray(item["attrs"])

    def shard():
        images, targets = sequence(DEV)
        for i, (im, q) in enumerate(zip(images, targets, strict=True)):
            yield (
                im[..., ::-1].copy(),
                i == 0,
                [q] if q[0] >= 0 else [],
                None,
                None,
                None,
            )

    from basketflow_patch import describe, probability

    stats = {}
    for group, src in [("tracknet5", shard), ("nba", nba)]:
        counts = defaultdict(Counter)
        prev = None
        for im, reset, refs, rows, n, attrs in src():
            if reset:
                prev = None
                for m in (base, *models.values()):
                    m.reset()
            current = tiny(im)
            size = np.array(im.shape[1::-1])
            shift = motion(prev, current) * size / [512, 288]
            prev = current
            first = next(iter(models.values()))
            if rows is None:
                rows, n, p = observe(first, im)
            else:
                p = probability(first.patch, describe(im, rows, attrs))
            outputs = {"stream": base.choose(im, rows[:n], shift)}
            outputs.update(
                {k: m.track(im, rows, n, p, shift) for k, m in models.items()}
            )
            for k, v in outputs.items():
                c = counts[k]
                c["frames"] += 1
                if not refs:
                    c["unverified"] += int(v is not None)
                    continue
                c["visible"] += 1
                hit = v is not None and any(
                    np.linalg.norm(
                        (np.asarray(v[:2]) - np.asarray(q[:2])) * [1280, 720] / size
                    )
                    <= 32
                    for q in refs
                )
                c["found" if hit else "missing" if v is None else "wrong"] += 1
        stats[group] = counts

    def objective(k):
        return sum(s[k]["found"] / s[k]["visible"] for s in stats.values())

    best = max(models, key=objective)
    print(stats, best, flush=True)
    save(CONFIG, {"strength": float(best), "development": stats})


def freeze():
    verify(FROZEN)
    verify(LOCK)
    names = [
        CONFIG,
        SELECT,
        LOCK,
        WEIGHTS,
        DEV,
        *[
            Path(x + ".py")
            for x in (
                "basketflow_video",
                "basketflow_video_data",
                "basketflow_temporal",
                "sprint_motion",
                "motionfinal",
                "motionhd",
                "livehd_audit",
                "livehd",
                "sprint_data",
            )
        ],
    ]
    save(FREEZE, {str(p): digest(p) for p in names})


def replay():
    for lock in [FREEZE, FROZEN, LOCK]:
        verify(lock)
    paths = [
        *(VIDEO / f"x_{i:03d}.npy" for i in range(0, LENGTH, 3)),
        *(DATA / k / "frames.npy" for k in TEST),
        *(ROOT / n for n in sets()["orlando"]),
    ]
    save(VIDEO / "inputs.json", {str(p): digest(p) for p in paths})
    models = {k: M() for k, M in MODELS.items()}
    assert all(m.accelerated for m in models.values())

    def source(group):
        if group == "orlando":
            for path, reset in order(group):
                yield cv.imread(str(ROOT / path)), reset
        else:
            frames = (
                fresh("x")
                if group == "game94"
                else np.load(DATA / group / "frames.npy", mmap_mode="r")
            )
            assert len(frames) == (LENGTH if group == "game94" else 100)
            for i, im in enumerate(frames):
                yield im, i == 0

    files = [FREEZE, VIDEO / "inputs.json"]
    for group in ["game94", *TEST, "orlando"]:
        result = {k: [] for k in models}
        for i, (im, reset) in enumerate(source(group)):
            if reset:
                prev = None
                for m in models.values():
                    m.reset()
                forecast = {k: Predictor(30) for k in models}
            current = tiny(im)
            shift = motion(prev, current)
            prev = current
            size = np.array(im.shape[1::-1])
            keys = list(models)
            j = i % len(keys)
            for key in keys[j:] + keys[:j]:
                t = perf_counter()
                out = models[key].update(im, shift * size / [512, 288])
                elapsed = (perf_counter() - t) * 1000
                point = (
                    None
                    if out is None
                    else (np.asarray(out[:2]) * [1280, 720] / size).tolist()
                )
                score = 0.0 if out is None else float(out[2])
                pred = (
                    forecast[key].update(point, shift=shift * 2.5, confidence=score)
                    if group != "orlando"
                    else None
                )
                result[key].append(
                    {
                        "ball": point,
                        "ms": elapsed,
                        "score": score,
                        "variants": pred["variants"] if pred else None,
                    }
                )
        path = VIDEO / f"{group}.json"
        save(path, result)
        files.append(path)
        print("committed", group, flush=True)
    for lock in [FREEZE, FROZEN, LOCK, VIDEO / "inputs.json"]:
        verify(lock)
    save(COMMIT, {str(p): digest(p) for p in files})


def calculate():
    for lock in [FREEZE, FROZEN, LOCK, COMMIT]:
        verify(lock)
    stage("y")
    truth = labels(sets()["orlando"])
    visits = {}
    counts = defaultdict(lambda: defaultdict(Counter))
    times = defaultdict(lambda: defaultdict(list))
    for group in ["game94", *TEST, "orlando"]:
        if group == "game94":
            refs = [{1: q.tolist()} if q[0] >= 0 else {} for q in fresh("y")]
        elif group == "orlando":
            refs = [
                {j: [x / 1.5, y / 1.5] for j, (x, y, w, h) in enumerate(truth[name])}
                for name, _ in order(group)
            ]
        else:
            refs = json.loads((DATA / "labels" / f"{group}.json").read_text())
        rows = json.loads((VIDEO / f"{group}.json").read_text())
        corpus = "repeat" if group in TEST else group
        visits[group] = {}
        for k, v in rows.items():
            c = measure(
                v,
                refs,
                30,
                32,
                targets=np.full((len(v), 5), -1) if group == "orlando" else None,
            )
            visits[group][k] = c
            counts[corpus][k].update(c)
            times[corpus][k].extend(r["ms"] for r in v)
    for corpus, summary in counts.items():
        for k, c in summary.items():
            c["ms_p50_p95"] = np.percentile(times[corpus][k], [50, 95]).tolist()
            print(
                corpus,
                k,
                *[
                    c[s]
                    for s in [
                        "frames",
                        "visible",
                        "found",
                        "wrong",
                        "missing",
                        "both100",
                        "n100",
                        "both500",
                        "n500",
                        "ms_p50_p95",
                    ]
                ],
            )
    save(VIDEO / "summary.json", {"sources": visits, "all": counts})


if __name__ == "__main__":
    cv.setNumThreads(1)
    if sys.argv[1] == "dev":
        train()
    elif sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "replay":
        replay()
    elif sys.argv[1] == "score":
        calculate()
