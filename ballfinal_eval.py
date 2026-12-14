"""Independent paired localization evaluation. Keep the second reserve per league untouched."""

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from ballfinal import detector
from ballfinal_data import PLAN, PREVIOUS, ROOT, jobs, path_of, source

LOCK = ROOT / "freeze.json"
DEV = ROOT / "development.json"
PRED = ROOT / "predictions.json"
CANDIDATES = tuple(
    f"{kind}:{run}"
    for run in ("first", "expanded")
    for kind in ("boxes", "hybrid", "joint")
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict(group, names):
    if group not in ("dev", "test"):
        raise ValueError(group)
    catalog = source.inventory()
    methods = {name: detector(name) for name in names}
    out = []
    for _, game, key in jobs(group):
        raw = path_of(key).read_bytes()
        if not source.checksum(raw, catalog[key]):
            raise ValueError(key)
        image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
        h, w = image.shape[:2]
        rows = {}
        for name, m in methods.items():
            m.reset()
            t = time.perf_counter()
            got = m.update(image)
            dt = (time.perf_counter() - t) * 1000
            rows[name] = {
                "position": None
                if got is None
                else [got[0] * 1280 / w, got[1] * 720 / h],
                "confidence": None if got is None else got[2],
                "ms": dt,
            }
        out.append({"game": game, "path": key, "size": [w, h], "methods": rows})
    return out


def measure(group, records):
    assert sorted((r["game"], r["path"]) for r in records) == sorted(
        (m, p) for _, m, p in jobs(group)
    )
    selected = {r["path"] for r in records}
    annotations = {
        i["filepath"]: i["ground_truth"]["detections"]
        for i in source.samples()
        if i["filepath"] in selected
    }
    games = sorted({r["game"] for r in records})
    sample = np.random.default_rng(520).integers(len(games), size=(10000, len(games)))
    first = None
    summary = {}
    for name in records[0]["methods"]:
        game_stats = defaultdict(Counter)
        times = []
        for row in records:
            truth = []
            for box in annotations[row["path"]]:
                if box["label"] == "Ball":
                    x, y, w, h = box["bounding_box"]
                    truth.append([(x + w / 2) * 1280, (y + h / 2) * 720])
            row["centers"] = truth
            counts = game_stats[row["game"]]
            counts["frames"] += 1
            prediction = row["methods"][name]
            pred = prediction["position"]
            times.append(prediction["ms"])
            if not truth:
                counts["unlabeled"] += 1
                counts["unverified"] += int(pred is not None)
                continue
            counts["labeled"] += 1
            if pred is None:
                counts["missing"] += 1
                continue
            d = float(np.linalg.norm(np.array(truth) - pred, axis=1).min())
            prediction["distance"] = d
            for radius in (8, 16, 32):
                counts[f"hit{radius}"] += int(d <= radius)
            counts["wrong"] += int(d > 32)
        total = sum(game_stats.values(), Counter())
        assert total["labeled"] == total["hit32"] + total["missing"] + total["wrong"]
        pairs = np.array(
            [[game_stats[g]["hit32"], game_stats[g]["labeled"]] for g in games]
        )
        sampled = pairs[sample].sum(1)
        hits = sampled[sampled[:, 1] > 0, 0] / sampled[sampled[:, 1] > 0, 1]
        if first is None:
            first = hits
        summary[name] = {
            "total": dict(total),
            "games": game_stats,
            "latency_ms_p50_p95": np.percentile(times, [50, 95]).tolist(),
            "cluster_ci_95": np.percentile(hits, [2.5, 97.5]).tolist(),
            "delta_ci_95": np.percentile(hits - first, [2.5, 97.5]).tolist(),
        }
        print(
            name,
            summary[name]["total"],
            summary[name]["latency_ms_p50_p95"],
            flush=True,
        )
    return {"group": group, "summary": summary, "rows": records}


def choose(results):
    def key(name):
        metrics = results[name]
        t = Counter(metrics["total"])
        return (
            t["hit32"],
            t["hit8"],
            -t["unverified"],
            -metrics["latency_ms_p50_p95"][0],
        )

    return max(CANDIDATES, key=key)


def develop():
    if LOCK.exists():
        raise ValueError("The selection has already been frozen")
    data = measure("dev", predict("dev", ["base", *CANDIDATES]))
    data["chosen"] = choose(data["summary"])
    DEV.write_text(json.dumps(data, indent=1))


def freeze():
    dev = json.loads(DEV.read_text())
    name = choose(dev["summary"])
    assert name == dev["chosen"] and set(dev["summary"]) == {"base", *CANDIDATES}
    assert sorted(r["path"] for r in dev["rows"]) == sorted(
        p for _, _, p in jobs("dev")
    )
    assert not PRED.exists()
    config = json.loads(PLAN.read_text())
    old = json.loads((PREVIOUS / "plan.json").read_text())["split"]
    assert list(config["test"]) == list(old["reserve"])[::2]
    assert len({i["league"] for i in config["test"].values()}) == 6
    training = {p for _, _, p in jobs("train")}
    additional = set(json.loads(PLAN.read_text())["train_replay"])
    excluded = {p for k in ("dev", "test", "reserve") for _, _, p in source.jobs(k)}
    assert not (training | additional) & excluded
    files = [
        PLAN,
        PREVIOUS / "plan.json",
        PREVIOUS / "samples.json",
        PREVIOUS / "catalog.json",
        DEV,
        PREVIOUS / "complete_packed.onnx",
        Path("results/ballhd/exposure.json"),
        Path("results/detection/yolo11n.pt"),
        Path("ballhd.py"),
        Path("ballhd_light.py"),
        Path("ballnext_data.py"),
        *sorted(Path(".").glob("ballfinal*.py")),
    ]
    for folder, run, paths in [
        ("action", "first", training),
        ("enriched", "expanded", training | additional),
    ]:
        fit = ROOT / folder / "fit.json"
        metadata = json.loads(fit.read_text())
        assert set(metadata["train"]) == paths
        assert set(metadata["val"]) == {p for _, _, p in jobs("dev")}
        assert len(metadata["train"]) == len(paths)
        files.append(fit)
        files.extend(
            ROOT / "runs" / run / suffix
            for suffix in (
                "results.csv",
                "weights/best.onnx",
                "weights/best.pt",
                "args.yaml",
            )
        )
    with LOCK.open("x") as f:
        json.dump(
            {"methods": ["base", name], "sha256": {str(p): sha(p) for p in files}},
            f,
            indent=1,
        )
    print("locked", name, sha(LOCK))


def verify():
    release = json.loads(LOCK.read_text())
    for path, digest in release["sha256"].items():
        if sha(Path(path)) != digest:
            raise ValueError(path)
    return release["methods"]


def score():
    names = verify()
    if not PRED.exists():
        predictions = predict("test", names)
        verify()
        with PRED.open("x") as out:
            json.dump(predictions, out)
    records = json.loads(PRED.read_text())
    assert all(list(r["methods"]) == names for r in records)
    test = measure("test", records)
    test.update(freeze=sha(LOCK), predictions=sha(PRED))
    (ROOT / "score.json").write_text(json.dumps(test, indent=1))


if __name__ == "__main__":
    {"develop": develop, "freeze": freeze, "score": score}[sys.argv[1]]()
