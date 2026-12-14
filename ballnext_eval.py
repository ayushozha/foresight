"""Compare independent broadcast action views with no within-image temporal history."""

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from ballhd_light import EnsembleDetector, ExposureDetector
from ballnext_data import ROOT, checksum, inventory, jobs, samples

HD = Path("results/ballhd")
PLAN = ROOT / "plan.json"
FREEZE = ROOT / "freeze.json"
OUTPUT = ROOT / "test-predictions.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detector(name):
    if name == "base":
        return EnsembleDetector()
    return ExposureDetector(ROOT / (name + ".onnx"))


def predict(group, names):
    if group not in ("dev", "test"):
        raise ValueError(group)
    models = {k: detector(k) for k in names}
    catalog = inventory()
    out = []
    for _, match, path in jobs(group):
        raw = (ROOT / path).read_bytes()
        assert checksum(raw, catalog[path])
        image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
        h, w = image.shape[:2]
        record = {"match": match, "path": path, "shape": [w, h], "models": {}}
        for key, m in models.items():
            m.reset()
            t = time.perf_counter()
            got = m.update(image)
            dt = (time.perf_counter() - t) * 1000
            record["models"][key] = {
                "point": None if got is None else [got[0] * 1280 / w, got[1] * 720 / h],
                "confidence": None if got is None else float(got[2]),
                "ms": dt,
            }
        out.append(record)
    return out


def assess(predictions, group):
    keys = {r["path"] for r in predictions}
    labels = {
        i["filepath"]: i["ground_truth"]["detections"]
        for i in samples()
        if i["filepath"] in keys
    }
    assert sorted((r["match"], r["path"]) for r in predictions) == sorted(
        (match, file) for _, match, file in jobs(group)
    )
    report = {}
    for key in predictions[0]["models"]:
        by_game = defaultdict(Counter)
        distances = []
        times = []
        for row in predictions:
            hit = row["models"][key]
            stats = by_game[row["match"]]
            stats["frames"] += 1
            times.append(hit["ms"])
            centers = []
            for item in labels[row["path"]]:
                if item["label"] == "Ball":
                    x, y, w, h = item["bounding_box"]
                    centers.append([(x + w / 2) * 1280, (y + h / 2) * 720])
            row["labels720"] = centers
            point = hit["point"]
            if not centers:
                stats["unlabeled"] += 1
                stats["unlabeled_outputs"] += int(point is not None)
                continue
            stats["labeled"] += 1
            if point is None:
                stats["missing"] += 1
                continue
            d = float(np.min(np.linalg.norm(np.array(centers) - point, axis=1)))
            distances.append(d)
            hit["distance720"] = d
            for threshold in (8, 16, 32):
                stats[f"hit{threshold}"] += int(d <= threshold)
            stats["wrong"] += int(d > 32)
        total = sum(by_game.values(), Counter())
        assert total["labeled"] == total["hit32"] + total["missing"] + total["wrong"]
        report[key] = {
            "total": dict(total),
            "games": by_game,
            "per_game_mean": float(
                np.mean(
                    [
                        counts["hit32"] / counts["labeled"]
                        for counts in by_game.values()
                        if counts["labeled"]
                    ]
                )
            ),
            "median_relative_diagonal_observed": float(
                np.median(distances) / np.hypot(1280, 720)
            )
            if distances
            else None,
            "latency_p50_p95": np.percentile(times, [50, 95]).tolist(),
        }
        print(key, dict(total), report[key]["latency_p50_p95"], flush=True)
    # A match-level resample keeps different images of the same game together.
    games = sorted({r["match"] for r in predictions})
    draws = np.random.default_rng(220).integers(len(games), size=(10000, len(games)))
    first = None
    for key, item in report.items():
        counts = np.array(
            [
                [item["games"][game]["hit32"], item["games"][game]["labeled"]]
                for game in games
            ]
        )
        totals = counts[draws].sum(1)
        values = totals[totals[:, 1] > 0, 0] / totals[totals[:, 1] > 0, 1]
        if first is None:
            first = values
        if len(values):
            item["match_bootstrap_95"] = np.percentile(values, [2.5, 97.5]).tolist()
            item["delta_from_first_95"] = np.percentile(
                values - first, [2.5, 97.5]
            ).tolist()
        # Report reliability by confidence band. No confidence cut changes the primary denominator.
        bins = defaultdict(Counter)
        for row in predictions:
            hit = row["models"][key]
            c = hit.get("confidence")
            band = "none" if c is None else str(min(4, int(5 * c)))
            stats = bins[band]
            if not row["labels720"]:
                stats["unlabeled"] += 1
            else:
                stats["labeled"] += 1
                stats["hit32"] += int(hit.get("distance720", float("inf")) <= 32)
                stats["sum_confidence"] += c or 0.0
        item["confidence_quintiles"] = bins
    return {"group": group, "summary": report, "rows": predictions}


def dev(names):
    result = assess(predict("dev", names), "dev")
    (ROOT / ("dev-" + "_".join(names) + ".json")).write_text(
        json.dumps(result, indent=1)
    )


def freeze(name):
    trained = name.removesuffix("_packed")
    if not (ROOT / (name + ".onnx")).exists():
        raise FileNotFoundError(name)
    files = [
        Path(k)
        for k in [
            "ballhd.py",
            "ballhd_light.py",
            "ballnext_data.py",
            "ballnext_train.py",
            "ballnext_mobile.py",
            "ballnext_export.py",
            "ballhd_train.py",
            "ballhd_data.py",
            "ballhd_extra.py",
            "ballnext_eval.py",
        ]
    ]
    files += [
        PLAN,
        ROOT / "samples.json",
        ROOT / "catalog.json",
        ROOT / "extra_train.json",
        HD / "exposure.json",
        HD / "model.onnx",
        HD / "diverse.pt",
        ROOT / "mobilenet_v3_small-047dcff4.pth",
        HD / "diverse.onnx",
        ROOT / (name + ".onnx"),
        ROOT / (trained + ".onnx"),
        ROOT / (trained + ".coverage.json"),
    ]
    # Verify every ancestor in the fine-tuning chain used only authorized training games.
    parent = trained
    permitted = {p for k in ("train", "extra") for _, _, p in jobs(k)}
    visited = set()
    while parent != "diverse":
        if parent in visited:
            raise ValueError("Training cycle")
        visited.add(parent)
        manifest = ROOT / (parent + ".train.json")
        meta = json.loads(manifest.read_text())
        assert set(meta["frames"]) <= permitted
        files.extend([manifest, ROOT / (parent + ".pt")])
        parent = meta["base"]
    final = json.loads((ROOT / (trained + ".train.json")).read_text())
    counts = json.loads((ROOT / (trained + ".coverage.json")).read_text())
    fit = set(final["frames"])
    if (
        set(counts) != fit
        or min(counts.values()) < final["epochs"]
        or final["epochs"] < 1
    ):
        raise ValueError("Incomplete or unverified training coverage")
    assert fit == {p for k in ("train", "extra") for _, _, p in jobs(k)}
    assert not fit & {
        p for group in ("test", "dev", "reserve") for _, _, p in jobs(group)
    }
    with FREEZE.open("x") as out:
        json.dump(
            {"detectors": ["base", name], "sha256": {str(p): sha(p) for p in files}},
            out,
            indent=1,
        )


def verify():
    locked = json.loads(FREEZE.read_text())
    for path, expected in locked["sha256"].items():
        if sha(Path(path)) != expected:
            raise ValueError(path)
    return locked["detectors"]


def test_run():
    models = verify()
    if not OUTPUT.exists():
        records = predict("test", models)
        verify()
        with OUTPUT.open("x") as out:
            json.dump(records, out)
    verify()
    report = assess(json.loads(OUTPUT.read_text()), "test")
    report.update(freeze=sha(FREEZE), predictions=sha(OUTPUT))
    (ROOT / "test-score.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        dev(sys.argv[2:])
    elif sys.argv[1] == "freeze":
        freeze(sys.argv[2])
    elif sys.argv[1] == "test":
        test_run()
