"""Blind evaluation gate for the last V3 league fixtures."""

import json
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import requests

from ballfinal import Joint
from ballfinal_data import PLAN as PREVIOUS_PLAN
from ballfinal_data import PREVIOUS, source
from ballfinal_eval import LOCK as PREVIOUS_LOCK
from ballfinal_eval import sha
from ballscale import Refined
from ballscale_patches import ROOT

PLAN = ROOT / "plan.json"
DEV = ROOT / "dev.json"
FREEZE = ROOT / "precommit.json"
PREDICTIONS = ROOT / "predictions.json"
METHODS = ["joint:expanded", "refined", "guarded"]


def prepare():
    previous = json.loads((PREVIOUS / "plan.json").read_text())["split"]
    first = json.loads(PREVIOUS_PLAN.read_text())
    chosen = {m: i for m, i in previous["reserve"].items() if m not in first["test"]}
    assert len(chosen) == 6 == len({row["league"] for row in chosen.values()})
    assert not set(chosen) & (
        set(previous["train"])
        | set(previous["dev"])
        | set(previous["test"])
        | set(first["test"])
    )
    assert all(
        not (ROOT / file).exists()
        and not (PREVIOUS / file).exists()
        and not (PREVIOUS_PLAN.parent / file).exists()
        for r in chosen.values()
        for file in r["frames"]
    )
    plan = {
        "source": source.BASE,
        "test": chosen,
        "dev": previous["dev"],
        "methods": METHODS,
        "rule": "Select the new candidate with most development hits within 32 pixels, then 8 pixels, then fewest outputs on unlabeled images, then lower median inference time. A candidate must strictly beat the frozen joint:expanded on dev hits at 32px before any evaluation views are fetched.",
        "methods_detail": "Frozen joint heatmap/box model vs a learned two-scale ranker. Refined always reranks 16 candidates. Guarded keeps the prior prediction at confidence >=0.8 and reranks otherwise. Each still starts from reset.",
        "metrics": "Evaluate all action images across the six remaining fixtures. Report hits at 8, 16, 32 pixels of 1280x720. Count wrong and missing outputs as misses. Report unverified outputs on unlabeled images. 10000 paired bootstrap samples resample entire fixtures. No future frames or confidence filtering of eligibility.",
    }
    with PLAN.open("x") as out:
        json.dump(plan, out, indent=1)


def entries(group):
    return [
        (game, file)
        for game, item in json.loads(PLAN.read_text())[group].items()
        for file in item["frames"]
    ]


def predict(group, names):
    if group == "test":
        assert verify() == names
    root = ROOT if group == "test" else PREVIOUS
    catalog = source.inventory()
    methods = {
        k: Joint("expanded") if k == METHODS[0] else Refined(guarded=k == "guarded")
        for k in names
    }
    outputs = []
    for game, key in entries(group):
        raw = (root / key).read_bytes()
        if not source.checksum(raw, catalog[key]):
            raise ValueError(key)
        frame = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
        h, w = frame.shape[:2]
        preds = {}
        for name, model in methods.items():
            model.reset()
            start = time.perf_counter()
            r = model.update(frame)
            ms = (time.perf_counter() - start) * 1000
            preds[name] = {
                "ms": ms,
                "point": None if r is None else [r[0] * 1280 / w, r[1] * 720 / h],
                "score": r[2] if r else None,
            }
        outputs.append(
            {"game": game, "path": key, "size": [w, h], "predictions": preds}
        )
    return outputs


def assess(group, rows):
    assert [(r["game"], r["path"]) for r in rows] == entries(group)
    paths = {r["path"] for r in rows}
    annotations = {
        i["filepath"]: i["ground_truth"]["detections"]
        for i in source.samples()
        if i["filepath"] in paths
    }
    games = sorted({r["game"] for r in rows})
    draws = np.random.default_rng(520).integers(len(games), size=(10000, len(games)))
    summary = {}
    baseline = None
    for name in rows[0]["predictions"]:
        counters = {g: Counter() for g in games}
        times = []
        for row in rows:
            truth = []
            for obj in annotations[row["path"]]:
                if obj["label"] == "Ball":
                    x, y, w, h = obj["bounding_box"]
                    truth.append([(x + w / 2) * 1280, (y + h / 2) * 720])
            row["labels"] = truth
            pred = row["predictions"][name]
            times.append(pred["ms"])
            point = pred["point"]
            c = counters[row["game"]]
            c["frames"] += 1
            if not truth:
                c["unlabeled"] += 1
                c["unverified"] += int(point is not None)
                continue
            c["labeled"] += 1
            if point is None:
                c["missing"] += 1
                continue
            d = float(np.linalg.norm(np.array(truth) - point, axis=1).min())
            pred["distance"] = d
            for threshold in [8, 16, 32]:
                c[f"hit{threshold}"] += int(d <= threshold)
            c["wrong"] += int(d > 32)
        totals = sum(counters.values(), Counter())
        assert (
            totals["labeled"] == totals["hit32"] + totals["missing"] + totals["wrong"]
        )
        sample = np.array(
            [[counters[g]["hit32"], counters[g]["labeled"]] for g in games]
        )[draws].sum(1)
        rates = sample[sample[:, 1] > 0, 0] / sample[sample[:, 1] > 0, 1]
        if baseline is None:
            baseline = rates
        summary[name] = {
            "total": dict(totals),
            "games": counters,
            "ci95": np.percentile(rates, [2.5, 97.5]).tolist(),
            "delta_ci95": np.percentile(rates - baseline, [2.5, 97.5]).tolist(),
            "ms_p50_p95": np.percentile(times, [50, 95]).tolist(),
        }
        print(name, summary[name]["total"], summary[name]["ms_p50_p95"], flush=True)
    return {"group": group, "summary": summary, "rows": rows}


def choose(results):
    def rank(name):
        t = Counter(results[name]["total"])
        return (
            t["hit32"],
            t["hit8"],
            -t["unverified"],
            -results[name]["ms_p50_p95"][0],
        )

    best = max(METHODS[1:], key=rank)
    return best if rank(best)[0] > rank(METHODS[0])[0] else None


def dev():
    if FREEZE.exists():
        raise RuntimeError("Already locked")
    report = assess("dev", predict("dev", METHODS))
    report["selection"] = choose(report["summary"])
    print("selection", report["selection"])
    DEV.write_text(json.dumps(report, indent=1))


def freeze():
    dev_result = json.loads(DEV.read_text())
    selected = choose(dev_result["summary"])
    if selected is None or selected != dev_result["selection"]:
        raise ValueError("No improvement; reserve stays untouched")
    assert json.loads(PLAN.read_text())["methods"] == METHODS
    assert not any((ROOT / k).exists() for _, k in entries("test"))
    assert not PREDICTIONS.exists()
    data = json.loads((ROOT / "proposals.json").read_text())
    previous = json.loads(PREVIOUS_PLAN.read_text())
    assert all(item["match"] in previous["train_matches"] for item in data)
    allowed = {
        f for group in ["train", "extra"] for _, _, f in source.jobs(group)
    } | set(previous["train_replay"])
    assert len(data) == len(allowed) and {item["path"] for item in data} == allowed
    earlier = json.loads(PREVIOUS_LOCK.read_text())
    for path, digest in earlier["sha256"].items():
        if sha(Path(path)) != digest:
            raise ValueError(path)
    files = [
        PLAN,
        DEV,
        PREVIOUS_LOCK,
        ROOT / "ranker.onnx",
        ROOT / "ranker.pt",
        ROOT / "proposals.json",
        ROOT / "PROTOCOL.md",
        PREVIOUS / "mobilenet_v3_small-047dcff4.pth",
        *sorted(Path(".").glob("ballscale*.py")),
    ]
    digests = earlier["sha256"] | {str(p): sha(p) for p in files}
    with FREEZE.open("x") as f:
        json.dump({"methods": [METHODS[0], selected], "sha256": digests}, f, indent=1)
    print("precommit", sha(FREEZE))


def verify():
    lock = json.loads(FREEZE.read_text())
    for path, digest in lock["sha256"].items():
        if sha(Path(path)) != digest:
            raise ValueError(path)
    return lock["methods"]


def fetch():
    verify()
    catalog = source.inventory()
    files = [key for _, key in entries("test")]
    assert sum(catalog[k]["size"] for k in files) < 300_000_000

    def transfer(path):
        meta = catalog[path]
        dest = ROOT / path
        if dest.exists() and source.checksum(dest.read_bytes(), meta):
            return
        dest.parent.mkdir(exist_ok=True, parents=True)
        for attempt in range(5):
            if shutil.disk_usage(ROOT).free < 20 * 1024**3:
                raise RuntimeError("Disk reserve")
            try:
                resp = requests.get(source.BASE + path, timeout=110)
                resp.raise_for_status()
                if not source.checksum(resp.content, meta):
                    raise ValueError(path)
                dest.write_bytes(resp.content)
                return
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(8) as pool:
        for n, _ in enumerate(pool.map(transfer, files), 1):
            if n % 20 == 0 or n == len(files):
                print(n, len(files), flush=True)


def test():
    names = verify()
    if not PREDICTIONS.exists():
        rows = predict("test", names)
        verify()
        with PREDICTIONS.open("x") as f:
            json.dump(rows, f)
    rows = json.loads(PREDICTIONS.read_text())
    assert all(list(r["predictions"]) == names for r in rows)
    report = assess("test", rows)
    report.update(precommit=sha(FREEZE), predictions=sha(PREDICTIONS))
    (ROOT / "score.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"prepare": prepare, "dev": dev, "freeze": freeze, "fetch": fetch, "test": test}[
        sys.argv[1]
    ]()
