"""Read checksum-verified public annotations only after predictions have been frozen."""

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path

import numpy as np
import requests

from ballfinal_eval import sha
from ballleague_audit import LABELS, LOCK, PLAN, PRED, save, sequence, verify
from ballleague_source import OUT, SOURCE, VERSION, matches, metadata
from balltime_bench import summarize


def load():
    names = verify()
    digest = json.loads((OUT / "prediction_lock.json").read_text())
    assert digest == {
        "freeze": sha(LOCK),
        "overlap": sha(OUT / "overlap.json"),
        "predictions": sha(PRED),
    }
    plan = json.loads(PLAN.read_text())["holdout"]
    rows = json.loads(PRED.read_text())
    assert len(rows) == 1237
    assert [(p["image"], p["clip"], p["n"], s) for p, s, _ in sequence(plan)] == [
        (p["image"], p["clip"], p["n"], p["start"]) for p in rows
    ]
    return names, plan, rows


def fetch():
    _, plan, _ = load()
    LABELS.mkdir(exist_ok=True)
    catalog = metadata(SOURCE, VERSION, "meta.json")
    keys = [row["label"] for row in plan]
    host = f"https://huggingface.co/datasets/{SOURCE}"
    git = OUT / "annotation-snapshot.git"
    # The annotated text blobs are small Git objects. A bare snapshot omits LFS image downloads.
    if not git.exists():
        try:
            subprocess.run(
                [
                    "git",
                    "-c",
                    "http.maxRequests=1",
                    "clone",
                    "--bare",
                    "--depth",
                    "1",
                    host,
                    str(git),
                ],
                env={
                    **os.environ,
                    "GIT_TERMINAL_PROMPT": "0",
                    "GIT_LFS_SKIP_SMUDGE": "1",
                },
                check=True,
                timeout=110,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            print("Git snapshot unavailable, using individual files")
    if (git / "HEAD").is_file():
        hashes = [catalog[p]["blobId"] for p in keys]
        raw = subprocess.run(
            ["git", "--git-dir", str(git), "cat-file", "--batch"],
            input=("\n".join(hashes) + "\n").encode(),
            capture_output=True,
            check=True,
        ).stdout
        offset = 0
        for key in keys:
            end = raw.index(b"\n", offset)
            header = raw[offset:end].decode().split()
            if len(header) != 3 or header[1] != "blob":
                break
            length = int(header[-1])
            data = raw[end + 1 : end + 1 + length]
            offset = end + 2 + length
            if matches(data, catalog[key]):
                (LABELS / Path(key).name).write_bytes(data)

    def get(path):
        dest = LABELS / Path(path).name
        if dest.exists() and matches(dest.read_bytes(), catalog[path]):
            return
        for i in range(6):
            try:
                r = requests.get(f"{host}/raw/{VERSION}/{path}", timeout=45)
                r.raise_for_status()
                if not matches(r.content, catalog[path]):
                    raise ValueError(path)
                dest.write_bytes(r.content)
                return
            except (requests.RequestException, ValueError):
                if i == 5:
                    raise
                time.sleep(2**i)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(get, keys))
    print("labels", len(keys))


def centers(data):
    result = []
    for line in data.decode().splitlines():
        if line.strip():
            cls, x, y, w, h = map(float, line.split())
            assert cls == 0 and 0 <= x <= 1 and 0 <= y <= 1 and w > 0 and h > 0
            result.append([x * 1280, y * 720])
    return result


def bootstrap(items, draws):
    counts = np.array([[s["hit32"], s["labeled"]] for s in items])[draws].sum(1)
    counts = counts[counts[:, 1] > 0]
    return counts[:, 0] / counts[:, 1]


def score():
    names, plan, rows = load()
    catalog = metadata(SOURCE, VERSION, "meta.json")
    groups = {m: defaultdict(list) for m in names}
    for entry, pred in zip(plan, rows, strict=True):
        key = entry["label"]
        data = (LABELS / Path(key).name).read_bytes()
        if not matches(data, catalog[key]):
            raise ValueError(key)
        truth = centers(data)
        for method, group in groups.items():
            output = pred[method]
            point = output["point"]
            err = min(dist(p, point) for p in truth) if truth and point else None
            group[pred["clip"]].append(
                {
                    "clip": pred["clip"],
                    "n": pred["n"],
                    "start": pred["start"],
                    "labeled": bool(truth),
                    "centers": truth,
                    "err": err,
                    **output,
                }
            )
    report = {"freeze": sha(LOCK), "predictions": sha(PRED), "summary": {}}
    draws = np.random.default_rng(5101).integers(14, size=(10000, 14))
    baseline = None
    for method, group in groups.items():
        assert len(group) == 14
        clips = {c: summarize(group[c]) for c in sorted(group)}
        rates = bootstrap(list(clips.values()), draws)
        if baseline is None:
            baseline = rates
        stats = summarize([r for records in group.values() for r in records])
        report["summary"][method] = {
            "stats": stats,
            "clips": clips,
            "ci95": np.percentile(rates, [2.5, 97.5]).tolist(),
            "change95": np.percentile(rates - baseline, [2.5, 97.5]).tolist(),
        }
        print(method, stats, report["summary"][method]["change95"])
    report["rows"] = groups
    save(OUT / "score.json", report)


if __name__ == "__main__":
    {"fetch": fetch, "score": score}[sys.argv[1]]()
