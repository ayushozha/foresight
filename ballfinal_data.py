"""Second independent detector cohort and extra hard training views from training fixtures only."""

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

import ballnext_data as source

ROOT = Path("results/ballfinal")
PREVIOUS = source.ROOT
PLAN = ROOT / "plan.json"


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    previous = json.loads((PREVIOUS / "plan.json").read_text())["split"]
    used = set()
    test = {}
    for game, info in previous["reserve"].items():
        if info["league"] not in used:
            test[game] = info
            used.add(info["league"])
    assert len(test) == 6
    training = set(previous["train"])
    replay = []
    for row in source.samples():
        if row["match"] not in training or row["group"]["name"] == "action":
            continue
        balls = [b for b in row["ground_truth"]["detections"] if b["label"] == "Ball"]
        if any(b["bounding_box"][2] * 1280 <= 22 for b in balls):
            replay.append(row["filepath"])
    assert not training & (set(test) | set(previous["dev"]) | set(previous["test"]))
    plan = {
        "source": source.BASE,
        "test": test,
        "train_replay": sorted(replay),
        "train_matches": sorted(training),
        "policy": "First reserve in release-plan order per league, all action views. No prior test views. Train only with original training games and extra replays with a ball up to 22 px wide at 720p. No candidate or history available to selector at evaluation.",
        "metric": "Top-1 center within 32px at 720p. Report 8px and 16px, wrong and missed localizations, outputs on unlabeled views, and latency. Fixed candidate with highest dev hit count then 8px count, then least unlabeled outputs and lowest latency before external scoring.",
    }
    if PLAN.exists():
        assert json.loads(PLAN.read_text()) == plan
    else:
        with PLAN.open("x") as out:
            json.dump(plan, out, indent=1)
    return plan


def jobs(group):
    config = json.loads(PLAN.read_text())
    if group == "dev":
        return source.jobs(group)
    if group == "test":
        return [
            (j, m, f)
            for m, d in config["test"].items()
            for j, f in enumerate(d["frames"])
        ]
    if group == "train":
        return source.jobs("train") + source.jobs("extra")
    raise ValueError(group)


def path_of(file):
    path = PREVIOUS / file
    return path if path.exists() else ROOT / file


def fetch():
    plan = prepare()
    inventory = source.inventory()
    views = plan["train_replay"] + [f for _, _, f in jobs("test")]
    nbytes = sum(inventory[p]["size"] for p in views)
    if nbytes > 1_000_000_000:
        raise ValueError("Transfer budget exceeded")
    print(len(views), nbytes, flush=True)

    def transfer(file):
        item = inventory[file]
        dest = ROOT / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and source.checksum(dest.read_bytes(), item):
            return
        for k in range(5):
            if shutil.disk_usage(ROOT).free < 20 * 1024**3:
                raise RuntimeError("Disk reserve")
            try:
                r = requests.get(source.BASE + file, timeout=100)
                r.raise_for_status()
                if len(r.content) != item["size"] or not source.checksum(
                    r.content, item
                ):
                    raise ValueError(file)
                dest.write_bytes(r.content)
                return
            except (ValueError, requests.RequestException):
                if k == 4:
                    raise
                time.sleep(2**k)

    with ThreadPoolExecutor(8) as pool:
        for n, _ in enumerate(pool.map(transfer, views), 1):
            if n % 10 == 0 or n == len(views):
                print(n, len(views), flush=True)


if __name__ == "__main__":
    fetch()
