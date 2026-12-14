"""Pin the independent Voxel51 SoccerNet-V3 release and partition by whole match."""

import hashlib
import json
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path("results/ballnext")
REPO = "Voxel51/SoccerNet-V3"
REV = "c628eb9acb48b2969e64c8e79744ffe1133c315d"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
SIZE_LIMIT = 1_850_000_000


def digest(key):
    return hashlib.sha256(("ballnext-v1/" + key).encode()).hexdigest()


def samples():
    path = ROOT / "samples.json"
    if not path.exists():
        response = requests.get(BASE + "samples.json", timeout=130)
        response.raise_for_status()
        path.write_bytes(response.content)
    return json.loads(path.read_text())["samples"]


def inventory():
    path = ROOT / "catalog.json"
    if not path.exists():
        url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/data?recursive=true&limit=1000"
        files = {}
        while url:
            r = requests.get(url, timeout=45)
            r.raise_for_status()
            for f in r.json():
                if f["type"] == "file":
                    files[f["path"]] = {
                        "size": f["size"],
                        "sha256": f.get("lfs", {}).get("oid"),
                        "git_oid": f["oid"],
                    }
            url = r.links.get("next", {}).get("url")
        path.write_text(json.dumps(files))
    return json.loads(path.read_text())


def plan():
    catalog = inventory()
    games = defaultdict(lambda: defaultdict(list))
    for s in samples():
        if s["group"]["name"] == "action":
            games[s["league"]][s["match"]].append(s["filepath"])
    split = defaultdict(dict)
    for league, division in sorted(games.items()):
        for idx, match in enumerate(sorted(division, key=digest)):
            cohort = ["test", "reserve", "reserve", "dev"][idx] if idx < 4 else "train"
            frames = sorted(division[match], key=digest)
            n = {"dev": 12, "train": 14}.get(cohort, len(frames))
            split[cohort][match] = {"league": league, "frames": frames[:n]}
    sizes = {}
    for group, matches in split.items():
        frames = [p for row in matches.values() for p in row["frames"]]
        sizes[group] = sum(catalog[p]["size"] for p in frames)
        print(group, len(matches), len(frames), sizes[group], flush=True)
    assert sum(v for k, v in sizes.items() if k != "reserve") <= SIZE_LIMIT
    manifest = {
        "source": BASE,
        "selection": "Action view only. Entire matches assigned by salted SHA-256 order within league. One test, two reserve, one development then training. All test views and at most 12 development or 14 training views per match. No label or detector filtering.",
        "split": split,
        "bytes": sizes,
        "radius720": 32,
        "metrics": "All action frames. Missing and wrong localizations are misses. Ball label absent recorded separately with emitted outputs. Also 8 and 16 px and normalized error.",
    }
    out = ROOT / "plan.json"
    if out.exists():
        assert json.loads(out.read_text()) == manifest
    else:
        with out.open("x") as handle:
            json.dump(manifest, handle, indent=1)
    return manifest


def extra_train():
    base = json.loads((ROOT / "plan.json").read_text())
    train = base["split"]["train"]
    full = [
        (s["match"], s["filepath"])
        for s in samples()
        if s["group"]["name"] == "action" and s["match"] in train
    ]
    extra = sorted(
        ((match, path) for match, path in full if path not in train[match]["frames"]),
        key=lambda pair: digest(pair[1]),
    )
    catalog = inventory()
    total = sum(catalog[p]["size"] for _, p in extra) + sum(
        base["bytes"][k] for k in ("train", "dev", "test")
    )
    if total > 1_900_000_000:
        raise ValueError("Image storage budget exceeded")
    out = ROOT / "extra_train.json"
    listing = {"bytes_all": total, "frames": extra}
    if not out.exists():
        out.write_text(json.dumps(listing, indent=1))
    assert json.loads(out.read_text())["frames"] == [list(e) for e in extra]
    return [(i, m, f) for i, (m, f) in enumerate(extra)]


def jobs(group):
    if group == "extra":
        return extra_train()
    split = json.loads((ROOT / "plan.json").read_text())["split"][group]
    return sorted(
        [
            (i, match, file)
            for match, info in split.items()
            for i, file in enumerate(info["frames"])
        ]
    )


def checksum(data, item):
    if item["sha256"]:
        key = hashlib.sha256(data).hexdigest()
        return key == item["sha256"]
    return (
        hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        == item["git_oid"]
    )


def fetch(
    groups=("train", "dev", "test", "extra"), workers=5, reverse=False, span=slice(None)
):
    ROOT.mkdir(parents=True, exist_ok=True)
    plan()
    catalog = inventory()

    def task(job):
        _, _, file = job
        meta = catalog[file]
        dest = ROOT / file
        if dest.exists() and checksum(dest.read_bytes(), meta):
            return
        dest.parent.mkdir(exist_ok=True, parents=True)
        for attempt in range(5):
            try:
                if shutil.disk_usage(ROOT).free < 20 * 1024**3:
                    raise RuntimeError("Disk reserve reached")
                response = requests.get(BASE + file, timeout=100)
                response.raise_for_status()
                data = response.content
                if len(data) != meta["size"] or not checksum(data, meta):
                    raise ValueError("Corrupt image")
                dest.write_bytes(data)
                return
            except (ValueError, requests.RequestException):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(workers) as pool:
        for group in groups:
            work = jobs(group)[span]
            if reverse:
                work.reverse()
            for i, _ in enumerate(pool.map(task, work), 1):
                if i % 10 == 0 or i == len(work):
                    print(group, i, len(work), flush=True)


if __name__ == "__main__":
    fetch()
