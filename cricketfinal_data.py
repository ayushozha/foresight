"""New source-family stills and a distinct, synthetic temporal test. No test fitting."""

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from cricketnext_data import MANIFEST, SHA, get

ROOT = Path(__file__).resolve().parent / "results/cricketfinal"
PLAN = ROOT / "plan.json"
SYN = "Ranvin36/cricket-synth"


def plan():
    archive = json.loads((MANIFEST.parent / "redhammer000.json").read_text())
    assert archive["sha"] == SHA and not archive["truncated"]
    files = {item["path"]: item for item in archive["tree"]}
    rows = {}
    for name in sorted(files):
        m = re.fullmatch(
            r"(test|valid|train)/images/youtube-(\d+)_jpg\.rf\.[a-f0-9]+\.jpg", name
        )
        if not m:
            continue
        idx = int(m[2])
        label = name.replace("/images/", "/labels/")[:-3] + "txt"
        entries = [
            {k: files[p][k] for k in ("path", "sha", "size")} for p in (name, label)
        ]
        rows.setdefault(
            idx,
            {
                "key": f"youtube-{idx}",
                "files": entries,
                "previous_preview": idx == 1006,
            },
        )
    if len(rows) != 1139:
        raise ValueError("Incomplete new source")
    known = {r["paths"][0]["sha"] for r in json.loads(MANIFEST.read_text())["rows"]}
    if known & {r["files"][0]["sha"] for r in rows.values()}:
        raise ValueError("Same file upstream")
    meta = json.loads((ROOT / "synth.json").read_text())
    assert meta["id"] == SYN
    src = {r["rfilename"]: r for r in meta["siblings"]}
    clips = {}
    for name in sorted(src):
        if not name.startswith("out/clips/"):
            continue
        clip = name.split("/")[2]
        entry = clips.setdefault(
            clip,
            {"key": clip, "images": [], "labels": src["out/labels/" + clip + ".json"]},
        )
        entry["images"].append(src[name])
    obj = {
        "source": SHA,
        "synth_sha": meta["sha"],
        "radius": 32,
        "height": 720,
        "policy": "Report all unique youtube IDs independently using lexical-first exported path, retain ID 1006 viewed in initial dataset discovery. This source family is absent from earlier train/dev/test and has unknown event identity. Report separately for the 3 synthetic sequences with at least one uploaded frame. Use all available frames, no hand exclusions. Correct within 32px on 720p. Missing and wrong predictions count as misses when reference available. Compare fixed original and new specialists. Select new model only on original 44 development frames.",
        "stills": [rows[k] for k in sorted(rows)],
        "synthetic": list(clips.values()),
    }
    if not PLAN.exists():
        with PLAN.open("x") as f:
            json.dump(obj, f, indent=1)
    elif obj != json.loads(PLAN.read_text()):
        raise ValueError("Frozen source changed")
    return obj


def synth_path(item):
    return ROOT / "synthetic" / item["rfilename"].removeprefix("out/")


def synth_valid(item, data):
    if "lfs" in item:
        return hashlib.sha256(data).hexdigest() == item["lfs"]["sha256"]
    return (
        hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        == item["blobId"]
    )


def pull(pair):
    sha, item = pair
    dest = synth_path(item)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists() and synth_valid(item, dest.read_bytes()):
        return
    url = f"https://huggingface.co/datasets/{SYN}/resolve/{sha}/" + item["rfilename"]
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code != 200:
                raise ValueError(f"HTTP {r.status_code}")
            if not synth_valid(item, r.content):
                raise ValueError("Source changed")
            dest.write_bytes(r.content)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def still_paths(r):
    return [ROOT / "stills" / (r["key"] + ext) for ext in (".jpg", ".txt")]


def fetch():
    spec = plan()
    (ROOT / "stills").mkdir(exist_ok=True)
    print(
        len(spec["stills"]),
        sum(len(r["images"]) for r in spec["synthetic"]),
        flush=True,
    )
    with ThreadPoolExecutor(8) as pool, ThreadPoolExecutor(3) as hf:
        other = [
            hf.submit(pull, (spec["synth_sha"], p))
            for clip in spec["synthetic"]
            for p in [*clip["images"], clip["labels"]]
        ]
        pairs = [
            pair
            for r in spec["stills"]
            for pair in zip(still_paths(r), r["files"], strict=True)
        ]
        for n, _ in enumerate(pool.map(get, pairs)):
            if n % 250 == 0:
                print(n, flush=True)
        for f in other:
            f.result()
    print("verified", flush=True)


if __name__ == "__main__":
    fetch()
