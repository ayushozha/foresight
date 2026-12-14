"""Separate pinned source for blind DFL-style replay, independent HD club-match training."""

import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import requests

from ballhd_extra import DEST, REPO, REV

OUT = Path("results/ballleague")
HD = OUT / "club"
TEST = OUT / "sealed"
SOURCE = "martinjolif/football-ball-detection"
VERSION = "1341bc97314029853764141e6f9fffca1fed8bd8"


def metadata(repo, rev, name):
    path = OUT / name
    if not path.exists():
        r = requests.get(
            "https://huggingface.co/api/datasets/" + repo + "/revision/" + rev,
            params={"blobs": "true"},
            timeout=50,
        )
        r.raise_for_status()
        path.write_bytes(r.content)
    meta = json.loads(path.read_text())
    assert meta["id"] == repo and meta["sha"] == rev
    return {k["rfilename"]: k for k in meta["siblings"]}


def build():
    rows = []
    catalog = metadata(SOURCE, VERSION, "meta.json")
    for filename in sorted(catalog):
        if not filename.endswith(".jpg"):
            continue
        clip, n = re.fullmatch(
            r"([a-f0-9]+_\d+)_mp4-(\d+)_jpg.rf.[a-f0-9]+.jpg", Path(filename).name
        ).groups()
        label = filename.replace("/images/", "/labels/").replace(".jpg", ".txt")
        assert label in catalog
        rows.append({"clip": clip, "n": int(n), "image": filename, "label": label})
    rows.sort(key=lambda r: (r["clip"], r["n"]))
    assert (
        len(rows) == 1237 == len({(r["clip"], r["n"]) for r in rows})
        and len({r["clip"] for r in rows}) == 14
    )
    captured = json.loads((DEST / "manifest.json").read_text())["images"]
    with (DEST / "metadata.csv").open() as f:
        new = sorted(
            r["file_name"]
            for r in csv.DictReader(f)
            if r["split"] == "train"
            and r["origin"] == "club_match"
            and r["label_method"] == "human_review"
            and r["file_name"] not in captured
        )
    assert not set(captured) & set(new) and len(new) == 607
    train = metadata(REPO, REV, "clubmeta.json")
    assert all(k.startswith("images/train/") and k in train for k in new)
    plan = {
        "train": new,
        "train_source": REPO,
        "train_version": REV,
        "holdout_source": SOURCE,
        "version": VERSION,
        "holdout": rows,
        "method": "Entire external dataset reserved across all publisher splits. Process by source clip and ascending ordinal, reset on new clip or index discontinuity. No frame rate assumed. Every view scored, incorrect or missing outputs fail at 32px normalized to 1280x720. Also report 8px and 16px and unlabelled outputs. No label inspection before recording heldout predictions.",
    }
    with (OUT / "plan.json").open("x") as f:
        json.dump(plan, f, indent=1)
    print(
        len(new),
        len(rows),
        sum(train[p]["size"] for p in new),
        sum(catalog[r["image"]]["size"] for r in rows),
    )


def matches(data, info):
    if len(data) != info["size"]:
        return False
    if info.get("lfs"):
        return hashlib.sha256(data).hexdigest() == info["lfs"]["sha256"]
    return (
        hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        == info["blobId"]
    )


def fetch(which):
    plan = json.loads((OUT / "plan.json").read_text())
    if which == "train":
        base = HD
        catalog = metadata(REPO, REV, "clubmeta.json")
        keys = [
            p
            for image in plan["train"]
            for p in (
                image,
                image.replace("images/", "labels/").replace(".jpg", ".txt"),
            )
        ]
        src, ver = REPO, REV
    else:
        assert which == "images"
        base = TEST
        catalog = metadata(SOURCE, VERSION, "meta.json")
        keys = [r["image"] for r in plan["holdout"]]
        src, ver = SOURCE, VERSION
    session = requests.Session()
    for i, p in enumerate(keys, 1):
        target = base / Path(p).name
        target.parent.mkdir(exist_ok=True, parents=True)
        info = catalog[p]
        if target.is_file() and matches(target.read_bytes(), info):
            continue
        for retry in range(8):
            try:
                response = session.get(
                    f"https://huggingface.co/datasets/{src}/resolve/{ver}/{p}",
                    timeout=60,
                )
                response.raise_for_status()
                if not matches(response.content, info):
                    raise ValueError(p)
                target.write_bytes(response.content)
                break
            except (requests.RequestException, ValueError) as e:
                print(i, type(e).__name__, flush=True)
                if retry == 7:
                    raise
                time.sleep(min(150, 2**retry))
        if i % 25 == 0 or i == len(keys):
            print(i, len(keys), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        build()
    else:
        fetch(sys.argv[1])
