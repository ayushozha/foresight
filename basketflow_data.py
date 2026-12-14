"""Two pinned CC BY Roboflow sources. Only filename metadata before selecting windows."""

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent / "results/basketflow"
SOURCES = {
    "nba": (
        "koppolusameer/basketball-coco-20260416",
        "92dea3042e1ec707be5b0d4f7ac474a2b3142934",
    ),
    "other": (
        "koppolusameer/basketball-coco-2025-04-02",
        "d0b72a61490311431c00774db5277cdca737dbe5",
    ),
}
PLAN = ROOT / "plan.json"


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, obj):
    text = json.dumps(obj, indent=1, allow_nan=False)
    if p.exists():
        assert p.read_text() == text, p
    else:
        with p.open("x") as f:
            f.write(text)


def select():
    sets = {k: [] for k in ("train", "dev", "orlando", "other")}
    for key, (repo, rev) in SOURCES.items():
        meta = requests.get(
            f"https://huggingface.co/api/datasets/{repo}/revision/{rev}", timeout=15
        ).json()
        assert meta["sha"] == rev
        for item in meta["siblings"]:
            path = item["rfilename"]
            if not path.endswith(".jpg"):
                continue
            sp, name = path.split("/")
            dest = None
            if key == "nba":
                if sp == "train" and "new-york-knicks-game-" in name:
                    dest = {"1": "train", "4": "dev"}[name.split("-game-")[1][0]]
                if sp in ("valid", "test") and "orlando-magic-game-" in name:
                    dest = "orlando"
            elif sp == "test":
                dest = "other"
            if dest:
                sets[dest].append(key + "/" + path)
    for s in sets.values():
        s.sort()
    save(
        PLAN,
        {
            "sources": SOURCES,
            "sets": sets,
            "rule": "Single-frame, sport known. All selected frames including unlabeled. Visible hit if center within 32 px scaled to 1280x720 of any ball or ball-in-basket reference on a frame. Report outputs without a reference separately. Compare unchanged AcceleratedBasketballDetector.reset on each image. Select by dev hits only with missing/wrong reported and false outputs on unlabeled counted. No trajectory claims. Seal code, model, metadata and predictions before retrieving external labels. Separate each external corpus.",
        },
    )
    print({k: len(v) for k, v in sets.items()})


def fetch(path):
    key, file = path.split("/", 1)
    repo, rev = SOURCES[key]
    p = ROOT / path
    if p.exists():
        return
    p.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(5):
        try:
            r = requests.get(
                f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}",
                timeout=40,
            )
            r.raise_for_status()
            if file.endswith(".jpg"):
                assert r.content.startswith(b"\xff\xd8")
            else:
                r.json()
            p.write_bytes(r.content)
            return
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def sets():
    return json.loads(PLAN.read_text())["sets"]


def annotation(path):
    return path.rsplit("/", 1)[0] + "/_annotations.coco.json"


def labels(names, classes=("ball", "ball-in-basket")):
    data = {}
    for file in sorted({annotation(n) for n in names}):
        coco = json.loads((ROOT / file).read_text())
        ids = {r["id"] for r in coco["categories"] if r["name"].lower() in classes}
        assert ids
        index = {
            v["id"]: file.rsplit("/", 1)[0] + "/" + v["file_name"]
            for v in coco["images"]
        }
        for path in index.values():
            if path in names:
                data[path] = []
        for r in coco["annotations"]:
            name = index[r["image_id"]]
            if name in data and r["category_id"] in ids:
                x, y, w, h = r["bbox"]
                if min(w, h) > 0:
                    data[name].append([x + w / 2, y + h / 2, w, h])
    assert set(data) == set(names)
    return data


if __name__ == "__main__":
    if not PLAN.exists():
        select()
    stage = sys.argv[1]
    if stage == "dev":
        jobs = sets()["train"] + sets()["dev"] + [annotation(sets()["train"][0])]
    elif stage == "eval":
        assert (ROOT / "freeze.json").exists()
        jobs = sets()["orlando"] + sets()["other"]
    elif stage == "labels":
        assert (ROOT / "commit.json").exists()
        jobs = sorted({annotation(n) for n in sets()["orlando"] + sets()["other"]})
    else:
        raise ValueError(stage)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, jobs))
