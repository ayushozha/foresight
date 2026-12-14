"""All available Roboflow cricket-oqrza v1 frames, frozen before evaluation.
Frame IDs are consecutive within a run. FPS and independent games are unknown.
"""

import itertools
import json
import re
import zipfile

import cv2 as cv
import numpy as np

from cricket_hd_data import HORIZONS, ROOT, blob

DEST = ROOT / "indexed"
MANIFEST = ROOT / "indexed_selection.json"
RULES = ROOT / "rules.json"
FPS = 30
BALL = 1


def plan():
    d = json.loads(MANIFEST.read_text())
    if (
        d["horizons"] != list(HORIZONS)
        or d["revision"] != json.loads(RULES.read_text())["commit"]
    ):
        raise ValueError("Invalid cricket selection")
    return d


def files(row, ext):
    return [
        DEST / f"Frame{i}.{ext}"
        for i in range(row["start"], row["start"] + row["count"])
    ]


def inputs(row):
    return files(row, "jpg") + files(row, "txt")


def frames(row):
    for file in files(row, "jpg"):
        im = cv.imread(str(file))
        if im is None or im.shape[:2] != (row["height"], row["width"]):
            raise ValueError(f"Invalid source frame {file}")
        yield im


def targets(row):
    offsets = np.floor(np.asarray(HORIZONS) * row["fps"] / 1000 + 0.5).astype(int)
    a = np.arange(row["count"])[:, None] + offsets
    return np.where(a < row["count"], a, -1)


def truth(row):
    labels = []
    for i, file in enumerate(files(row, "txt")):
        balls = []
        for line in file.read_text().splitlines():
            if not line.strip():
                continue
            cls, x, y, w, h = map(float, line.split())
            if cls == BALL:
                if not (0 <= x <= 1 and 0 <= y <= 1 and w >= 0 and h >= 0):
                    raise ValueError(f"Invalid cricket label {file}")
                balls.append([x * 1280, y * 720])
        # Unique per-frame IDs keep ambiguous matches in detection only.
        if len(balls) == 1:
            labels.append({"1": balls[0]})
        else:
            labels.append({f"multiple-{i}-{k}": p for k, p in enumerate(balls)})
    return labels


def prepare():
    d = json.loads(RULES.read_text())
    source = json.loads((ROOT / "magnus.json").read_text())
    if source["sha"] != d["commit"] or source["truncated"]:
        raise ValueError("Incomplete upstream tree")
    DEST.mkdir(exist_ok=True)
    selected = {}
    folder = d["dataset"]
    with zipfile.ZipFile(ROOT / "magnus.zip") as archive:
        for item in source["tree"]:
            path = item["path"]
            if not path.startswith(folder + "/") or item["type"] != "blob":
                continue
            if path.endswith("/labels.cache"):
                continue
            m = re.fullmatch(
                r"(train|test|valid)/(images|labels)/Frame(\d+)_jpg\.rf\.[0-9a-f]+\.(jpg|txt)",
                path[len(folder) + 1 :],
            )
            if m:
                ident = int(m[3])
                dest = DEST / f"Frame{ident}.{m[4]}"
                if dest.name in selected:
                    raise ValueError(f"Duplicate frame {dest}")
            elif path[len(folder) + 1 :] in (
                "README.roboflow.txt",
                "README.dataset.txt",
                "data.yaml",
            ):
                dest = DEST / path.split("/")[-1]
            else:
                raise ValueError(f"Unrecognized source {path}")
            if not dest.exists():
                data = archive.read("MAGNUS-" + source["sha"] + "/" + path)
                dest.write_bytes(data)
            if blob(dest) != item["sha"]:
                raise ValueError(f"Upstream hash mismatch {dest.name}")
            selected[dest.name] = {"path": path, "blob": item["sha"]}
    if "names: ['-1', 'ball', 'bat', 'pitch']" not in (DEST / "data.yaml").read_text():
        raise ValueError("Class mapping changed")
    if "CC BY 4.0" not in (DEST / "README.dataset.txt").read_text():
        raise ValueError("Check license")
    ids = sorted(int(f[5:-4]) for f in selected if f.endswith(".jpg"))
    if len(ids) != 1617 or {f"Frame{i}.txt" for i in ids} != {
        k for k in selected if k.startswith("Frame") and k.endswith(".txt")
    }:
        raise ValueError("Incomplete frame references")
    rows = []
    for _, group in itertools.groupby(enumerate(ids), key=lambda x: x[1] - x[0]):
        seq = [n for _, n in group]
        r = {
            "key": f"cricket-indexed-{seq[0]}",
            "sport": "cricket",
            "game": "unknown",
            "start": seq[0],
            "count": len(seq),
            "fps": FPS,
            "height": 416,
            "width": 416,
            "source": f"https://github.com/{d['repo']}/tree/{d['commit']}/{folder}",
        }
        rows.append(r)
    meta = {
        "revision": d["commit"],
        "windows": rows,
        "threshold": 32,
        "height": 720,
        "horizons": list(HORIZONS),
        "license": "CC BY 4.0",
        "origin": "https://universe.roboflow.com/cricket-rodct/cricket-oqrza/dataset/1",
        "policy": d["policy"],
        "fps_note": "Nominal 30 fps. Report 3, 8, 15, 30, 60 frame offsets. No clip rate provided.",
    }
    for file, obj in ((ROOT / "indexed_sources.json", selected), (MANIFEST, meta)):
        if file.exists():
            if json.loads(file.read_text()) != obj:
                raise ValueError("Selection changed")
        else:
            with file.open("x") as f:
                json.dump(obj, f, indent=1)
    print(len(rows), len(ids))


if __name__ == "__main__":
    prepare()
