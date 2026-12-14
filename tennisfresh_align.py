"""Check earliest and latest available JPEG in each evaluation window independently."""

from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

from tennisfresh_data import ROOT, TRACK, fetch, metadata, put, sha
from tennisfresh_score import frames, windows


def checks():
    images = metadata(TRACK)
    pairs = []
    for row in windows():
        prefix = row["key"] + "-"
        archive = {
            int(path.rsplit("-", 1)[1][:-4]): m
            for path, m in images.items()
            if path.split("/")[-1].startswith(prefix) and path.endswith(".jpg")
        }
        keys = sorted(
            k for k in archive if row["first"] <= k < row["first"] + row["count"]
        )
        for k in [keys[0], keys[-1]]:
            pairs.append((row["key"], k - row["first"], archive[k]))
    return pairs


def source(pair):
    key, i, meta = pair
    path = ROOT / f"{key}-check-{i}.jpg"
    if not path.exists():
        path.write_bytes(fetch(meta))
    if sha(path.read_bytes()) != meta["sha"]:
        raise ValueError("Digest mismatch")
    return cv.imread(str(path), cv.IMREAD_GRAYSCALE)


def audit():
    pairs = checks()
    with ThreadPoolExecutor(3) as pool:
        photos = list(pool.map(source, pairs))
    result = {}
    for row in windows():
        chosen = {k: im for (key, k, _), im in zip(pairs, photos) if key == row["key"]}
        errors = {str(k): {} for k in chosen}
        for i, frame in enumerate(frames(row)):
            for k, ref in chosen.items():
                if abs(i - k) > 4:
                    continue
                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                errors[str(k)][str(i - k)] = float(
                    cv.norm(ref, gray, cv.NORM_L2) / np.sqrt(ref.size)
                )
        result[row["key"]] = errors
    put(ROOT / "validation.json", result)
    for k, values in result.items():
        print(k, [(n, min(e, key=e.get), round(e["0"], 2)) for n, e in values.items()])
    if not all(
        e["0"] == min(e.values()) and e["0"] <= 8
        for v in result.values()
        for e in v.values()
    ):
        raise ValueError("Anchor alignment unresolved")


if __name__ == "__main__":
    audit()
