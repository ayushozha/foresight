"""Pixel and perceptual duplicate checks across training, development, and reserved clips."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np

from ballfinal_data import ROOT as V3
from ballfinal_data import path_of
from ballhd_data import DEV, EXTRA, TRAIN, WINDOWS
from ballhd_data import ROOT as GAME4
from ballhd_extra import DEST as AMATEUR
from ballleague_source import HD, OUT, TEST


def fingerprint(image):
    thumb = cv.resize(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY), (64, 36), interpolation=cv.INTER_AREA
    )
    dct = cv.dct(cv.resize(thumb, (32, 32)).astype(np.float32))[:8, :8]
    pattern = np.packbits(dct > np.median(dct))
    return sha256(image.tobytes()).hexdigest(), pattern, thumb


def read(path):
    loaded = cv.imread(str(path))
    if loaded is None:
        raise ValueError(path)
    return fingerprint(loaded)


def paths(group):
    if group == "legacy":
        fit = json.loads((V3 / "enriched" / "fit.json").read_text())
        still = [path_of(f) for part in ["train", "val"] for f in fit[part]]
        frames = [
            GAME4 / c / f"{n:06d}.jpg"
            for c in TRAIN + DEV
            for start in WINDOWS
            for n in range(start, start + 16)
        ]
        frames += [
            GAME4 / c / f"{n:06d}.jpg"
            for c in TRAIN
            for start in EXTRA
            for n in range(start, start + 6)
        ]
        return still + frames + sorted(AMATEUR.glob("club_*.jpg"))
    plan = json.loads((OUT / "plan.json").read_text())
    if group == "club":
        return [HD / Path(p).name for p in plan["train"]]
    if group == "holdout":
        return [TEST / Path(r["image"]).name for r in plan["holdout"]]
    raise ValueError(group)


def record(group):
    cv.setNumThreads(1)
    files = paths(group)
    names = list(map(str, files))
    with ThreadPoolExecutor(3) as workers:
        entries = list(workers.map(read, files))
    if group == "legacy":
        for file in sorted(Path("results/sprint").glob("*/train-soccer-*.npz")):
            with np.load(file) as data:
                for i, frame in enumerate(data["frames"]):
                    entries.append(fingerprint(frame))
                    names.append(f"{file}#{i}")
    exact, bits, thumb = zip(*entries, strict=True)
    np.savez(OUT / f"{group}.npz", name=names, exact=exact, bits=bits, thumb=thumb)
    print(group, len(names), flush=True)


def check():
    record("holdout")
    with np.load(OUT / "holdout.npz") as test:
        exact = set(test["exact"])
        patterns = test["bits"]
        frames = test["thumb"]
    result = {}
    for group in ["legacy", "club"]:
        with np.load(OUT / f"{group}.npz") as known:
            pixels = known["exact"]
            bits = known["bits"]
            images = known["thumb"]
        pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
            1, dtype=np.uint8
        )
        hits = 0
        near = 0
        closest = 64
        for pattern, frame in zip(patterns, frames, strict=True):
            distances = pop[bits ^ pattern].sum(1, dtype=np.uint16)
            closest = min(closest, int(distances.min()))
            for i in np.nonzero(distances <= 6)[0]:
                near += 1
                score = cv.matchTemplate(images[i], frame, cv.TM_CCOEFF_NORMED).item()
                hits += int(score > 0.9)
        result[group] = {
            "images": len(pixels),
            "exact_overlap": len(exact & set(pixels)),
            "phash_distance_at_most_six": near,
            "also_above_ncc_0.90": hits,
            "min_phash_distance": closest,
        }
    print(result)
    (OUT / "overlap.json").write_text(json.dumps(result, indent=1))
    if any(r["exact_overlap"] or r["also_above_ncc_0.90"] for r in result.values()):
        raise ValueError("Potential overlap. Do not claim a fresh test.")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        record(sys.argv[1])
