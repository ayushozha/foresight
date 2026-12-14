"""Replays aligned original video frames for both pre-frozen stacks, then commits."""

import time
from pathlib import Path

import cv2 as cv
import numpy as np

from live_unified import Unified
from livehd import Stream
from livehd_audit import digest
from tennisfresh_data import LOCK, PLAN, ROOT, fetch, freeze, put, read
from unified_audit import verify

MODELS = {"baseline": Stream, "unified": Unified}


def aligned(row, media):
    key = row["key"]
    video = ROOT / (key + ".mp4")
    jpeg = ROOT / (key + ".jpg")
    if digest(video) != media["sha"] or digest(jpeg) != row["photo"]["sha"]:
        raise ValueError("Changed video")
    reference = cv.imread(str(jpeg), cv.IMREAD_GRAYSCALE)
    cap = cv.VideoCapture(str(video))
    i = row["center"] - media["first"]
    offsets = {}
    for j in range(i + 13):
        if not cap.grab():
            raise ValueError("Cannot locate anchor")
        if abs(j - i) <= 12:
            ok, im = cap.retrieve()
            if not ok or im.shape[:2] != reference.shape:
                raise ValueError("Anchor size mismatch")
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            offsets[j - i] = round(
                cv.norm(reference, gray, cv.NORM_L2) / np.sqrt(reference.size), 5
            )
    cap.release()
    chosen = min(offsets, key=offsets.get)
    print("alignment", key, offsets, flush=True)
    if (
        abs(chosen) >= 12
        or offsets[chosen] > 8
        or list(offsets.values()).count(offsets[chosen]) != 1
    ):
        raise ValueError("Ambiguous anchor or frame mismatch")
    return video, chosen, offsets


def replay(row):
    key = row["key"]
    media = read(ROOT / (key + ".json"))
    output = ROOT / (key + ".predictions.json")
    movie, shift, alignment = aligned(row, media)
    details = dict(
        key=key,
        video=media["sha"],
        anchor={str(k): v for k, v in alignment.items()},
        offset=shift,
        fps=media["fps"],
        selection=digest(PLAN),
        freeze=digest(LOCK),
    )
    if output.exists():
        if read(output)["details"] != details:
            raise ValueError("Changed prediction conditions")
        return digest(output)
    models = {k: c(media["fps"]) for k, c in MODELS.items()}
    cap = cv.VideoCapture(str(movie))
    start = row["first"] + shift - media["first"]
    if start < 0 or start + row["count"] > media["frames"]:
        raise ValueError("Missing source frames")
    for _ in range(start):
        if not cap.grab():
            raise ValueError("Missing lead-in")
    rows = {k: [] for k in models}
    for _ in range(row["count"]):
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Premature EOF")
        for name, model in models.items():
            o = model.step(frame)
            obs = {k: o[k] for k in ("ball", "score", "source", "ms", "state")}
            obs["variants"] = o["forecast"]["variants"] if o["forecast"] else {}
            rows[name].append(obs)
    cap.release()
    put(output, dict(details=details, rows=rows))
    print("sealed", key, row["count"], flush=True)
    return digest(output)


def run():
    if not LOCK.is_file():
        raise ValueError("Missing original model freeze")
    verify()
    games = freeze()
    script = digest(Path(__file__))
    put(
        ROOT / "freeze.json",
        dict(
            runner=script,
            loader=digest("tennisfresh_data.py"),
            selection=digest(PLAN),
            models=digest(LOCK),
        ),
    )
    pending = list(games)
    proofs = {}
    while pending:
        for row in pending.copy():
            if (ROOT / (row["key"] + ".json")).exists():
                proofs[row["key"]] = replay(row)
                pending.remove(row)
        if pending:
            time.sleep(5)
    verify()
    put(ROOT / "commit.json", dict(outputs=proofs, freeze=digest(ROOT / "freeze.json")))
    for row in games:
        dst = ROOT / (row["key"] + ".coco.json")
        if not dst.exists():
            dst.write_bytes(fetch(row["labels"]))
        if digest(dst) != row["labels"]["sha"]:
            raise ValueError("Changed labels")
    print("labels ready", flush=True)


if __name__ == "__main__":
    run()
