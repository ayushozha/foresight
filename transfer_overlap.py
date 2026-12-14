"""Read-only visual overlap review of the frozen RacketVision pilot. No annotations."""

import os

for name in (
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[name] = "1"

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

import scenefinal_data as scene
from transfer_inputs import ROOT, read, video

BASE = ROOT.parent
LOCK = ROOT / "freeze.json"
PILOT = ROOT / "overlap_pilot.npz"
LIBRARY = ROOT / "overlap_library.npz"
FPS = 5


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def roster():
    lock = read(LOCK)
    for name in ("info.json", "hashes.json"):
        assert sha(ROOT / name) == lock["hashes"][str(ROOT / name)]
    ids = lock["batches"]["pilot"]
    assert len(ids) == len(set(ids)) == 15 and not set(ids) & set(
        lock["batches"]["remaining"]
    )
    rows = {
        v["clip_uid"]: v
        for v in read(ROOT / "info.json")["clips"]
        if v["clip_uid"] in ids
    }
    assert rows.keys() == set(ids)
    return {uid: rows[uid] for uid in ids}


def frames(path, sparse=False):
    cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    try:
        size = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv.CAP_PROP_FPS)
        if not cap.isOpened() or size <= 0 or not fps > 0:
            raise ValueError(path)
        wanted = (
            {0, size // 2, size - 1}
            if sparse
            else set(range(0, size, max(1, round(fps / FPS)))) | {size - 1}
        )
        if sparse:
            for n in sorted(wanted):
                cap.set(cv.CAP_PROP_POS_FRAMES, n)
                ok, im = cap.read()
                if not ok:
                    raise ValueError((path, n))
                yield n, im
        else:
            for n in range(size):
                if not cap.grab():
                    raise ValueError((path, n))
                if n in wanted:
                    ok, im = cap.retrieve()
                    if not ok:
                        raise ValueError((path, n))
                    yield n, im
    finally:
        cap.release()


def pilot():
    meta = read(ROOT / "hashes.json")
    for uid, row in roster().items():
        path = video(row)
        assert sha(path) == meta[row["video_file_path"]]["lfs"]["sha256"]
        for n, im in frames(path):
            yield row["sport"], str(uid), n, im


def scene_library():
    # Never fall back to the archive reader's network branch.
    def local(a, b):
        return (scene.ROOT / f"{a}-{b}.bytes").read_bytes()

    with patch.object(scene, "block", local):
        for raw, label, dev in scene.images():
            if label == "tennis":
                yield (
                    "classifier-dev" if dev else "classifier-train",
                    hashlib.sha256(raw).hexdigest(),
                    0,
                    cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR),
                )


def references():
    court = BASE / "courthd"
    plan = read(court / "plan.json")

    def split(game):
        assert game in plan["train"] + plan["development"]
        return "train" if game in plan["train"] else "dev"

    for key, files in plan["clips"].items():
        game = int(key.split("/")[1].removeprefix("game"))
        for f in files:
            path = court / f
            yield (
                "courthd-" + split(game),
                str(path),
                int(path.stem),
                cv.imread(str(path)),
            )
    for p in sorted((BASE / "court").glob("[0-9]*.npz")):
        with np.load(p) as z:
            for n, im in enumerate(z["frames"]):
                yield "court-" + split(int(p.stem.split("-")[0])), str(p), n, im
    for p in sorted((BASE / "sprint" / "data").glob("*-tennis-*.npz")):
        with np.load(p) as z:
            for n, im in enumerate(z["frames"]):
                yield "sprint-" + p.name.split("-")[0], str(p), n, im[..., ::-1].copy()
    yield from scene_library()
    for p in sorted((BASE / "livehd").glob("tennis-*/frames.npy")):
        for n, im in enumerate(np.load(p, mmap_mode="r")):
            yield "livehd-tennis", str(p), n, im[..., ::-1].copy()
    for p in sorted((BASE / "livehd").glob("shuttle-*/*.png")):
        yield "livehd-badminton", str(p), int(p.stem), cv.imread(str(p))
    for group, root in [("courthd-test", court), ("tennisfresh", BASE / "tennisfresh")]:
        for p in sorted(root.glob("*.mp4")):
            for n, im in frames(p):
                yield group, str(p), n, im
    for p in sorted((BASE / "tennisfresh").glob("*.jpg")):
        yield "tennisfresh", str(p), 0, cv.imread(str(p))
    for p in sorted((BASE / "rematch").glob("m*.mp4")):
        tennis = int(p.stem[1:]) in {84, 206, 189, 240, 246, 269, 72, 176}
        for n, im in frames(p, sparse=not tennis):
            yield "rematch-tennis" if tennis else "rematch-other", str(p), n, im
    for root in (Path("clips"), BASE):
        for p in sorted(root.glob("*.mp4")):
            for n, im in frames(p, sparse=True):
                yield "legacy", str(p), n, im


def encode(image):
    thumb = cv.resize(image, (160, 90), interpolation=cv.INTER_AREA)
    small = cv.resize(thumb, (32, 18), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(thumb, cv.COLOR_BGR2GRAY)
    dct = cv.dct(
        cv.resize(gray, (32, 32), interpolation=cv.INTER_AREA).astype(np.float32)
    )[:8, :8]
    code = np.packbits(dct > np.median(dct))
    return hashlib.sha256(np.ascontiguousarray(image)).hexdigest(), code, small, thumb


def cache(source, path):
    records = []
    for i, (group, origin, n, im) in enumerate(source):
        if im is None or im.dtype != np.uint8 or im.ndim != 3:
            raise ValueError((group, origin, n))
        records.append((group, origin, n, *encode(im)))
        if (i + 1) % 1000 == 0:
            print(path.name, i + 1, flush=True)
    fields = ("group", "origin", "n", "exact", "code", "small", "thumb")
    payload = {
        k: np.asarray(column)
        for k, column in zip(fields, zip(*records, strict=True), strict=True)
    }
    print(path.name, len(records), Counter(payload["group"].tolist()), flush=True)
    np.savez(path, **payload)


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def metrics(a, b):
    def pixels(v):
        return v.reshape(len(v), -1).astype(np.float32)

    def centered(x):
        # Use mean color intensity for channel-order invariance in legacy arrays.
        y = x.mean(3, dtype=np.float32)
        y -= y.mean((1, 2), keepdims=True)
        return pixels(y) / np.maximum(
            np.linalg.norm(pixels(y), axis=1, keepdims=True), 1e-4
        )

    x = pixels(a["small"])
    y = pixels(b["small"])
    norm2 = (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :]
    prod = np.maximum(x @ y.T, x @ pixels(b["small"][..., ::-1]).T)
    rmse = np.sqrt(np.maximum(norm2 - 2 * prod, 0) / x.shape[1])
    ncc = centered(a["small"]) @ centered(b["small"]).T
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
        1, dtype=np.uint8
    )
    hamming = np.empty_like(rmse, dtype=np.uint8)
    for i, code in enumerate(a["code"]):
        hamming[i] = bits[b["code"] ^ code].sum(1)
    return rmse, ncc, hamming


def summary(a, b, screen, rows, cols):
    sub = np.ix_(rows, cols)
    err, ncc, dhash = [m[sub] for m in screen]
    raw = a["exact"][rows, None] == b["exact"][cols][None, :]
    suspected = raw | (err <= 8) | ((dhash <= 6) & (ncc >= 0.96)) | (ncc >= 0.99)

    def pair(index):
        x, y = np.unravel_index(index, err.shape)
        i, j = int(rows[x]), int(cols[y])
        return {
            "pilot_idx": i,
            "reference_idx": j,
            "frame": int(a["n"][i]),
            "partition": str(b["group"][j]),
            "reference": str(b["origin"][j]),
            "reference_frame": int(b["n"][j]),
            "rmse": float(err[x, y]),
            "ncc": float(ncc[x, y]),
            "phash_bits": int(dhash[x, y]),
        }

    return {
        "comparisons": int(err.size),
        "exact_pairs": int(raw.sum()),
        "flagged_pairs": int(suspected.sum()),
        "flagged_pilot_frames": int(suspected.any(1).sum()),
        "pixel": pair(err.argmin()),
        "normalized": pair(ncc.argmax()),
        "perceptual": pair((dhash.astype(float) + (1 - ncc) * 0.1).argmin()),
    }


def comparison(a, b):
    screen = metrics(a, b)
    groups = b["group"]
    partitions = {"all": np.arange(len(groups))}
    for name, fn in [
        ("train", lambda k: k.endswith("-train")),
        ("dev", lambda k: k.endswith("-dev")),
        ("earlier", lambda k: not k.endswith(("-train", "-dev"))),
    ]:
        partitions[name] = np.nonzero([fn(k) for k in groups])[0]
    table = {}
    review = []
    for uid, row in roster().items():
        rows = np.flatnonzero(a["origin"] == str(uid))
        record = {
            key: summary(a, b, screen, rows, cols) for key, cols in partitions.items()
        }
        table[str(uid)] = {
            "sport": row["sport"],
            "match_id": row["match_id"],
            "samples": len(rows),
            **record,
        }
        nearest = record["all"]["pixel"]
        print(
            uid,
            nearest["partition"],
            round(nearest["rmse"], 2),
            record["all"]["flagged_pairs"],
            flush=True,
        )
        tiles = []
        for group in ("train", "dev", "earlier"):
            match = record[group]["pixel"]
            tile = np.vstack(
                [
                    np.zeros((20, 320, 3), np.uint8),
                    np.hstack(
                        [
                            a["thumb"][match["pilot_idx"]],
                            b["thumb"][match["reference_idx"]],
                        ]
                    ),
                ]
            )
            label = f"{uid} {group} {match['partition']} {match['rmse']:.1f}"
            cv.putText(
                tile,
                label,
                (3, 14),
                cv.FONT_HERSHEY_SIMPLEX,
                0.41,
                (255, 255, 255),
                1,
                cv.LINE_AA,
            )
            tiles.append(tile)
        review.append(np.hstack(tiles))
    assert cv.imwrite(
        str(ROOT / "overlap_review.jpg"),
        np.vstack(review),
        [cv.IMWRITE_JPEG_QUALITY, 94],
    )
    return table


def run():
    a, b = load(PILOT), load(LIBRARY)
    ids = roster()
    assert set(a["origin"]) == set(map(str, ids)) and len(ids) == 15
    table = comparison(a, b)
    screen = metrics(a, a)
    within = []
    for i, u in enumerate(ids):
        for v in list(ids)[:i]:
            if ids[u]["sport"] != ids[v]["sport"]:
                continue
            within.append(
                {
                    "uid": u,
                    "reference_uid": v,
                    **summary(
                        a,
                        a,
                        screen,
                        np.flatnonzero(a["origin"] == str(u)),
                        np.flatnonzero(a["origin"] == str(v)),
                    ),
                }
            )
    out = {
        "pilot_lock_sha256": sha(LOCK),
        "script_sha256": sha(Path(__file__)),
        "counts": Counter(b["group"].tolist()),
        "pilot_samples": len(a["n"]),
        "historical_samples": len(b["n"]),
        "comparisons": len(a["n"]) * len(b["n"]),
        "pilot": table,
        "within_sport": within,
    }
    (ROOT / "overlap.json").write_text(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    cv.setNumThreads(1)
    if sys.argv[1] == "gather":
        cache(pilot(), PILOT)
        cache(references(), LIBRARY)
    elif sys.argv[1] == "compare":
        run()
    else:
        raise ValueError("Use gather then compare")
