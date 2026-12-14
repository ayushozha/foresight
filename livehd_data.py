"""Deterministic evaluation windows. Labels are separate from decoded input."""

import ast
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import requests

import ballhd_data
import football_source

ROOT = Path("results/livehd")
HF = "https://huggingface.co/datasets/"
ARCHIVE = "aissur320/Badminton360-Shuttlecock"
TENNIS = "alekcode/tracknet"
BASKET = "scoutaitpf/TrackNetBasketball"


def plan():
    games = json.loads((ballhd_data.ROOT / "games.json").read_text())
    rows = []
    for game in ["6", "9"]:
        for clip in games[game]:
            rows.append(
                dict(
                    sport="football",
                    game=game,
                    key=clip,
                    start=325,
                    count=100,
                    fps=25,
                    source=ballhd_data.URL,
                )
            )
    for game in [1, 4, 9]:
        for clip in [5, 6]:
            rows.append(
                dict(
                    sport="tennis",
                    game=game,
                    key=f"tennis-{game}-{clip}",
                    start=0,
                    count=100,
                    fps=30,
                    source=HF
                    + TENNIS
                    + f"/resolve/main/game_level/test/@_data_game{game}__Clip{clip}.npy",
                )
            )
    for i, v in json.loads((ROOT / "manifest.json").read_text())["entries"].items():
        rows.append(
            dict(
                sport="basketball",
                game=v["video"]["path"],
                key="basket-" + i,
                start=30,
                count=100,
                fps=30,
                source=HF
                + BASKET
                + "/resolve/main/processed_data/test/@_data_"
                + i
                + ".npy",
            )
        )
    for start in [0, 800, 1600]:
        rows.append(
            dict(
                sport="badminton",
                game="video1",
                key=f"shuttle-{start}",
                start=start,
                count=100,
                fps=30,
                source=HF + ARCHIVE + "/resolve/main/images/test/video1_",
            )
        )
    return dict(
        windows=rows,
        threshold=32,
        height=720,
        horizons=[100, 250, 500, 1000, 2000],
        fps_note="25 verified for football, 30 nominal for other sports. Nearest frame, ties up.",
        policy="Every frame including cold start. A detection requires <=32 px at 720p. Both start and endpoint must match the same label. Missing outputs count as failures. Unlabeled frames reported separately. No filtering by difficulty. Short shards end at EOF.",
    )


def read(url, start=None, end=None):
    # Resume tensor downloads without showing reference heatmaps to the inference process.
    import hashlib

    cache = (
        ROOT / "ranges" / hashlib.sha256(f"{url} {start} {end}".encode()).hexdigest()
    )
    if start is None:
        return get_range(url, start, end)
    if cache.is_file() and cache.stat().st_size == end - start + 1:
        return cache.read_bytes()
    cache.parent.mkdir(exist_ok=True)
    raw = get_range(url, start, end)
    if "y_data" in url:
        temp = cache.with_suffix(".part")
        temp.write_bytes(raw)
        temp.replace(cache)
    return raw


def get_range(url, start=None, end=None):
    for i in range(5):
        try:
            headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
            r = requests.get(url, headers=headers, timeout=100)
            r.raise_for_status()
            if start is not None:
                assert (
                    r.status_code == 206
                    and r.headers["Content-Range"].startswith(f"bytes {start}-{end}/")
                    and len(r.content) == end - start + 1
                )
            return r.content
        except Exception:
            if i == 4:
                raise
            time.sleep(2**i)


def tensor(row, kind):
    url = row["source"].replace("@", kind)
    meta = ast.literal_eval(read(url, 0, 127)[10:].decode().strip())
    shape = meta["shape"]
    dtype = np.dtype(meta["descr"])
    stride = int(np.prod(shape[1:])) * dtype.itemsize
    first = row["start"]
    n = min(row["count"] - 2, shape[0] - first)
    assert n > 0 and not meta["fortran_order"] and dtype.kind in "fui"
    chunks = []
    prev = None
    for j in range(first, first + n, 10):
        size = min(10, first + n - j)
        b = read(url, 128 + j * stride, 127 + (j + size) * stride)
        m = (
            np.frombuffer(b, dtype).reshape(-1, 3, 288, 512)
            if kind == "x"
            else np.frombuffer(b, dtype).reshape(-1, 288, 512)
        )
        assert len(m) == size * 3
        assert np.array_equal(m[1:-2:3], m[3::3]) and np.array_equal(m[2:-1:3], m[4::3])
        if chunks:
            assert np.array_equal(prev, m[:2])
        prev = m[-2:].copy()
        a = m[
            np.r_[0, 1, np.arange(2, len(m), 3)]
            if not chunks
            else np.arange(2, len(m), 3)
        ]
        if kind == "x":
            chunks.append(
                np.clip(np.rint(a * 255), 0, 255).astype("uint8").transpose(0, 2, 3, 1)
            )
        else:
            for mask in a:
                y, x = np.where(mask > mask.max() * 0.5)
                chunks.append(
                    {1: [float(x.mean() * 2.5), float(y.mean() * 2.5)]}
                    if len(x)
                    else {}
                )
    return np.concatenate(chunks) if kind == "x" else chunks


def fetch(only=None):
    p = plan()
    path = ROOT / "selection.json"
    if path.exists():
        assert json.loads(path.read_text()) == p
    else:
        with path.open("x") as f:
            json.dump(p, f, indent=1)
    z = ballhd_data.setup()

    def task(r):
        key = r["key"]
        d = ROOT / key
        d.mkdir(exist_ok=True)
        try:
            if r["sport"] == "football":
                for start in range(r["start"], r["start"] + r["count"], 25):
                    names = [f"{j:06d}.jpg" for j in range(start, start + 25)]
                    if all((d / n).exists() for n in names):
                        continue
                    for n, b in zip(
                        names,
                        football_source.files(
                            z, [f"train/{key}/img1/{n}" for n in names]
                        ),
                        strict=True,
                    ):
                        (d / n).write_bytes(b)
            elif r["sport"] == "badminton":
                for i in range(r["start"], r["start"] + r["count"]):
                    target = d / f"{i:04d}.png"
                    if not target.exists():
                        b = read(r["source"] + target.name)
                        assert cv.imdecode(np.frombuffer(b, np.uint8), 1) is not None
                        target.write_bytes(b)
            elif not (d / "frames.npy").exists():
                np.save(d / "frames.npy", tensor(r, "x"))
            print("OK", key, flush=True)
        except Exception as e:
            print("ERROR", key, type(e), str(e)[:80], flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                task,
                (
                    r
                    for r in p["windows"][39:] + p["windows"][:39]
                    if not only or r["sport"] == only
                ),
            )
        )


if __name__ == "__main__":
    fetch()
