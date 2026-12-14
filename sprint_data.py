"""Read consecutive TrackNet heatmaps and RGB frames from public NPY shards."""

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import requests

ROOT = Path("results/sprint")
D = ROOT / "data"


def tensor(url, n):
    for attempt in range(3):
        try:
            r = requests.get(url, headers={"Range": "bytes=0-127"}, timeout=25)
            assert r.status_code == 206
            info = ast.literal_eval(r.content[10:128].decode().strip())
            shape = (min(n, info["shape"][0]), *info["shape"][1:])
            dtype = np.dtype(info["descr"])
            size = int(np.prod(shape) * dtype.itemsize)
            r = requests.get(
                url, headers={"Range": f"bytes=128-{127 + size}"}, timeout=75
            )
            assert r.status_code == 206 and len(r.content) == size, (
                r.status_code,
                len(r.content),
                size,
            )
            return np.frombuffer(r.content, dtype).reshape(shape)
        except Exception as e:
            if attempt == 2:
                raise e


def load(item):
    sport, split, game, clip = item
    out = D / f"{split}-{sport}-{game}-{clip}.npz"
    if out.exists():
        return
    base = "https://huggingface.co/datasets/"
    url = base + (
        f"alekcode/tracknet/resolve/main/game_level/{split}/@_data_game{game}__Clip{clip}.npy"
        if sport == "tennis"
        else f"scoutaitpf/TrackNetBasketball/resolve/main/processed_data/{split}/@_data_{game}.npy"
    )
    try:
        n = 10
        x = tensor(url.replace("@", "x"), n)
        frames = (
            np.clip(np.rint(x * 255), 0, 255)
            .astype("uint8")
            .reshape(-1, 3, 288, 512)
            .transpose(0, 2, 3, 1)
        )
        y = tensor(url.replace("@", "y"), n).reshape(-1, 288, 512)
        pts = []
        for m in y:
            yy, xx = np.where(m > m.max() * 0.5)
            pts.append([xx.mean(), yy.mean()] if len(xx) else [-1, -1])
        np.savez_compressed(out, frames=frames, pts=pts, url=url)
        print(out, len(pts), flush=True)
    except Exception as e:
        print("failed", out, str(e)[:65], flush=True)


if __name__ == "__main__":
    items = (
        [("tennis", "train", i, 1) for i in (2, 3, 5, 6, 7, 8, 10)]
        + [("basket", "train", i, 1) for i in range(1, 6)]
        + [("basket", "test", i, 1) for i in range(1, 6)]
        + [("tennis", "test", i, j) for j in (1, 2, 3, 4) for i in (1, 4, 9)]
    )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(load, items))


def soccer():
    import csv

    rows = list(csv.DictReader((D / "soccer.csv").open()))
    for idx, key in enumerate(sorted({r["video_source"] for r in rows})):
        split = "train" if idx < 4 else "test"
        frames = []
        pts = []
        for r in sorted(
            (r for r in rows if r["video_source"] == key),
            key=lambda r: int(r["frame_index"]),
        ):
            i = int(r["frame_index"])
            if i >= 80:
                break
            file = D / Path(r["file_path"]).name
            assert i == len(frames) and file.exists(), file
            frames.append(
                cv.resize(cv.imread(str(file)), (512, 288), interpolation=cv.INTER_AREA)
            )
            if r["visibility"] == "visible":
                p = file.with_suffix(".txt").read_text().split()
                pts.append([float(p[1]) * 512, float(p[2]) * 288])
            else:
                pts.append([-1, -1])
        np.savez_compressed(
            D / f"{split}-soccer-{key[:5]}-1.npz", frames=frames, pts=pts, url=key
        )


def sequence(path):
    a = np.load(path)
    frames = a["frames"]
    pts = a["pts"]
    if "soccer" not in path.name:
        # TrackNet shards repeat two frames each step. Never count them twice.
        assert np.array_equal(frames[1:-2:3], frames[3::3]) and np.array_equal(
            frames[2:-1:3], frames[4::3]
        ), path
        idx = np.r_[0, 1, np.arange(2, len(frames), 3)]
        frames, pts = frames[idx], pts[idx]
    return frames, pts
