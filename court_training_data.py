"""Sample nonoverlapping RGB triplets exclusively from TrackNet's train split."""

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from livehd_data import get_range

ROOT = Path("results/court")
TRAIN = (2, 3, 5, 6, 7)
DEV = (8, 10)
URL = "https://huggingface.co/datasets/alekcode/tracknet/resolve/cb68d033e00b128b69c6f36a2ba887903fc4f0bc/game_level/train/{}_data_game{}__Clip{}.npy"


def header(url):
    info = ast.literal_eval(get_range(url, 0, 127)[10:].decode().strip())
    dtype = np.dtype(info["descr"])
    assert not info["fortran_order"]
    return info["shape"][0], dtype, int(np.prod(info["shape"][1:])) * dtype.itemsize


def fetch(job):
    game, clip = job
    assert game in TRAIN + DEV
    urls = [URL.format(k, game, clip) for k in "xy"]
    meta = list(map(header, urls))
    assert meta[0][0] == meta[1][0]
    for i in (
        np.unique(np.linspace(0, max(0, (meta[0][0] - 1) // 3), 10, dtype=int)) * 3
    ):
        path = ROOT / f"{game}-{clip}-{i}.npz"
        if path.exists():
            continue
        arrays = []
        for url, (_, dtype, stride) in zip(urls, meta, strict=True):
            start = 128 + int(i) * stride
            raw = get_range(url, start, start + stride - 1)
            arrays.append(np.frombuffer(raw, dtype))
        rgb = arrays[0].reshape(3, 3, 288, 512).transpose(0, 2, 3, 1)
        frames = np.clip(np.rint(rgb[..., ::-1] * 255), 0, 255).astype("uint8")
        labels = []
        for mask in arrays[1].reshape(3, 288, 512):
            y, x = np.where(mask > mask.max() * 0.5)
            labels.append((x.mean(), y.mean()) if x.size else (-1, -1))
        tmp = path.with_suffix(".part.npz")
        np.savez_compressed(tmp, frames=frames, pts=labels)
        tmp.replace(path)
        print(path, flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, [(g, c) for c in (2, 3) for g in TRAIN + DEV]))
