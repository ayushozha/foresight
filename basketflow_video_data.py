"""Stage an unscored TrackNetBasketball training shard as a local holdout only."""

import ast
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from basketflow_data import ROOT, save
from livehd_data import get_range

VIDEO = ROOT / "video"
SELECT = VIDEO / "selection.json"
FREEZE = VIDEO / "freeze.json"
COMMIT = VIDEO / "commit.json"
BASE = "https://huggingface.co/datasets/scoutaitpf/TrackNetBasketball/resolve/53e0b980a5710aa0be51386b5393ad7c8ed24a96/processed_data/train/"
LENGTH = 90


def plan():
    VIDEO.mkdir(exist_ok=True)
    meta = requests.get(BASE + "manifest.json", timeout=20).json()["entries"]["6"]
    assert meta["video"]["path"] == "validation/game_94/video/clip_094.mp4"
    save(
        SELECT,
        {
            "source": BASE,
            "manifest": meta,
            "window": [0, LENGTH],
            "sampling": "30 ordered RGB triplets taken at offsets 0,3,...87, half-open [0,90), 512x288. Heatmaps only after committing predictions. Nominal 30fps. This is a locally unused train shard, not a new source.",
            "development": [
                "TrackNet train 5 first 12 images",
                "Boston–NY Game 4 237 ordered, sampled images",
            ],
            "repeat": [
                "all prior TrackNet test 5x100 windows",
                "all 64 already scored Orlando sampled images, grouped by play, file-number order",
            ],
            "scoring": "32px at 720p, no warmup exclusions. Labeled detection and correct start plus endpoint forecasts on continuous frames. NBA frames have irregular gaps, score detection only with history reset for >5-frame gaps. No automatic routing or player input. Choose temporal strength by average detection rate over two development sources. No changes based on test. Report unverified, missing and wrong.",
        },
    )


def stage(kind):
    assert kind in ("x", "y")
    if kind == "y":
        assert COMMIT.exists()
    url = BASE + kind + "_data_6.npy"
    info = ast.literal_eval(get_range(url, 0, 127)[10:].decode().strip())
    shape = info["shape"]
    dtype = np.dtype(info["descr"])
    assert not info["fortran_order"] and shape[0] >= LENGTH
    stride = int(np.prod(shape[1:]) * dtype.itemsize)

    def fetch(i):
        path = VIDEO / f"{kind}_{i:03d}.npy"
        if path.exists():
            return
        raw = get_range(url, 128 + i * stride, 127 + (i + 1) * stride)
        m = np.frombuffer(raw, dtype=dtype)
        if kind == "x":
            values = (
                np.clip(np.rint(m.reshape(3, 3, 288, 512) * 255), 0, 255)
                .astype("uint8")
                .transpose(0, 2, 3, 1)[..., ::-1]
            )
        else:
            values = []
            for mask in m.reshape(3, 288, 512):
                y, x = np.where(mask > mask.max() * 0.5)
                values.append(
                    [float(x.mean() * 2.5), float(y.mean() * 2.5)]
                    if len(x)
                    else [-1, -1]
                )
        np.save(path, values)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, range(0, LENGTH, 3)))


def fresh(kind):
    return np.concatenate(
        [np.load(VIDEO / f"{kind}_{i:03d}.npy") for i in range(0, LENGTH, 3)]
    )


if __name__ == "__main__":
    plan()
    stage("x")
