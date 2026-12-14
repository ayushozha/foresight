"""Read clips from the SoccerNet training archive using the existing CRC-checked reader."""

import configparser
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import football_source as s

ROOT = Path("results/ballhd")
URL = (
    "https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/resolve/main/train.zip"
)


def setup():
    ROOT.mkdir(exist_ok=True)
    s.ROOT = ROOT
    s.URL = URL
    if not (ROOT / "index.bin").exists():
        v = s.Reader()
        (ROOT / "index.bin").write_bytes(v.tail)
        (ROOT / "length.txt").write_text(str(v.length))
    return s.index()


def metadata(z):
    ids = sorted(p.split("/")[1] for p in z.namelist() if p.endswith("/gt/gt.txt"))

    def task(i):
        dest = ROOT / i
        dest.mkdir(exist_ok=True)
        paths = ["gameinfo.ini", "seqinfo.ini"]
        if not all((dest / p).exists() for p in paths):
            for p, val in zip(
                paths, s.files(z, [f"train/{i}/{p}" for p in paths]), strict=True
            ):
                (dest / p).write_bytes(val)
        conf = configparser.ConfigParser(interpolation=None)
        conf.read([dest / p for p in paths])
        return conf["Sequence"]["gameid"], i

    games = defaultdict(list)
    with ThreadPoolExecutor(5) as pool:
        for game, i in pool.map(task, ids):
            games[game].append(i)
    print({k: len(v) for k, v in games.items()})
    (ROOT / "games.json").write_text(json.dumps(games, indent=1))


TRAIN = [f"SNMOT-{i:03d}" for i in range(60, 75)]
DEV = [f"SNMOT-{i:03d}" for i in range(75, 78)]
WINDOWS = [95, 225, 380, 530, 680]


def download(windows=WINDOWS, frames=16, clips=TRAIN + DEV):
    if not set(clips).issubset(TRAIN + DEV):
        raise ValueError("Reserved game excluded")
    z = setup()

    def task(job):
        i, j = job
        dest = ROOT / i
        names = (
            ["gt/gt.txt"]
            if not j
            else [f"img1/{k:06d}.jpg" for k in range(j, j + frames)]
        )
        if all((dest / Path(n).name).exists() for n in names):
            return
        for p, v in zip(
            names, s.files(z, [f"train/{i}/{n}" for n in names]), strict=True
        ):
            (dest / Path(p).name).write_bytes(v)
        print(i, j, flush=True)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(task, [(i, j) for j in [0, *windows] for i in clips]))


EXTRA = [25, 56, 125, 174, 255, 300, 343, 402, 456, 503, 587, 615, 646, 706]

if __name__ == "__main__":
    metadata(setup())
    download()
    download(EXTRA, 6, TRAIN)
