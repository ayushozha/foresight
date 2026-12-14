"""Read original-resolution TrackNet training footage and seal an external holdout."""

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from court_training_data import DEV, TRAIN
from football_source import Reader
from gsr_predict import bind
from livehd_audit import digest

ROOT = Path("results/courthd")
BASE = "https://www.kaggle.com/api/v1/datasets/download/"
ARCHIVES = {
    "train": ("sofuskonglevoll/tracknet-tennis", 2566413308, 3000000),
    "cross": ("gastonarielfrancois/tenis-backview", 90223597, 4096),
}
LENGTH = 48


def fetch(key, start, stop):
    repo, length, _ = ARCHIVES[key]
    assert 0 <= start < stop <= length
    for attempt in range(5):
        try:
            with requests.get(
                BASE + repo,
                headers={"Range": f"bytes={start}-{stop - 1}"},
                timeout=90,
                stream=True,
            ) as r:
                r.raise_for_status()
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range")
                    != f"bytes {start}-{stop - 1}/{length}"
                ):
                    raise ValueError("archive changed")
                data = r.content
                if len(data) != stop - start:
                    raise IOError("short read")
                return data
        except (requests.RequestException, IOError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def archive(key):
    _, length, n = ARCHIVES[key]
    file = ROOT / (key + ".index")
    if not file.exists():
        file.write_bytes(fetch(key, length - n, length))
    reader = Reader.__new__(Reader)
    reader.tail = file.read_bytes()
    reader.length = length
    reader.pos = 0
    return zipfile.ZipFile(reader)


def plan():
    ROOT.mkdir(parents=True, exist_ok=True)
    with archive("cross") as z:
        videos = sorted(k for k in z.namelist() if k.endswith(".mp4"))
        assert len(videos) == 10
        for v in videos:
            for part in ("ball", "player", "court"):
                assert v[:-4] + "_" + part + ".csv" in z.namelist()
    with archive("train") as z:
        clips = {}
        for g in TRAIN + DEV:
            prefix = f"Dataset/game{g}/"
            for k in z.namelist():
                if k.startswith(prefix) and k.endswith("Label.csv"):
                    folder = k.rsplit("/", 1)[0]
                    frames = sorted(
                        p
                        for p in z.namelist()
                        if p.startswith(folder + "/") and p.endswith(".jpg")
                    )
                    i = max(0, (len(frames) - LENGTH) // 2)
                    clips[folder] = frames[i : i + LENGTH]
    bind(
        ROOT / "plan.json",
        dict(
            archives={
                k: [v[0], v[1], digest(ROOT / (k + ".index"))]
                for k, v in ARCHIVES.items()
            },
            train=list(TRAIN),
            development=list(DEV),
            clips=clips,
            unseen=videos,
            policy="Use the central 48 frames of every train and development clip, all frames of every external video including warm-up, wrong positions and misses. No training or model selection on external footage. Score 32 px at 1280x720, all five horizons with true video timestamps or reported FPS.",
        ),
    )
    return clips, videos


class Slice(io.BytesIO):
    def __init__(self, data, offset):
        super().__init__(data)
        self.offset = offset

    def seek(self, offset, whence=0):
        return (
            super().seek(offset - self.offset if whence == 0 else offset, whence)
            + self.offset
        )

    def tell(self):
        return super().tell() + self.offset


def block(key, z, names):
    entries = [z.getinfo(k) for k in names]
    start = min(t.header_offset for t in entries)
    end = min(
        ARCHIVES[key][1], max(t.header_offset + t.compress_size + 512 for t in entries)
    )
    part = fetch(key, start, end)
    prev = z.fp
    try:
        z.fp = Slice(part, start)
        return [z.read(k) for k in names]
    finally:
        z.fp = prev


def train_clip(item):
    k, names = item
    folder = ROOT / k
    folder.mkdir(parents=True, exist_ok=True)
    with archive("train") as z:
        for group in [[k + "/Label.csv"], names]:
            if all((ROOT / n).exists() for n in group):
                import zlib

                assert all(
                    zlib.crc32((ROOT / n).read_bytes()) == z.getinfo(n).CRC
                    for n in group
                )
                continue
            for name, data in zip(group, block("train", z, group), strict=True):
                tmp = (ROOT / name).with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(ROOT / name)
    print(k, len(names), flush=True)


def cross(name):
    path = ROOT / name
    with archive("cross") as z:
        if not path.exists():
            data = block("cross", z, [name])[0]
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(data)
            tmp.replace(path)
        import zlib

        assert zlib.crc32(path.read_bytes()) == z.getinfo(name).CRC
    print(name, flush=True)


if __name__ == "__main__":
    clips, videos = plan()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(train_clip, clips.items()))
        list(pool.map(cross, videos))
    bind(ROOT / "videos.json", {v: digest(ROOT / v) for v in videos})
