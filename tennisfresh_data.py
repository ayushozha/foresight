"""Freeze a cross-venue sample from a separate 2026 camera corpus. No labels opened here."""

import hashlib
import itertools
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path("results/tennisfresh")
PLAN = ROOT / "selection.json"
LOCK = Path("results/livehd/unified/freeze.json")
TRACK = "tennis-track-26"
VIDEO = "tennis-video-26"
N = 164
BUDGET = 960_000_000
STORAGE = 380_000_000


def read(p):
    return json.loads(p.read_text())


def put(path, x):
    if path.exists():
        if read(path) != x:
            raise ValueError("Changed frozen record " + str(path))
        return
    with path.open("x") as f:
        json.dump(x, f, allow_nan=False)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def metadata(repo):
    index = read(ROOT / (repo + ".json"))
    src = f"https://huggingface.co/datasets/yonggest/{repo}/resolve/{index['sha']}/"
    return {
        x["rfilename"]: dict(
            url=src + x["rfilename"], size=x["size"], sha=x["lfs"]["sha256"]
        )
        for x in index["siblings"]
        if "lfs" in x
    }


def freeze():
    photos = metadata(TRACK)
    movies = metadata(VIDEO)
    groups = defaultdict(dict)
    for path in photos:
        match = re.fullmatch(r"(.+)/([0-9]{8}_[A-Z]+_M\d+_S\d+_G\d+)-(\d+)\.jpg", path)
        if match:
            groups[match[2]][int(match[3])] = path
    if len(groups) != 4:
        raise ValueError("Incomplete cross-venue source list")
    rows = []
    for game, files in sorted(groups.items()):
        nums = sorted(files)
        runs = [
            [k for i, k in seq]
            for _, seq in itertools.groupby(enumerate(nums), lambda t: t[1] - t[0])
        ]
        run = max(runs, key=len)
        center = run[len(run) // 2]
        first = center - N // 2
        name = files[center]
        folder = name.rsplit("/", 1)[0]
        rows.append(
            dict(
                key=game,
                first=first,
                count=N,
                center=center,
                video=movies["games/" + game + ".mp4"],
                photo=photos[name],
                labels=photos[folder + "/_annotations.coco.json"],
            )
        )
    put(
        PLAN,
        dict(
            windows=rows,
            freeze=sha(LOCK.read_bytes()),
            radius=32,
            horizons=[100, 250, 500, 1000, 2000],
            policy="All four exact game-name matches in the two dataset indexes. First longest contiguous JPEG filename run per game, center +/- 82 frames using the original continuous video. Metadata only, no ball annotations or model outcomes used for selection. Verify alignment at the center JPEG. Cold starts and all failures count. Forecast identity is a proxy for a unique in-play ball. Multiple reference balls are ambiguous.",
        ),
    )
    return rows


def fetch(meta, start=0, end=None):
    if end is None:
        end = meta["size"]
    if not 0 <= start < end <= meta["size"]:
        raise ValueError("Invalid range")
    ledger = ROOT / "transfer.txt"
    used = sum(map(int, ledger.read_text().split())) if ledger.exists() else 0
    if used + end - start > BUDGET:
        raise OSError("Network budget")
    with ledger.open("a") as f:
        print(end - start, file=f)
    with requests.get(
        meta["url"],
        headers={"Range": f"bytes={start}-{end - 1}"},
        timeout=80,
        stream=True,
    ) as r:
        if (
            r.status_code != 206
            or r.headers.get("Content-Range")
            != f"bytes {start}-{end - 1}/{meta['size']}"
        ):
            raise ValueError("Range request failed " + str(r.status_code))
        b = r.raw.read(end - start)
        if len(b) != end - start:
            raise ValueError("Truncated response")
        if start == 0 and end == meta["size"] and sha(b) != meta["sha"]:
            raise ValueError("Digest mismatch")
        return b


class Reader:
    def __init__(self, meta):
        self.meta = meta
        self.cursor = 0
        self.cache = {}

    def seek(self, n, whence=0):
        self.cursor = [0, self.cursor, self.meta["size"]][whence] + n
        return self.cursor

    def tell(self):
        return self.cursor

    def readable(self):
        return True

    def seekable(self):
        return True

    def read(self, n):
        if self.cursor >= self.meta["size"]:
            return b""
        block = 2**21
        start = self.cursor // block * block
        if start not in self.cache:
            self.cache[start] = fetch(
                self.meta, start, min(start + block, self.meta["size"])
            )
        buf = self.cache[start][self.cursor - start : self.cursor - start + n]
        self.cursor += len(buf)
        return buf


def stage(row):
    import av

    key = row["key"]
    if (ROOT / (key + ".json")).exists():
        return
    r = Reader(row["video"])
    tmp = ROOT / (key + ".part.mp4")
    with av.open(r, format="mp4") as src:
        video = src.streams.video[0]
        fps = video.average_rate
        origin = video.start_time or 0
        base = video.time_base

        def number(pts):
            return round((pts - origin) * base * fps)

        print(key, video.cctx.width, video.cctx.height, fps, video.frames, flush=True)
        src.seek(origin + round((row["first"] - 3) / fps / base), stream=video)
        pts = []
        with av.open(str(tmp), "w") as out:
            line = out.add_stream_from_template(video)
            for packet in src.demux(video):
                if packet.pts is None:
                    continue
                pts.append(number(packet.pts))
                packet.stream = line
                out.mux(packet)
                if pts[-1] >= row["first"] + row["count"] + 12:
                    break
        pts.sort()
        if (
            pts[0] > row["first"]
            or pts[-1] < row["first"] + row["count"] - 1
            or [t for t in pts if t <= row["first"] + row["count"] + 2]
            != list(range(pts[0], row["first"] + row["count"] + 3))
        ):
            raise ValueError("Irregular frame sequence " + str(pts[:6]))
        if sum(f.stat().st_size for f in ROOT.glob("*") if f.is_file()) > STORAGE:
            raise OSError("Disk limit")
        data = dict(
            fps=float(fps),
            first=pts[0],
            frames=len(pts),
            sha=sha(tmp.read_bytes()),
            ranges={str(k): sha(v) for k, v in r.cache.items()},
        )
        path = ROOT / (key + ".mp4")
        tmp.rename(path)
        jpeg = ROOT / (key + ".jpg")
        if not jpeg.exists():
            jpeg.write_bytes(fetch(row["photo"]))
        put(ROOT / (key + ".json"), data)
        print("staged", key, data["first"], data["frames"], len(r.cache), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(stage, freeze()))
