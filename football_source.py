"""Read official SoccerNet test clip files with bounded HTTP range requests."""

import hashlib
import io
import json
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path("results/audit")
URL = "https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/resolve/main/test.zip"


class Reader(io.RawIOBase):
    def __init__(self):
        self.session = requests.Session()
        r = self.session.get(URL, headers={"Range": "bytes=-8388608"}, timeout=90)
        assert r.status_code == 206
        self.length = int(r.headers["Content-Range"].split("/")[-1])
        self.tail = r.content
        self.pos = 0

    def seekable(self):
        return True

    def seek(self, n, whence=0):
        self.pos = [0, self.pos, self.length][whence] + n
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        start = self.pos
        self.pos = min(self.length, start + n) if n >= 0 else self.length
        if start < self.length - len(self.tail):
            raise ValueError("outside index")
        return self.tail[start - self.length : self.pos - self.length or None]


def index():
    r = Reader.__new__(Reader)
    r.tail = (ROOT / "index.bin").read_bytes()
    r.length = int((ROOT / "length.txt").read_text())
    r.pos = 0
    return zipfile.ZipFile(r)


def files(z, paths):
    entries = [z.getinfo(p) for p in paths]
    start = min(f.header_offset for f in entries)
    end = max(f.header_offset + f.compress_size + 512 for f in entries)
    for retry in range(4):
        try:
            r = requests.get(URL, headers={"Range": f"bytes={start}-{end}"}, timeout=75)
            assert r.status_code == 206 and r.headers["Content-Range"].startswith(
                f"bytes {start}-"
            ), r.status_code
            data = r.content
            out = []
            for f in entries:
                offset = f.header_offset - start
                n, m = struct.unpack_from("<HH", data, offset + 26)
                i = offset + 30 + n + m
                raw = data[i : i + f.compress_size]
                val = zlib.decompress(raw, -15) if f.compress_type == 8 else raw
                assert zlib.crc32(val) == f.CRC
                out.append(val)
            return out
        except Exception:
            if retry == 3:
                raise
            time.sleep(2**retry)


def fetch():
    z = index()
    ids = sorted(p.split("/")[1] for p in z.namelist() if p.endswith("/gt/gt.txt"))
    plan = {
        "source": URL,
        "clips": ids,
        "windows": [100, 370, 640],
        "frames": 15,
        "warmup": 5,
        "horizons": [1, 3, 6],
        "hit_radius_720p": 32,
        "primary": "Correct start AND endpoint for +3 frames, no dropped eligible examples. Compare with constant velocity using identical tracks. Count visible misses, wrong locations and outputs on unlabeled frames separately. No exclusions by outcome.",
        "freeze": hashlib.sha256((ROOT / "freeze.json").read_bytes()).hexdigest(),
    }
    if (ROOT / "plan.json").exists():
        assert json.loads((ROOT / "plan.json").read_text()) == plan
    else:
        with (ROOT / "plan.json").open("x") as f:
            json.dump(plan, f, indent=1)

    def task(job):
        i, j = job
        dest = ROOT / i
        dest.mkdir(exist_ok=True)
        names = (
            ["gameinfo.ini", "seqinfo.ini", "gt/gt.txt"]
            if j == 0
            else [f"img1/{k:06d}.jpg" for k in range(j, j + plan["frames"])]
        )
        if all((dest / Path(p).name).exists() for p in names):
            return
        try:
            for p, b in zip(
                names, files(z, [f"test/{i}/{p}" for p in names]), strict=True
            ):
                (dest / Path(p).name).write_bytes(b)
        except Exception as e:
            print("FAILED", i, j, str(e)[:60], flush=True)

    with ThreadPoolExecutor(5) as ex:
        list(ex.map(task, [(i, j) for i in ids for j in [*plan["windows"], 0]]))


if __name__ == "__main__":
    if not (ROOT / "index.bin").exists():
        v = Reader()
        (ROOT / "index.bin").write_bytes(v.tail)
        (ROOT / "length.txt").write_text(str(v.length))
    fetch()
