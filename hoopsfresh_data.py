"""LaSOT CVPR 2019 basketball official test sequences only."""

import json
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

import football_source

ROOT = Path("results/hoopsfresh")
URL = "https://huggingface.co/datasets/l-lt/LaSOT/resolve/a97464600e8c1ab91eb91a47332a20732830585e/basketball.zip"
SIZE = 3932569125
SPLIT = (1, 6, 7, 11)
COUNT = 120
FPS = 30
PLAN = {
    "source": URL,
    "split": "https://github.com/visionml/pytracking/blob/master/pytracking/evaluation/lasotdataset.py",
    "ids": SPLIT,
    "first": 1,
    "last": COUNT,
    "fps": FPS,
    "rate": "nominal, no frame timestamps",
    "policy": "Use all four test sequences in numeric order, first 120 consecutive frames each, including cold start. Every nonzero ground truth box without full occlusion or out-of-view flag counts. Original 32px radius at 1280x720, same-frame and future target both required. No exclusions on outcomes. Flag any overlap with prior footage.",
}


def fetch(a, b):
    assert 0 <= a < b <= SIZE and b - a < 40_000_000
    with requests.get(
        URL, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=50, stream=True
    ) as r:
        assert (
            r.status_code == 206
            and r.headers["Content-Range"] == f"bytes {a}-{b - 1}/{SIZE}"
        )
        raw = r.content
        assert len(raw) == b - a
        return raw


def index():
    ROOT.mkdir(exist_ok=True)
    plan = ROOT / "selection.json"
    if not plan.exists():
        plan.write_text(json.dumps(PLAN, indent=1))
    assert json.loads(plan.read_text()) == json.loads(json.dumps(PLAN))
    tail = ROOT / "index.bin"
    if not tail.exists():
        tail.write_bytes(fetch(SIZE - 6000000, SIZE))
    obj = football_source.Reader.__new__(football_source.Reader)
    obj.tail = tail.read_bytes()
    obj.pos = 0
    obj.length = SIZE
    return zipfile.ZipFile(obj)


def stage():
    z = index()
    jobs = []
    for i in SPLIT:
        pre = f"basketball-{i}/"
        names = [
            pre + s
            for s in [
                "full_occlusion.txt",
                "groundtruth.txt",
                *(f"img/{j:08d}.jpg" for j in range(1, COUNT + 1)),
            ]
        ]
        for batch in (
            [pre + "nlp.txt", pre + "out_of_view.txt"],
            *(names[j : j + 35] for j in range(0, len(names), 35)),
        ):
            jobs.append([z.getinfo(path) for path in batch])

    def task(entries):
        if all(
            (ROOT / e.filename).exists()
            and zlib.crc32((ROOT / e.filename).read_bytes()) == e.CRC
            for e in entries
        ):
            return
        a = entries[0].header_offset
        b = entries[-1].header_offset + entries[-1].compress_size + 512
        for n in range(3):
            try:
                raw = fetch(a, b)
                break
            except Exception:
                if n == 2:
                    raise
                time.sleep(1 + n)
        for e in entries:
            assert e.compress_type == zipfile.ZIP_STORED
            j = e.header_offset - a + 30 + len(e.filename)
            data = raw[j : j + e.file_size]
            assert zlib.crc32(data) == e.CRC
            p = ROOT / e.filename
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(data)
        print(entries[0].filename, len(raw), flush=True)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(task, jobs))


if __name__ == "__main__":
    stage()
