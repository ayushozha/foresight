"""Fetch only classifier train and validation images via pinned ZIP ranges."""

import io
import zipfile
from pathlib import Path

import requests

ROOT = Path("results/scenefinal")
URL = "https://huggingface.co/datasets/HES-XPLAIN/SportsImageClassification/resolve/2cdb92b3e2dcb5d1da1137a9ba32529c7db97937/SportsImageClassification.zip"
SIZE = 375577052
TAIL = 2**21


def block(start, end):
    path = ROOT / f"{start}-{end}.bytes"
    if not path.exists():
        if (
            sum(p.stat().st_size for p in ROOT.glob("*.bytes")) + end - start
            > 80_000_000
        ):
            raise RuntimeError("Transfer limit")
        with requests.get(
            URL, headers={"Range": f"bytes={start}-{end - 1}"}, stream=True, timeout=40
        ) as r:
            if (
                r.status_code != 206
                or r.headers["Content-Range"] != f"bytes {start}-{end - 1}/{SIZE}"
            ):
                raise RuntimeError(r.status_code)
            b = r.content
            if len(b) != end - start:
                raise RuntimeError("Incomplete download")
            path.write_bytes(b)
    return path.read_bytes()


def directory():
    with zipfile.ZipFile(io.BytesIO(block(SIZE - TAIL, SIZE))) as z:
        return z.infolist()


SPORTS = {"tennis": "tennis", "basketball": "basket", "cricket": "cricket"}


def groups():
    items = directory()
    for split in ["train", "valid"]:
        for sport, category in SPORTS.items():
            ids = [
                i
                for i, item in enumerate(items)
                if item.filename.startswith(f"{split}/{sport}/")
                and item.filename.endswith(".jpg")
            ]
            assert ids and len(ids) == ids[-1] - ids[0] + 1
            start = SIZE - TAIL + items[ids[0]].header_offset
            end = SIZE - TAIL + items[ids[-1] + 1].header_offset
            yield (start, end, items[ids[0] : ids[-1] + 1], category, split == "valid")


def images():
    for start, end, entries, label, dev in groups():
        stream = io.BytesIO(block(start, end) + block(SIZE - TAIL, SIZE))
        with zipfile.ZipFile(stream) as archive:
            for item in entries:
                at = archive.getinfo(item.filename)
                at.header_offset = item.header_offset + SIZE - TAIL - start
                at._end_offset = None
                yield archive.read(at), label, dev


if __name__ == "__main__":
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    tasks = list(groups())
    print([(a, b, len(c)) for a, b, c, *_ in tasks], flush=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda r: block(*r[:2]), tasks))
    print(Counter((label, dev) for _, label, dev in images()))
