"""Preserve completed heatmap bytes with gzip and verify content before replacing."""

import ast
import gzip
import hashlib
import sys

import numpy as np

from livehd_audit import ROOT, digest, windows


def compact(path, restore=False):
    archive = path.with_suffix(".gz")
    if restore:
        if path.exists():
            return 0
        with gzip.open(archive, "rb") as f:
            raw = f.read()
        assert (
            hashlib.sha256(raw).hexdigest() == path.with_suffix(".sha256").read_text()
        )
        with path.open("xb") as f:
            f.write(raw)
        return -len(raw)
    if not path.exists() and archive.is_file():
        with gzip.open(archive, "rb") as f:
            assert (
                hashlib.sha256(f.read()).hexdigest()
                == path.with_suffix(".sha256").read_text()
            )
        return 0
    sha = digest(path)
    original = path.stat().st_size
    with gzip.open(archive, "wb", compresslevel=1) as f:
        f.write(path.read_bytes())
    with gzip.open(archive, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == sha == digest(path)
    path.with_suffix(".sha256").write_text(sha)
    path.unlink()
    return original - archive.stat().st_size


def run(sport, restore=False):
    assert (
        sport in ["tennis", "basketball"]
        and (ROOT / f"run-{sport}/report.json").exists()
    )
    saved = 0
    for row in windows(sport):
        assert (ROOT / "labels" / (row["key"] + ".json")).exists()
        url = row["source"].replace("@", "y")

        def cache(first, last):
            return (
                ROOT
                / "ranges"
                / hashlib.sha256(f"{url} {first} {last}".encode()).hexdigest()
            )

        info = ast.literal_eval(cache(0, 127).read_bytes()[10:].decode().strip())
        stride = int(np.prod(info["shape"][1:])) * np.dtype(info["descr"]).itemsize
        first = row["start"]
        length = min(row["count"] - 2, info["shape"][0] - first)
        for j in range(first, first + length, 10):
            end = min(j + 10, first + length)
            saved += compact(cache(128 + j * stride, 127 + end * stride), restore)
    print(sport, saved, "bytes reclaimed")


if __name__ == "__main__":
    run(sys.argv[1], "--restore" in sys.argv)
