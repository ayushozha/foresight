"""Stage raw reference bytes in an isolated process, without reading any positions."""

import ast
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from livehd_data import plan, read


def fetch(r):
    url = r["source"].replace("@", "y")
    meta = ast.literal_eval(read(url, 0, 127)[10:].decode().strip())
    stride = int(np.prod(meta["shape"][1:])) * np.dtype(meta["descr"]).itemsize
    first = r["start"]
    n = min(r["count"] - 2, meta["shape"][0] - first)
    for j in range(first, first + n, 10):
        size = min(10, first + n - j)
        read(url, 128 + j * stride, 127 + (j + size) * stride)
    print(r["key"], flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, [r for r in plan()["windows"] if "@" in r["source"]]))
