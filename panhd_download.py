"""Stream the Comfy-Org INT8 PAN2 distribution with SHA verification and a free-space guard."""

import argparse
import fcntl
import hashlib
import os
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REVISION = "318dce05ad26deaf6c5f44cb1c4cd63c93f30597"
REPO = "Comfy-Org/PAN2"
ROOT = Path("results/panhd/ComfyUI/models")
TEXT = "text_encoders/qwen3.5_9b_int8_convrot.safetensors"
MODEL = "diffusion_models/pan2_int8_convrot.safetensors"
VAE = "vae/wan2.2_vae.safetensors"
FILES = (TEXT, VAE, MODEL)
GIB = 1024**3
MINIMUM = 20 * GIB
CHUNK = 1024**2
BLOCK = 8 * CHUNK
WORKERS = 4


def room(path, incoming):
    if shutil.disk_usage(path).free - incoming < MINIMUM:
        raise OSError("Paused to preserve 20 GiB of free space")


def index():
    resp = requests.get(
        f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true",
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    if data["sha"] != REVISION or data["cardData"]["license"] != "apache-2.0":
        raise RuntimeError("Unexpected upstream revision or license")
    return {
        item["rfilename"]: item["lfs"]
        for item in data["siblings"]
        if item["rfilename"] in FILES
    }


def valid(path, info):
    if not path.is_file() or path.stat().st_size != info["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == info["sha256"]


def request_range(url, first, last, total):
    for failed in range(5):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={first}-{last}"},
                stream=True,
                timeout=120,
            ) as response:
                response.raise_for_status()
                if (
                    response.status_code != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {first}-{last}/{total}"
                ):
                    raise ValueError("Server did not provide the requested range")
                buf = bytearray()
                for data in response.iter_content(CHUNK):
                    if len(buf) + len(data) > last - first + 1:
                        raise ValueError("Overlong range")
                    buf.extend(data)
                if len(buf) != last - first + 1:
                    raise requests.ConnectionError("Truncated range")
                return buf
        except requests.RequestException as e:
            if failed == 4:
                raise RuntimeError(type(e).__name__) from None
            wait = (
                int(e.response.headers.get("Retry-After", "0"))
                if e.response is not None
                else 0
            )
            time.sleep(max(wait, 2 ** (failed + 1)))


def fetch(name, info, limit=None):
    path = ROOT / name
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if not valid(path, info):
            raise ValueError(f"Checksum mismatch: {name}")
        return
    tmp = path.with_suffix(".part")
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
    total = info["size"]
    first = tmp.stat().st_size if tmp.exists() else 0
    now = time.monotonic()
    target = min(total, limit or total)
    pos = first
    # Persist ranges in order so any terminal failure leaves a valid prefix.
    with tmp.open("ab") as f, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        queued = deque()
        ranges = iter(range(pos, target, BLOCK))

        def enqueue():
            offset = next(ranges, None)
            if offset is not None:
                queued.append(
                    pool.submit(
                        request_range,
                        url,
                        offset,
                        min(offset + BLOCK, target) - 1,
                        total,
                    )
                )

        for _ in range(WORKERS):
            enqueue()
        while queued:
            block = queued.popleft().result()
            room(path.parent, len(block))
            f.write(block)
            f.flush()
            pos += len(block)
            print(
                time.strftime("%Y-%m-%dT%H:%M:%S"),
                name,
                pos,
                total,
                round((pos - first) / 1e6 / (time.monotonic() - now), 2),
                "MB/s",
                flush=True,
            )
            enqueue()
    if target == total:
        if not valid(tmp, info):
            raise ValueError("Invalid file hash")
        tmp.rename(path)
        print("verified", name, flush=True)


def main(probe=False):
    info = index()
    if probe:
        fetch(TEXT, info[TEXT], limit=16 * CHUNK)
        return
    remaining = 0
    for name in FILES:
        p = ROOT / name
        if not p.exists():
            partial = p.with_suffix(".part")
            remaining += info[name]["size"] - (
                partial.stat().st_size if partial.exists() else 0
            )
    room(ROOT, remaining)
    for name in FILES:
        fetch(name, info[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--probe", action="store_true", help="download at most the first 16 MiB"
    )
    args = parser.parse_args()
    with (ROOT.parent.parent / "download.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.seek(0)
        lock.truncate()
        print(os.getpid(), file=lock, flush=True)
        main(args.probe)
