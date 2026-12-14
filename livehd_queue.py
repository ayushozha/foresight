"""Process all predeclared pending windows as their source downloads finish."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from shutil import copyfile

import numpy as np

from livehd_audit import LOCK, ROOT, digest, inputs, manifest, windows


def ready(sport):
    for row in windows(sport):
        for p in inputs(row):
            if not p.is_file() or not p.stat().st_size:
                return False
            if p.suffix == ".npy":
                try:
                    np.load(p, mmap_mode="r")
                except (OSError, ValueError, EOFError):
                    return False
            if p.suffix == ".png":
                with p.open("rb") as f:
                    f.seek(-8, 2)
                    if f.read(4) != b"IEND":
                        return False
    return True


def normalize(frames):
    # Both TrackNet sources store RGB. Match the channel order of cv.VideoCapture.
    raw = frames.with_name("raw_rgb.npy")
    if not raw.exists():
        tmp = raw.with_suffix(".tmp")
        copyfile(frames, tmp)
        tmp.replace(raw)
    arr = np.load(raw, mmap_mode="r")
    assert arr.ndim == 4 and arr.shape[-1] == 3 and arr.dtype == np.uint8
    tmp = frames.with_name("bgr.tmp.npy")
    np.save(tmp, np.ascontiguousarray(arr[..., ::-1]))
    tmp.replace(frames)
    return {"raw_rgb": digest(raw), "input_bgr": digest(frames), "frames": len(arr)}


def process(kind, sport):
    print(time.ctime(), kind, sport, flush=True)
    subprocess.run([sys.executable, "livehd_audit.py", kind, sport], check=True)


def monitor():
    pending = ["tennis", "basketball", "badminton"]
    assert manifest() == json.loads(LOCK.read_text())
    print("Frozen", digest(LOCK), flush=True)
    while pending:
        for sport in list(pending):
            dest = ROOT / ("run-" + sport)
            if (dest / "report.json").exists():
                pending.remove(sport)
                continue
            if not ready(sport):
                continue
            if not (dest / "commit.json").exists():
                if sport in ["tennis", "basketball"]:
                    policy = ROOT / "tensor-policy.json"
                    assert json.loads(policy.read_text())["adapter"] == digest(__file__)
                    record = ROOT / (sport + "-channels.json")
                    maps = {r["key"]: normalize(inputs(r)[0]) for r in windows(sport)}
                    if record.exists():
                        assert maps == json.loads(record.read_text())
                    else:
                        with record.open("x") as f:
                            json.dump(maps, f)
                process("predict", sport)
            if sport != "badminton" and len(sys.argv) == 3:
                try:
                    os.kill(int(sys.argv[1]), 0)
                except ProcessLookupError:
                    pass
                else:
                    finished = set(Path(sys.argv[2]).read_text().splitlines())
                    if not all(r["key"] in finished for r in windows(sport)):
                        continue
            process("score", sport)
            pending.remove(sport)
        if pending:
            time.sleep(15)


if __name__ == "__main__":
    monitor()
