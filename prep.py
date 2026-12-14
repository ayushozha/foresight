import json
import subprocess
from pathlib import Path

from engine import cv, plain
from tracking import track


def encode(path, out):
    if out.exists():
        return
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(path),
            "-t",
            "22",
            "-an",
            "-vf",
            "scale='min(1280,iw)':-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
        timeout=90,
    )


def enrich(path, r):
    cap = cv.VideoCapture(str(path))
    r.update(width=int(cap.get(3)), height=int(cap.get(4)))
    cap.release()
    r.update(plain(track(path, r)))
    return r


if __name__ == "__main__":
    data = json.load(open("results/initial.json"))
    for n, r in data.items():
        path = Path("clips/" + n + ".mp4")
        enrich(path, r)
        encode(path, Path("results/" + n + ".mp4"))
    Path("results/scores.json").write_text(json.dumps(data, indent=2))
