"""Cricket reference agreement protocol. No model fitting or prediction.

Use all complete test clips with a byte-matched third-party CSV. Coordinates
are machine-generated pseudo-labels. Missing labels do not prove absence.
"""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path("results/cricket_hd")
REPO = "hemanth-sunkireddy/Cricket-Ball-Tracking"
REV = "b0f1002694944abaedfe659bded72e1715c46faa"
RAW = f"https://raw.githubusercontent.com/{REPO}/{REV}"
NAME = "hemanth-sunkireddy.json"
HORIZONS = (100, 250, 500, 1000, 2000)
MANIFEST = ROOT / "selection.json"


def blob(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def inputs(row):
    return [Path(row["video"]), Path(row["reference"])]


def frames(row):
    cap = cv.VideoCapture(str(inputs(row)[0]))
    try:
        for i in range(row["count"]):
            ok, img = cap.read()
            if not ok or img.shape[:2] != (row["height"], row["width"]):
                raise ValueError(f"Unexpected frame {i} in {row['key']}")
            if abs(cap.get(cv.CAP_PROP_POS_MSEC) - row["times_ms"][i]) > 0.1:
                raise ValueError("Frame timestamp mismatch")
            yield img
        if cap.grab():
            raise ValueError("Extra decoded frames")
    finally:
        cap.release()


def targets(row):
    """Absolute frame index nearest each horizon by decoded PTS, ties forward."""
    t = np.asarray(row["times_ms"])
    due = t[:, None] + HORIZONS
    hi = np.searchsorted(t, due).clip(1, len(t) - 1)
    idx = np.where(t[hi] - due <= due - t[hi - 1] + 1e-5, hi, hi - 1)
    return np.where(due > t[-1] + 1e-5, -1, idx)


def truth(row):
    """Return another tracker's output only. Never treat as human ground truth."""
    path = inputs(row)[1]
    if blob(path) != row["reference_blob"]:
        raise ValueError("Reference CSV changed")
    values = np.loadtxt(path, delimiter=",", skiprows=1, dtype=int)
    if values.shape != (row["count"], 4) or not np.array_equal(
        values[:, 0], np.arange(len(values))
    ):
        raise ValueError("Reference index mismatch")
    out = []
    for _, x, y, visible in values:
        if visible == 0 and x == y == -1:
            out.append({})
        elif visible == 1 and 0 <= x < row["width"] and 0 <= y < row["height"]:
            out.append(
                {"1": [float(x) * 1280 / row["width"], float(y) * 720 / row["height"]]}
            )
        else:
            raise ValueError("Invalid reference annotation")
    return out


def plan():
    d = json.loads(MANIFEST.read_text())
    if d["revision"] != REV or d["horizons"] != list(HORIZONS):
        raise ValueError("Manifest mismatch")
    return d


def prepare():
    index = json.loads((ROOT / NAME).read_text())
    if index["sha"] != REV or index.get("truncated"):
        raise ValueError("Incomplete source tree")
    files = {r["path"]: r["sha"] for r in index["tree"] if r["type"] == "blob"}
    videos = [
        name
        for name in files
        if name.startswith("test_dataset/")
        and Path(name).suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")
    ]
    known = {files[name] for name in videos}
    local = {blob(p): p for p in sorted(Path("clips").glob("cricket*.mp4"))}
    if known - local.keys():
        raise FileNotFoundError("Missing cricket test video")
    explored = set(json.loads(Path("results/transfer.json").read_text()))
    rows = []
    for name in sorted(videos, key=lambda n: int(Path(n).stem)):
        video = local[files[name]]
        ident = Path(name).stem
        ref = "annotations/" + ident + ".csv"
        csv = Path("cricket") / (ident + ".csv")
        if blob(csv) != files[ref]:
            raise ValueError(f"CSV does not match {ref}")
        cap = cv.VideoCapture(str(video))
        width, height = int(cap.get(3)), int(cap.get(4))
        fps = cap.get(cv.CAP_PROP_FPS)
        times = []
        try:
            while cap.grab():
                times.append(round(cap.get(cv.CAP_PROP_POS_MSEC), 6))
        finally:
            cap.release()
        if len(times) < 2 or np.min(np.diff(times)) <= 0:
            raise ValueError("Invalid timestamps")
        key = "cricket-" + ident
        n = video.stem.removeprefix("cricket")
        generated = (Path("results") / video.stem / "output.mp4").exists()
        row = {
            "sport": "cricket",
            "game": "unknown",
            "key": key,
            "start": 0,
            "count": len(times),
            "fps": fps,
            "times_ms": times,
            "width": width,
            "height": height,
            "source": RAW + "/" + name,
            "video": str(video),
            "video_blob": files[name],
            "local_source": video.with_suffix(".url").read_text().strip(),
            "reference": str(csv),
            "reference_source": RAW + "/" + ref,
            "reference_blob": files[ref],
            "previous_transfer": n in explored,
            "previous_generation": generated,
            "variable_fps": bool(np.ptp(np.diff(times)) > 0.1),
        }
        truth(row)
        rows.append(row)
        print(key, len(times), flush=True)
    d = {
        "revision": REV,
        "source": f"https://github.com/{REPO}/tree/{REV}",
        "windows": rows,
        "threshold": 32,
        "height": 720,
        "horizons": list(HORIZONS),
        "policy": "All upstream test videos, every decoded frame including cold start. Machine reference agreement only. Same 32-pixel radius at 720p for start and endpoint. Missing outputs count as misses on reference-positive opportunities. Nonpositive references remain unknown. Retain previously explored clips and flag them.",
        "fps_note": "Average FPS for streaming. Use targets(row) for nearest PTS, ties forward. Unknown match identities, 15 distinct files.",
    }
    if MANIFEST.exists():
        if plan() != d:
            raise ValueError("Frozen selection changed")
    else:
        with MANIFEST.open("x") as f:
            json.dump(d, f, allow_nan=False, indent=1)
    return d


if __name__ == "__main__":
    prepare()
