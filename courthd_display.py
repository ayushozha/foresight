"""Blind video replay based on actual presented frames instead of packet count."""

import json
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np

from courthd_blind import ENGINES, FOLDER, ROOT, freeze, record
from gsr_predict import bind
from livehd_audit import digest, save


def ffprobe(path, mode, fields):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_" + mode,
            "-show_entries",
            fields,
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(raw)


def timeline(path):
    src = ffprobe(
        path,
        "packets",
        "packet=pts,flags:stream=time_base,nb_frames,duration_ts,start_pts",
    )
    (stream,) = src["streams"]
    packets = src["packets"]
    shown = sorted(p["pts"] for p in packets if "D" not in p["flags"])
    omitted = [p for p in packets if "D" in p["flags"]]
    if any(
        stream["start_pts"] <= p["pts"] < stream["start_pts"] + stream["duration_ts"]
        for p in omitted
    ):
        raise ValueError("Unexpected in-range discard packet")
    frames = ffprobe(path, "frames", "frame=best_effort_timestamp")["frames"]
    pts = [f["best_effort_timestamp"] for f in frames]
    if (
        pts != shown
        or int(stream["nb_frames"]) != len(packets)
        or not np.all(np.diff(pts) > 0)
    ):
        raise ValueError("Unexpected display timeline")
    ms = (np.asarray(pts) * float(Fraction(stream["time_base"]) * 1000)).tolist()
    return dict(stream=stream, discarded=omitted, pts=pts, ms=ms)


def check(d, clock):
    n = len(clock["pts"])
    if set(d["rows"]) != set(ENGINES) or len(d["times"]) != n:
        raise ValueError("Incomplete models or timestamps")
    np.testing.assert_allclose(d["times"], clock["ms"], atol=0.001, rtol=0)
    for batch in d["rows"].values():
        if [r["frame"] for r in batch] != list(range(n)):
            raise ValueError("Missing or repeated presentation frame")


def predict(name, clock):
    cap = cv.VideoCapture(str(ROOT / name))
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if not 1 <= fps <= 240 or int(cap.get(cv.CAP_PROP_FRAME_COUNT)) != int(
            clock["stream"]["nb_frames"]
        ):
            raise ValueError("Unexpected container metadata")
        streams = {k: make(fps) for k, make in ENGINES.items()}
        rows = {k: [] for k in streams}
        times = []
        for j, stamp in enumerate(clock["ms"]):
            ok, im = cap.read()
            if not ok or abs(cap.get(cv.CAP_PROP_POS_MSEC) - stamp) > 0.001:
                raise ValueError(f"Frame mismatch at {j}")
            times.append(cap.get(cv.CAP_PROP_POS_MSEC))
            for k in list(streams)[:: (1 if len(times) % 2 else -1)]:
                out = record(streams[k].step(im.copy()))
                if out["frame"] != j:
                    raise ValueError("Non-causal index")
                rows[k].append(out)
            if len(times) % 200 == 0:
                print(name, len(times), flush=True)
        if cap.read()[0]:
            raise ValueError("Unexpected trailing frame")
        return dict(name=name, rows=rows, shape=im.shape[:2], fps=fps, times=times)
    finally:
        cap.release()


def lock():
    files = [
        Path(__file__),
        Path("courthd_review.py"),
        FOLDER / "freeze.json",
        FOLDER / "video1.mp4.json",
    ]
    bind(
        FOLDER / "display_lock.json",
        dict(
            files={str(p): digest(p) for p in files},
            rule="All presentation frames. FFmpeg best effort timestamps equal sorted non-discarded PTS. Original OpenCV FPS and timestamps within 1 microsecond per frame.",
        ),
    )


def run():
    names = freeze()
    lock()
    files = {}
    clocks = {}
    for name in names:
        path = FOLDER / (name + ".json")
        manifest = FOLDER / (name + ".pts.json")
        clock = timeline(ROOT / name)
        bind(manifest, clock)
        print(
            name,
            "shown",
            len(clock["pts"]),
            "discarded",
            clock["discarded"],
            flush=True,
        )
        if not path.exists():
            d = predict(name, clock)
            check(d, clock)
            save(path, d)
        check(json.loads(path.read_text()), clock)
        files[name] = digest(path)
        clocks[name] = digest(manifest)
        bind(
            FOLDER / (name + ".sha.json"),
            dict(predictions=files[name], timestamps=clocks[name]),
        )
        print(name, "done", flush=True)
    freeze()
    lock()
    bind(
        FOLDER / "commit.json", dict(freeze=digest(FOLDER / "freeze.json"), files=files)
    )
    bind(
        FOLDER / "display_commit.json",
        dict(
            commit=digest(FOLDER / "commit.json"),
            lock=digest(FOLDER / "display_lock.json"),
            clocks=clocks,
        ),
    )
    print("Committed every video", flush=True)


if __name__ == "__main__":
    run()
