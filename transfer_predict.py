"""Frozen automatic routing with no sport prompt or labels."""

import time
from pathlib import Path

import cv2 as cv

from gsr_predict import bind
from livehd_audit import digest
from studio_realtime import StudioRush
from transfer_inputs import REV, ROOT, fetch, groups, read, video

FREEZE = ROOT / "freeze.json"
PROTOCOL = """All RacketVision test clips. Pilot is the first distinct five match IDs
per sport by UID. Remainder is scored separately and in total. No model or
threshold changes between phases. One cold tracking state per clip. Decode
all frames at native resolution with no hints. Compare every published visible
ball with 32px center tolerance normalized to 1280x720. Track wrong, absent and
unverified outputs separately. Use nearest frame at 100,250,500,1000,2000 ms.
Primary paired score requires both annotated start and end and both hits.
Because labels are sparse also report endpoint-only scores on every annotated
endpoint with a prior source frame, explicitly separate. Missing predictions
are misses. Never interpolate ground truth. No tuning on this test."""


def seal():
    deployment = read(Path("results/ballrush/deployment.json"))
    files = {Path(f) for f in deployment["sha256"]}
    files.update(
        Path(p + ".py")
        for p in ["transfer_predict", "transfer_inputs", "studio_realtime", "studio_runtime", "livehd", "impact_stream", "multisport", "motionimpact", "motionfinal", "motionhd", "motionhd_field", "sprint_motion", "scenefinal", "player_accel", "detect", "hoopsfast", "hoopsnext", "cricketfinal", "cricketnext", "livehd_accel", "courthd", "courthd_select", "livehd_audit"]
    )
    files.update(
        Path("results") / p
        for p in ["ballrush/deployment.json", "detection/yolo11n.onnx", "motionimpact/model.json", "hoopsnext/final.json", "rematch/hoop.onnx", "cricketfinal/model.onnx", "courthd/selection.json", "scenefinal/head.npz", "scenefinal/backbone.onnx"]
    )
    files.update(
        [
            ROOT / "info.json",
            ROOT / "hashes.json",
            Path("results/courthd")
            / read(Path("results/courthd/selection.json"))["winner"],
        ]
    )
    hashes = {str(p): digest(p) for p in sorted(files)}
    assert all(hashes[p] == sha for p, sha in deployment["sha256"].items())
    bind(
        FREEZE,
        {
            "revision": REV,
            "protocol": PROTOCOL,
            "hashes": hashes,
            "batches": {
                k: [v["clip_uid"] for v in a]
                for k, a in groups(read(ROOT / "info.json")).items()
            },
        },
    )


def run(row, meta):
    path = video(row)
    until = time.monotonic() + 240
    while not path.exists() and time.monotonic() < until:
        time.sleep(1)
    if not path.exists():
        raise FileNotFoundError(path)
    fetch(row["video_file_path"], path, meta)
    out = path.with_suffix(".json")
    if out.exists():
        recorded = read(out)
        assert recorded["freeze"] == digest(FREEZE) and recorded["input"] == digest(
            path
        )
        return out
    cap = cv.VideoCapture(str(path))
    fps = cap.get(cv.CAP_PROP_FPS)
    assert abs(fps - row["fps"]) < 0.05, (path, fps, row["fps"])
    stream = StudioRush(fps)
    rows = []
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            assert image.shape[:2] == (row["height"], row["width"])
            d = stream.step(image)
            assert d["frame"] == len(rows)
            data = {
                k: d[k]
                for k in ("frame", "source", "ball", "score", "state", "shift", "ms")
            }
            data["variants"] = d["forecast"]["variants"] if d["forecast"] else {}
            rows.append(data)
    finally:
        cap.release()
    assert len(rows) == row["frame_number"], (path, len(rows), row["frame_number"])
    bind(
        out, {"freeze": digest(FREEZE), "input": digest(path), "fps": fps, "rows": rows}
    )
    return out


if __name__ == "__main__":
    seal()
    meta = read(ROOT / "hashes.json")
    for name, batch in groups(read(ROOT / "info.json")).items():
        outputs = {}
        for row in batch:
            path = run(row, meta)
            outputs[path.name] = digest(path)
            print(name, len(outputs), path, flush=True)
        seal()
        bind(
            ROOT / (name + "-commit.json"),
            {"freeze": digest(FREEZE), "outputs": outputs},
        )
