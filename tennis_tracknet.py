"""Pinned TrackNet PyTorch baseline for the complete external Tennis Backview replay.

Architecture and causal processing follow yastrebksv/TrackNet (see REV). The
look-ahead outlier removal and interpolation in the offline renderer are omitted.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

ROOT = Path("results/tennis_tracknet")
SOURCE = Path("results/courthd")
FOLDER = SOURCE / "blind"
CHECKPOINT = ROOT / "tracknet_tennis.pt"
SHA = "c735bc1a1b13a35f179c6492f778ef4ebb9bffd512a96f4d970b32e076653076"
REV = "730ea17a324321c553c480179caa8ff13e4cf553"
MIRROR = "1cd650376c405fed6ae5103bad704310a6e52dda"
SIZE = (640, 360)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def seal(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError("Frozen content changed: " + str(path))
        return
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False)


def model():
    import torch
    from torch import nn

    if digest(CHECKPOINT) != SHA:
        raise ValueError("Bad checkpoint SHA256")
    weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    layers = nn.Sequential()
    channels = [
        9,
        64,
        64,
        128,
        128,
        256,
        256,
        256,
        512,
        512,
        512,
        256,
        256,
        256,
        128,
        128,
        64,
        64,
        256,
    ]
    for j, (a, b) in enumerate(zip(channels, channels[1:]), 1):
        block = nn.Sequential()
        block.add_module(
            "block",
            nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(b)),
        )
        layers.add_module("conv" + str(j), block)
        if j in (2, 4, 7):
            layers.add_module("down" + str(j), nn.MaxPool2d(2))
        if j in (10, 13, 15):
            layers.add_module(
                "up" + str(j), nn.Upsample(scale_factor=2, mode="nearest")
            )
    layers.load_state_dict(weights, strict=True)
    return layers.eval()


def freeze():
    import torch

    videos = read(SOURCE / "videos.json")
    plan = read(SOURCE / "plan.json")
    display = read(FOLDER / "display_commit.json")
    if (
        digest(CHECKPOINT) != SHA
        or sorted(videos) != plan["unseen"]
        or set(videos) != set(display["clocks"])
    ):
        raise ValueError("Invalid video set or weights")
    for k, v in videos.items():
        if (
            digest(SOURCE / k) != v
            or digest(FOLDER / (k + ".pts.json")) != display["clocks"][k]
        ):
            raise ValueError("Input changed")
    seal(
        ROOT / "freeze.json",
        dict(
            videos=videos,
            clocks=display["clocks"],
            author_revision=REV,
            mirror=MIRROR,
            sha256=SHA,
            torch=str(torch.__version__),
            opencv=cv.__version__,
            device="mps",
            precision="float32",
            code=digest(Path(__file__)),
            policy="Causal current/previous/previous BGR resized 640x360, first two outputs missing. Published heatmap and Hough defaults at 2x scale. No routing, no future-aware outlier removal or interpolation. Repeat on disclosed clips. Both literal and noncorner 32px policies.",
        ),
    )
    return sorted(videos)


def pack(frames):
    return np.concatenate(frames[::-1], axis=2).astype(np.float32) / 255.0


def center(output):
    # Preserve the original postprocess integer conversion, including wraparound.
    heat = (output * 255).astype(np.uint8)
    _, mask = cv.threshold(heat, 127, 255, cv.THRESH_BINARY)
    circles = cv.HoughCircles(
        mask,
        cv.HOUGH_GRADIENT,
        dp=1,
        minDist=1,
        param1=50,
        param2=2,
        minRadius=2,
        maxRadius=7,
    )
    if circles is None or len(circles) != 1:
        return None
    return [float(v) * 2 for v in circles[0, 0, :2]]


def detection(net, history):
    import torch

    x = torch.from_numpy(pack(history)).permute(2, 0, 1).unsqueeze(0).to("mps")
    out = net(x).argmax(dim=1)[0].cpu().numpy()
    return center(out)


def replay(name, net):
    times = read(FOLDER / (name + ".pts.json"))["ms"]
    cap = cv.VideoCapture(str(SOURCE / name))
    rows = []
    history = []
    try:
        for i, t in enumerate(times):
            ok, im = cap.read()
            if not ok or abs(cap.get(cv.CAP_PROP_POS_MSEC) - t) > 0.001:
                raise ValueError("Bad frame timestamp")
            start = perf_counter()
            history = (history + [cv.resize(im, SIZE)])[-3:]
            ball = detection(net, history) if len(history) == 3 else None
            rows.append(dict(frame=i, ball=ball, ms=(perf_counter() - start) * 1000))
            if i in [9, 49] or (i + 1) % 200 == 0:
                print(
                    name, i + 1, sum(r["ms"] for r in rows) / max(1, i - 1), flush=True
                )
        if cap.read()[0]:
            raise ValueError("Extra frame")
    finally:
        cap.release()
    return rows


def run():
    import torch

    cv.setNumThreads(1)
    torch.set_num_threads(1)
    names = freeze()
    net = model().to("mps", memory_format=torch.channels_last)
    result = {}
    with torch.inference_mode():
        for name in names:
            path = ROOT / (name + ".json")
            if not path.exists():
                seal(path, replay(name, net))
            if len(read(path)) != len(read(FOLDER / (name + ".pts.json"))["ms"]):
                raise ValueError("Missing frame")
            result[name] = digest(path)
            print("committed", name, flush=True)
    freeze()
    seal(
        ROOT / "commit.json", dict(freeze=digest(ROOT / "freeze.json"), outputs=result)
    )


if __name__ == "__main__":
    run()
