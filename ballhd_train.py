"""Train the HD small ball heatmap model using causal three-frame inputs."""

import argparse
import configparser
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import torch
from torch import nn

from ballhd_data import EXTRA, ROOT, TRAIN, WINDOWS
from ballhd_extra import DEST

W, H = 960, 540


def labels(clip):
    conf = configparser.ConfigParser(interpolation=None)
    conf.read([ROOT / clip / "gameinfo.ini", ROOT / clip / "seqinfo.ini"])
    info = conf["Sequence"]
    ids = {
        int(k.split("_")[-1])
        for k, v in info.items()
        if k.startswith("trackletid_") and v.split(";")[0].strip() == "ball"
    }
    a = np.loadtxt(ROOT / clip / "gt.txt", delimiter=",")
    a = a[np.isin(a[:, 1], list(ids))]
    xy = np.full((int(info["seqlength"]) + 1, 2, 2), -1, np.float32)
    for n, _, x, y, w, h in a[:, :6]:
        pts = xy[int(n)]
        idx = 0 if pts[0, 0] < 0 else 1
        pts[idx] = [
            (x + w / 2) * W / int(info["imwidth"]),
            (y + h / 2) * H / int(info["imheight"]),
        ]
    return xy


def net(compact=False):
    layers = []
    inp = 5
    channels = [16, 24, 24, 24, 24, 16] if compact else [24, 32, 32, 32, 32, 24]
    for layer, out in enumerate(channels):
        k, stride, pad = (6, 4, 1) if layer == 0 else (3, 1, 1)
        layers.extend(
            [
                nn.Conv2d(inp, out, k, stride, padding=pad, bias=False),
                nn.BatchNorm2d(out),
                nn.ReLU() if compact else nn.SiLU(),
            ]
        )
        inp = out
    layers.append(nn.Conv2d(inp, 1, 1))
    return nn.Sequential(*layers)


def load(clip):
    positions = labels(clip)
    assert clip in TRAIN
    frames = {
        i
        for windows, count in ((WINDOWS, 16), (EXTRA, 6))
        for j in windows
        for i in range(j, j + count)
    }
    imgs = [ROOT / clip / f"{i:06d}.jpg" for i in sorted(frames)]
    gray = {}
    data = []
    for path in imgs:
        i = int(path.stem)
        frame = cv.resize(cv.imread(str(path)), (W, H))
        now = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        gray[i] = now
        data.append(
            (
                cv.merge(
                    [frame, gray.get(i - 1, now), gray.get(i - 2, gray.get(i - 1, now))]
                ),
                positions[i],
            )
        )
    return data


def amateur():
    manifest = json.loads((DEST / "manifest.json").read_text())
    data = []
    for name in manifest["images"]:
        assert name.startswith("images/train/club_")
        path = DEST / name.split("/")[-1]
        frame = cv.resize(cv.imread(str(path)), (W, H))
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        lines = path.with_suffix(".txt").read_text().splitlines()
        pts = np.full((2, 2), -1, np.float32)
        for j, line in enumerate(lines):
            _, cx, cy, _, _ = map(float, line.split())
            pts[j] = [cx * W, cy * H]
        data.append((cv.merge([frame, gray, gray]), pts))
    return data


def sample(args):
    (im, pts), seed = args
    rng = np.random.default_rng(seed)
    width, height = 480, 288
    scale = 1.0 if rng.random() < 0.4 else rng.uniform(0.60, 1.85)
    w, h = int(width / scale), int(height / scale)
    if pts[0, 0] >= 0 and rng.random() < 0.85:
        x, y = np.clip((pts[0] - rng.random(2) * (w, h)).astype(int), 0, (W - w, H - h))
    else:
        x, y = rng.integers((0, 0), (W - w, H - h))
    crop = cv.resize(im[y : y + h, x : x + w], (width, height))
    xy = (pts - (x, y)) * (width / w, height / h)
    if rng.random() < 0.5:
        crop = cv.flip(crop, 1)
        xy[:, 0] = width - 1 - xy[:, 0]
    invalid = (
        (pts[:, 0] < 0)
        | (xy[:, 0] < 0)
        | (xy[:, 0] >= width)
        | (xy[:, 1] < 0)
        | (xy[:, 1] >= height)
    )
    xy[invalid] = -100
    if rng.random() < 0.11 and not invalid[0]:
        # Partial occlusion of the current ball, retaining previous frames.
        u, v = np.rint(xy[0]).astype(int)
        xx = max(0, u + rng.integers(-5, 4))
        crop[max(0, v - 5) : v + 5, xx : xx + 3, :3] = rng.integers(0, 240, size=3)
    if rng.random() < 0.12:
        crop = cv.blur(crop, (int(rng.integers(2, 5)), int(rng.integers(1, 3))))
    if rng.random() < 0.09:
        crop[:, :, 3:] = cv.cvtColor(crop[:, :, :3], cv.COLOR_BGR2GRAY)[:, :, None]
    return crop, xy


def train(steps, name, extra, compact):
    torch.manual_seed(246)
    rng = np.random.default_rng(246)
    cv.setNumThreads(1)
    device = "mps"
    m = net(compact).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, total_steps=steps, pct_start=0.08
    )
    with ThreadPoolExecutor(4) as pool:
        samples = [p for clip in pool.map(load, TRAIN) for p in clip]
        if extra:
            samples += amateur()
        print("samples", len(samples), flush=True)
        batch = 12
        gy = torch.arange(72, device=device)[:, None] * 4 + 1.5
        gx = torch.arange(120, device=device) * 4 + 1.5
        t = time.monotonic()

        def nextbatch():
            return pool.map(
                sample,
                [
                    (samples[j], seed)
                    for j, seed in zip(
                        rng.integers(len(samples), size=batch),
                        rng.integers(2**31, size=batch),
                        strict=True,
                    )
                ],
            )

        queue = nextbatch()
        for i in range(steps):
            ims, pts = zip(*queue, strict=True)
            queue = nextbatch()
            x = torch.as_tensor(np.stack(ims), device=device).float() / 127.5 - 1
            shift = (torch.rand(batch, 1, 1, 3, device=device) - 0.5) * 0.34
            lum = shift.mean(-1, keepdim=True)
            x = x * (torch.rand(batch, 1, 1, 1, device=device) * 0.6 + 0.7) + torch.cat(
                [shift, lum, lum], -1
            )
            xy = torch.as_tensor(np.array(pts, np.float32), device=device)
            dx = gx - xy[:, :, 0, None, None]
            dy = gy - xy[:, :, 1, None, None]
            heat = torch.exp(-(dx * dx + dy * dy) / 12).sum(1).flatten(1)
            heat = heat / heat.sum(1, keepdim=True).clamp_min(0.001)
            target = torch.cat(
                [heat, (xy[:, :, 0].amax(1, keepdim=True) < 0).float()], 1
            )
            z = m(x.permute(0, 3, 1, 2)).flatten(1)
            scores = torch.cat([z, torch.full((batch, 1), 9.0, device=device)], 1)
            loss = -(scores.log_softmax(1) * target).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if i % 100 == 0:
                print(i, loss.item(), round(time.monotonic() - t, 2), flush=True)
        m = m.eval().cpu()
        torch.save(m.state_dict(), ROOT / (name + ".pt"))
        export(m, name)


def export(m, name):
    torch.onnx.export(
        m,
        torch.zeros(1, 5, H, W),
        str(ROOT / (name + ".onnx")),
        input_names=["clip"],
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--name", default="regular")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--compact", action="store_true")
    a = p.parse_args()
    train(a.steps, a.name, a.extra, a.compact)
