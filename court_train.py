"""Fit only from TrackNet training games. Development fixtures are never sampled."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import torch
from torch import nn

from court_temporal import ROOT, SIZE, TRAIN, source, stack
from cricketfinal_train import Pyramid, block

PATCH = 160
BATCH = 16
STEPS = 2400


class Net(Pyramid):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            block(5, 16, 4, 2), block(16, 24, 4, 2), block(24, 24)
        )


def samples(more):
    rows = []
    for game in TRAIN:
        for images, points in source(game, more):
            g = old = None
            for im, point in zip(images, points, strict=True):
                x, current = stack(im, g, old)
                rows.append((x, point))
                old, g = g, current
    return rows


def crop(job):
    (im, point), seed = job
    rng = np.random.default_rng(seed)
    n = int(rng.uniform(105, 215))
    if min(point) >= 0 and rng.random() < 0.68:
        x, y = np.clip(point - rng.uniform(0, n, 2), 0, np.array(SIZE) - n).astype(int)
    else:
        x, y = rng.integers(0, np.array(SIZE) - n + 1)
    # OpenCV resize cannot use area interpolation for 5-channel images.
    tile = cv.resize(
        im[y : y + n, x : x + n], (PATCH, PATCH), interpolation=cv.INTER_LINEAR
    )
    p = (point - [x, y]) * (PATCH / n)
    if rng.random() < 0.5:
        tile = tile[:, ::-1].copy()
        p[0] = PATCH - 1 - p[0]
    if min(p) < 0 or max(p) >= PATCH:
        p = np.full(2, -200.0)
        if rng.random() < 0.68:
            p = rng.uniform(1, PATCH - 1, 2)
            velocity = rng.normal(0, 9, 2)
            acceleration = rng.uniform(-1, 1)
            radius = rng.uniform(0.65, 2.2)
            brightness = rng.uniform(165, 255)
            color = np.array(
                [
                    brightness * rng.uniform(0.45, 1.0),
                    brightness,
                    brightness * rng.uniform(0.8, 1.0),
                ]
            )
            for i in range(3):
                center = p - velocity * i + [0, acceleration * i * i]
                w, h = np.rint(center).astype(int)
                if not (0 <= w < PATCH and 0 <= h < PATCH):
                    continue
                roi = tile[
                    max(0, h - 6) : min(PATCH, h + 7), max(0, w - 6) : min(PATCH, w + 7)
                ]
                dy, dx = np.ogrid[
                    max(0, h - 6) : min(PATCH, h + 7), max(0, w - 6) : min(PATCH, w + 7)
                ]
                weight = np.exp(
                    -((dy - center[1]) ** 2 + (dx - center[0]) ** 2) / (2 * radius**2)
                )
                if i == 0:
                    roi[:, :, :3] = (
                        roi[:, :, :3] * (1 - weight[..., None])
                        + color * weight[..., None]
                    )
                else:
                    roi[:, :, 2 + i] = (
                        roi[:, :, 2 + i] * (1 - weight) + np.mean(color) * weight
                    )
    if rng.random() < 0.12:
        tile = cv.blur(tile, (2, 2))
    return tile, p


def train(more):
    cv.setNumThreads(1)
    rng = np.random.default_rng(730)
    torch.manual_seed(730)
    dev = "mps"
    rows = samples(more)
    print("training frames", len(rows), flush=True)
    model = Net().to(dev, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.003, total_steps=STEPS
    )
    gy = torch.arange(PATCH // 4, device=dev)[:, None] * 4 + 1.5
    gx = gy.T
    with ThreadPoolExecutor(4) as pool:
        for i in range(1, STEPS + 1):
            jobs = [
                (rows[rng.integers(len(rows))], seed)
                for seed in rng.integers(1 << 32, size=BATCH)
            ]
            crops, pts = zip(*pool.map(crop, jobs))
            x = (
                torch.tensor(np.stack(crops), device=dev, dtype=torch.float32) / 127.5
                - 1
            )
            x = x * torch.empty((BATCH, 1, 1, 1), device=dev).uniform_(
                0.72, 1.16
            ) + torch.empty((BATCH, 1, 1, 1), device=dev).uniform_(-0.23, 0.23)
            p = torch.tensor(np.array(pts, dtype=np.float32), device=dev)
            heat = torch.exp(
                -((gx - p[:, 0, None, None]) ** 2 + (gy - p[:, 1, None, None]) ** 2) / 9
            ).flatten(1)
            target = torch.cat(
                [
                    heat / heat.sum(1, keepdim=True).clamp_min(0.001),
                    (p[:, 0:1] < -100).float(),
                ],
                1,
            )
            z = model(x.permute(0, 3, 1, 2)).flatten(1)
            logits = torch.cat([z, torch.full((BATCH, 1), 9.0, device=dev)], 1)
            loss = -(logits.log_softmax(1) * target).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            if i % 200 == 0:
                print(i, loss.item(), flush=True)
            if i % 800 == 0:
                prefix = "expanded" if more else "initial"
                net = Net()
                net.load_state_dict(model.state_dict())
                torch.onnx.export(
                    net.eval(),
                    torch.zeros(1, 5, SIZE[1], SIZE[0]),
                    str(ROOT / f"{prefix}-{i}.onnx"),
                    input_names=["clip"],
                    opset_version=17,
                    dynamo=False,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    train(parser.parse_args().expanded)
