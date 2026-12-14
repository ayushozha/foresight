"""Train a lightweight two-resolution heatmap network on the existing training split."""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import torch
from torch import nn

from cricketfinal_data import ROOT
from cricketnext_data import plan
from cricketnext_train import NPOINTS, SIZE, load

PATCH = 256
BATCH = 10
STEPS = 3600
SAVE = (1200, 2400, 3600)


def block(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(block(3, 24, 6, 4), block(24, 24), block(24, 24))
        self.context = nn.Sequential(
            block(24, 32, 4, 2),
            block(32, 40),
            block(40, 40),
            block(40, 32),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )
        self.score = nn.Sequential(block(56, 24), block(24, 16), nn.Conv2d(16, 1, 1))

    def forward(self, image):
        fine = self.local(image)
        return self.score(torch.cat([fine, self.context(fine)], dim=1))


def sample(job):
    (im, pts), seed = job
    rng = np.random.default_rng(seed)
    n = int(PATCH / np.exp(rng.uniform(np.log(0.52), np.log(1.8))))
    if len(pts) and rng.random() < 0.8:
        x, y = np.clip(
            pts[rng.integers(len(pts))] - rng.uniform(0.03, 0.97, 2) * n, 0, SIZE - n
        ).astype(int)
    else:
        x, y = rng.integers(0, SIZE - n + 1, 2)
    crop = cv.resize(im[y : y + n, x : x + n], (PATCH, PATCH))
    q = (pts - [x, y]) * (PATCH / n)
    if rng.random() < 0.5:
        crop = cv.flip(crop, 1)
        q[:, 0] = PATCH - 1 - q[:, 0]
    q = q[((q >= 0) & (q < PATCH)).all(1)]
    if rng.random() < 0.25:
        crop = cv.blur(crop, (int(rng.integers(1, 6)), int(rng.integers(1, 5))))
    if rng.random() < 0.12:
        crop = cv.cvtColor(cv.cvtColor(crop, cv.COLOR_BGR2GRAY), cv.COLOR_GRAY2BGR)
    if rng.random() < 0.12:
        r = int(rng.integers(PATCH // 2, PATCH))
        crop = cv.resize(cv.resize(crop, (r, r)), (PATCH, PATCH))
    labels = np.full((NPOINTS, 2), -200, dtype=np.float32)
    labels[: len(q)] = q
    return crop, labels


def train():
    cv.setNumThreads(1)
    rng = np.random.default_rng(1029)
    torch.manual_seed(1029)
    dev = "mps"
    model = Pyramid().to(dev, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.003, total_steps=STEPS, pct_start=0.1
    )
    gy = torch.arange(PATCH // 4, device=dev)[:, None] * 4 + 1.5
    gx = gy.T
    with ThreadPoolExecutor(4) as pool:
        records = [r for r in plan() if r["split"] == "train"]
        data = list(pool.map(load, records))
        print("train", len(data), flush=True)

        def batch():
            return pool.map(
                sample,
                [
                    (data[i], seed)
                    for i, seed in zip(
                        rng.integers(len(data), size=BATCH),
                        rng.integers(2**31, size=BATCH),
                        strict=True,
                    )
                ],
            )

        queue = batch()
        t = time.monotonic()
        for i in range(1, STEPS + 1):
            im, points = zip(*queue, strict=True)
            queue = batch()
            x = torch.as_tensor(np.stack(im), device=dev).float() / 127.5 - 1
            x = (
                x * (torch.rand(BATCH, 1, 1, 1, device=dev) * 0.7 + 0.65)
                + (torch.rand(BATCH, 1, 1, 3, device=dev) - 0.5) * 0.38
            )
            xy = torch.as_tensor(np.stack(points), device=dev)
            dx = gx - xy[:, :, 0, None, None]
            dy = gy - xy[:, :, 1, None, None]
            heat = torch.exp(-(dx * dx + dy * dy) / 20).sum(1).flatten(1)
            target = torch.cat(
                [
                    heat / heat.sum(1, keepdim=True).clamp_min(0.001),
                    (xy[:, :, 0].amax(1, keepdim=True) < -100).float(),
                ],
                1,
            )
            z = model(x.permute(0, 3, 1, 2)).flatten(1)
            scores = torch.cat([z, torch.full((BATCH, 1), 9.0, device=dev)], 1)
            loss = -(scores.log_softmax(1) * target).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            sched.step()
            if i % 200 == 0:
                print(i, loss.item(), round(time.monotonic() - t, 2), flush=True)
            if i in SAVE:
                path = ROOT / f"checkpoint-{i}.pt"
                torch.save(model.state_dict(), path)
                candidate = Pyramid()
                candidate.load_state_dict(
                    torch.load(path, map_location="cpu", weights_only=True)
                )
                torch.onnx.export(
                    candidate.eval(),
                    torch.zeros(1, 3, SIZE, SIZE),
                    str(path.with_suffix(".onnx")),
                    input_names=["clip"],
                    opset_version=17,
                    dynamo=False,
                )


if __name__ == "__main__":
    train()
