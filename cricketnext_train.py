"""Train a compact cricket-specific detector on source-separated practice and broadcast frames.
Uses the existing ballhd spatial cross-entropy plus absent-ball logit strategy.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import torch
from torch import nn

from cricketnext_data import ROOT, paths, plan, valid

SIZE = 512
PATCH = 288
STEPS = 2400
BATCH = 12
SAVE = (800, 1600, 2400)
NPOINTS = 16


def network():
    blocks = []
    c = 3
    for k, stride, dilation, n in [
        (6, 4, 1, 24),
        (3, 1, 1, 32),
        (3, 1, 1, 32),
        (3, 1, 2, 32),
        (3, 1, 2, 32),
        (3, 1, 1, 24),
        (3, 1, 1, 16),
    ]:
        blocks.extend(
            [
                nn.Conv2d(c, n, k, stride, dilation, dilation=dilation, bias=False),
                nn.BatchNorm2d(n),
                nn.SiLU(),
            ]
        )
        c = n
    return nn.Sequential(*blocks, nn.Conv2d(c, 1, 1))


def load(record):
    if record["split"] != "train":
        raise ValueError("Training data only")
    image, label = paths(record)
    for p, r in zip([image, label], record["paths"], strict=True):
        if not valid(p.read_bytes(), r):
            raise ValueError(f"Input changed {p}")
    img = cv.resize(cv.imread(str(image)), (SIZE, SIZE))
    points = []
    for line in label.read_text().splitlines():
        if line.strip() and line.split()[0] == "0":
            _, x, y, _, _ = map(float, line.split())
            points.append([x * SIZE, y * SIZE])
    if len(points) > NPOINTS:
        raise ValueError("Increase padded center count")
    return img, np.asarray(points, np.float32).reshape(-1, 2)


def crop(args):
    (img, pts), seed, extension = args
    rng = np.random.default_rng(seed)
    w = int(PATCH / (rng.uniform(0.57, 1.25) if extension else rng.uniform(0.78, 1.65)))
    if len(pts) and rng.random() < 0.82:
        x, y = np.clip(
            pts[rng.integers(len(pts))] - rng.uniform(0.05, 0.95, 2) * w, 0, SIZE - w
        ).astype(int)
    else:
        x, y = rng.integers(0, SIZE - w + 1, size=2)
    im = cv.resize(img[y : y + w, x : x + w], (PATCH, PATCH))
    q = (pts - [x, y]) * (PATCH / w)
    q = q[((q >= 0) & (q < PATCH)).all(1)]
    if rng.random() < 0.5:
        im = cv.flip(im, 1)
        q[:, 0] = PATCH - 1 - q[:, 0]
    if rng.random() < 0.13:
        im = cv.blur(im, (int(rng.integers(2, 6)), int(rng.integers(1, 4))))
    padded = np.full((NPOINTS, 2), -200, dtype=np.float32)
    padded[: len(q)] = q
    return im, padded


def train(extension=False):
    cv.setNumThreads(1)
    torch.manual_seed(1039 + int(extension))
    rng = np.random.default_rng(311 + int(extension))
    dev = "mps"
    m = network().to(dev, memory_format=torch.channels_last)
    if extension:
        m.load_state_dict(
            torch.load(
                ROOT / "checkpoint-2400.pt", map_location="cpu", weights_only=True
            )
        )
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.0015 if extension else 0.003, total_steps=STEPS, pct_start=0.1
    )
    with ThreadPoolExecutor(4) as pool:
        records = [r for r in plan() if r["split"] == "train"]
        data = list(pool.map(load, records))
        print(
            "train",
            len(data),
            "points",
            sum(len(q) for _, q in data),
            "negatives",
            sum(not len(q) for _, q in data),
            flush=True,
        )
        gx = torch.arange(PATCH // 4, device=dev) * 4 + 1.5
        gy = gx[:, None]

        def batch():
            return pool.map(
                crop,
                [
                    (data[j], s, extension)
                    for j, s in zip(
                        rng.integers(len(data), size=BATCH),
                        rng.integers(2**31, size=BATCH),
                        strict=True,
                    )
                ],
            )

        queue = batch()
        t = time.monotonic()
        hist = []
        for i in range(1, STEPS + 1):
            ims, pts = zip(*queue, strict=True)
            queue = batch()
            frames = torch.as_tensor(np.stack(ims), device=dev).float() / 127.5 - 1
            frames = (
                frames * (torch.rand(BATCH, 1, 1, 1, device=dev) * 0.6 + 0.7)
                + (torch.rand(BATCH, 1, 1, 3, device=dev) - 0.5) * 0.3
            )
            xy = torch.as_tensor(np.stack(pts), device=dev)
            dx = gx - xy[:, :, 0, None, None]
            dy = gy - xy[:, :, 1, None, None]
            heat = torch.exp(-(dx * dx + dy * dy) / 22).sum(1).flatten(1)
            heat = heat / heat.sum(1, keepdim=True).clamp_min(0.001)
            target = torch.cat(
                [heat, (xy[:, :, 0].amax(1, keepdim=True) < -100).float()], 1
            )
            scores = m(frames.permute(0, 3, 1, 2)).flatten(1)
            scores = torch.cat([scores, torch.full((BATCH, 1), 9.0, device=dev)], 1)
            loss = -(target * scores.log_softmax(1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if i % 100 == 0:
                rec = [i, loss.item(), round(time.monotonic() - t, 2)]
                print(*rec, flush=True)
                hist.append(rec)
            if i == STEPS if extension else i in SAVE:
                torch.save(
                    m.state_dict(), ROOT / f"checkpoint-{i + STEPS * int(extension)}.pt"
                )
    (ROOT / ("loss-extra.json" if extension else "loss.json")).write_text(
        json.dumps(hist)
    )
    for i in (4800,) if extension else SAVE:
        candidate = network()
        candidate.load_state_dict(
            torch.load(
                ROOT / f"checkpoint-{i}.pt", map_location="cpu", weights_only=True
            )
        )
        torch.onnx.export(
            candidate.eval(),
            torch.zeros(1, 3, SIZE, SIZE),
            str(ROOT / f"checkpoint-{i}.onnx"),
            input_names=["clip"],
            opset_version=17,
            dynamo=False,
        )


if __name__ == "__main__":
    train("--extend" in sys.argv)
