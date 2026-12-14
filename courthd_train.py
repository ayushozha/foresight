"""Train only on native images from the original training games. No cross-video test labels."""

from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import torch

from court_temporal import stack
from court_train import BATCH, PATCH, Net
from courthd import NATIVE, ROOT, SIZE, STEPS, TRAIN, clips, sequence
from cricketfinal_train import block


class MotionNet(Net):
    def __init__(self):
        super().__init__()
        self.local[0] = block(7, 16, 4, 2)

    def forward(self, x):
        gray = 0.114 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.299 * x[:, 2:3]
        return super().forward(
            torch.cat([x, gray - x[:, 3:4], x[:, 3:4] - x[:, 4:5]], dim=1)
        )


TILE = 288


def examples(seed):
    rng = np.random.default_rng(seed)
    for name, names in clips(TRAIN):
        prev = older = None
        for im, p in sequence(name, names):
            planes, g = stack(
                cv.resize(im, SIZE), prev, older if older is not None else prev
            )
            older, prev = prev, g
            p = p * np.array(SIZE) / NATIVE
            for near in [True, False]:
                if near and min(p) >= 0:
                    origin = np.clip(
                        p - rng.uniform(72, TILE - 72, 2), 0, np.array(SIZE) - TILE
                    ).astype(int)
                else:
                    origin = rng.integers(0, np.array(SIZE) - TILE + 1)
                x, y = origin
                yield planes[y : y + TILE, x : x + TILE].copy(), p - origin


def augment(job):
    (planes, p), seed = job
    rng = np.random.default_rng(seed)
    n = int(rng.uniform(105, TILE))
    if min(p) >= 0 and max(p) < TILE and rng.random() < 0.88:
        origin = np.clip(p - rng.uniform(0, n, 2), 0, TILE - n).astype(int)
    else:
        origin = rng.integers(0, TILE - n + 1, 2)
    x, y = origin
    tile = cv.resize(planes[y : y + n, x : x + n], (PATCH, PATCH))
    q = (p - origin + 0.5) * PATCH / n - 0.5
    if rng.random() < 0.5:
        tile = tile[:, ::-1].copy()
        q[0] = PATCH - 1 - q[0]
    if rng.random() < 0.16:
        tile = cv.blur(tile, (int(rng.integers(1, 5)), int(rng.integers(1, 4))))
    if rng.random() < 0.15:
        tile[:, :, :3] = cv.cvtColor(tile[:, :, :3], cv.COLOR_BGR2GRAY)[:, :, None]
    if min(q) < 0 or max(q) >= PATCH:
        q[:] = -200.0
    return tile, q


def train():
    cv.setNumThreads(1)
    seed = 2141
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = list(examples(seed))
    print("Training", len(rows) // 2, "frames", flush=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = MotionNet().to(device, memory_format=torch.channels_last)
    optim = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim, 0.003, total_steps=max(STEPS))
    gy = torch.arange(PATCH // 4, device=device)[:, None] * 4 + 1.5
    gx = gy.T
    with ThreadPoolExecutor(4) as pool:
        for step in range(1, max(STEPS) + 1):
            jobs = [
                (rows[i], rng.integers(1 << 32))
                for i in rng.integers(len(rows), size=BATCH)
            ]
            images, points = zip(*pool.map(augment, jobs))
            x = (
                torch.tensor(np.stack(images), device=device, dtype=torch.float32)
                / 127.5
                - 1
            )
            gain = torch.empty((BATCH, 1, 1, 1), device=device).uniform_(0.65, 1.18)
            offset = torch.empty_like(gain).uniform_(-0.25, 0.25)
            x = (x * gain + offset).clamp(-1, 1)
            p = torch.tensor(np.array(points), device=device, dtype=torch.float32)
            heat = torch.exp(
                -((gx - p[:, 0, None, None]) ** 2 + (gy - p[:, 1, None, None]) ** 2) / 9
            ).flatten(1)
            target = torch.cat(
                [
                    heat / heat.sum(1, keepdim=True).clamp_min(0.001),
                    (p[:, :1] < 0).float(),
                ],
                1,
            )
            z = net(x.permute(0, 3, 1, 2)).flatten(1)
            logits = torch.cat([z, torch.full((BATCH, 1), 9.0, device=device)], 1)
            loss = -(logits.log_softmax(1) * target).sum(1).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            schedule.step()
            if step % 200 == 0:
                print(step, loss.item(), flush=True)
            if step in STEPS:
                cpu = MotionNet()
                cpu.load_state_dict(net.state_dict())
                torch.onnx.export(
                    cpu.eval(),
                    torch.zeros(1, 5, *SIZE[::-1]),
                    str(ROOT / f"model-{step}.onnx"),
                    input_names=["clip"],
                    opset_version=17,
                    dynamo=False,
                )


if __name__ == "__main__":
    train()
