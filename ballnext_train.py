"""Fine-tune the three-frame model with multiscale context on broadcast stills."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import torch
from torch import nn

from ballhd_data import TRAIN
from ballhd_train import ROOT as HD
from ballhd_train import H, W, amateur, load, net, sample
from ballnext_data import ROOT, jobs, samples


class Context(nn.Module):
    """A second, coarser branch lets the network disambiguate kit, shoes and field markings."""

    def __init__(self):
        super().__init__()
        base = net()
        base.load_state_dict(
            torch.load(HD / "diverse.pt", map_location="cpu", weights_only=True)
        )
        self.stem = base[:12]
        self.fine = base[12:]
        blocks = []
        for i in range(4):
            blocks.extend(
                [
                    nn.Conv2d(
                        32, 32, 3, stride=2 if i == 0 else 1, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(32),
                    nn.SiLU(),
                ]
            )
        self.coarse = nn.Sequential(*blocks, nn.Conv2d(32, 1, 1))

    def forward(self, image):
        shared = self.stem(image)
        fine = self.fine(shared)
        return fine + nn.functional.interpolate(
            self.coarse(shared),
            size=fine.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )


def centers(record):
    return [
        [x + w / 2, y + h / 2]
        for item in record["ground_truth"]["detections"]
        if item["label"] == "Ball"
        for x, y, w, h in [item["bounding_box"]]
    ]


def load_still(record):
    image = cv.imread(str(ROOT / record["filepath"]))
    if image is None:
        raise FileNotFoundError(record["filepath"])
    frame = cv.resize(image, (W, H))
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    position = np.full((2, 2), -1, np.float32)
    for j, xy in enumerate(centers(record)):
        position[j] = np.array(xy) * (W, H)
    return cv.merge([frame, gray, gray]), position


def wide_sample(args):
    """Keep the whole frame including pitch borders, crowd, score graphics and hard negatives."""
    (image, pts), seed = args
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.73, 1.32) if rng.random() < 0.7 else 1.0
    w, h = round(W * z), round(H * z)
    resized = cv.resize(image, (w, h))
    # Move the frame only inside the available amount of crop or padding.
    tx, ty = [int(rng.integers(min(0, d), max(0, d) + 1)) for d in (W - w, H - h)]
    if z < 1:
        result = cv.copyMakeBorder(
            resized, ty, H - h - ty, tx, W - w - tx, cv.BORDER_REPLICATE
        )
    else:
        result = resized[-ty : H - ty, -tx : W - tx]
    xy = pts * (w / W, h / H) + (tx, ty)
    if rng.random() < 0.5:
        result = cv.flip(result, 1)
        xy[:, 0] = W - 1 - xy[:, 0]
    invalid = (
        (pts[:, 0] < 0)
        | (xy[:, 0] < 0)
        | (xy[:, 0] >= W)
        | (xy[:, 1] < 0)
        | (xy[:, 1] >= H)
    )
    xy[invalid] = -100
    if rng.random() < 0.10:
        result = cv.blur(result, (int(rng.integers(2, 6)), 1))
    return result, xy


def epoch_order(rng, size, epochs, n):
    steps = (size * epochs + n - 1) // n
    order = np.concatenate([rng.permutation(size) for _ in range(epochs)])
    return np.resize(order, (steps, n))


def train(name, steps, views, resume, extra, mobile, wide, epochs):
    torch.manual_seed(517)
    rng = np.random.default_rng(517)
    cv.setNumThreads(1)
    files = {path for i, _, path in jobs("train") if i < views}
    files.update(path for i, _, path in jobs("extra") if i < extra)
    records = [s for s in samples() if s["filepath"] in files]
    assert len(records) == len(files) > 0
    n = 4 if wide else (7 if resume else 5)
    order = None
    if epochs:
        order = epoch_order(rng, len(records), epochs, n)
        steps = len(order)
    assert not files & {p for k in ("dev", "test", "reserve") for _, _, p in jobs(k)}
    if mobile:
        from ballnext_mobile import MobileContext

        model = MobileContext()
    else:
        model = Context()
    if resume:
        model.load_state_dict(
            torch.load(ROOT / (resume + ".pt"), map_location="cpu", weights_only=True)
        )
    device = "mps"
    model = model.to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        [
            {"params": model.stem.parameters()},
            {"params": model.fine.parameters()},
            {"params": model.coarse.parameters()},
        ]
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[0.00018, 0.0003, 0.0006]
        if wide
        else ([0.00025, 0.00065, 0.0018] if mobile else [0.0006, 0.001, 0.0015])
        if resume
        else ([0.0004, 0.001, 0.003] if mobile else [0.001, 0.0015, 0.0025]),
        total_steps=steps,
        pct_start=0.08,
    )
    with ThreadPoolExecutor(4) as pool:
        data = list(pool.map(load_still, records))
        # Sample the old training game uniformly across all clips, keeping blind games out.
        prior = amateur() + [
            item for clip in pool.map(load, TRAIN) for item in clip[::3]
        ]
        print("v3 train", len(data), "additional", len(prior), flush=True)
        (ROOT / (name + ".train.json")).write_text(
            json.dumps(
                {
                    "frames": sorted(files),
                    "steps": steps,
                    "epochs": epochs,
                    "base": resume or "diverse",
                    "mobile": mobile,
                    "wide": wide,
                    "old_train": TRAIN,
                    "extras": "box2boxcam human reviewed training frames",
                },
                indent=1,
            )
        )
        batch = 5 if wide else 12
        gy = torch.arange(H // 4 if wide else 72, device=device)[:, None] * 4 + 1.5
        gx = torch.arange(W // 4 if wide else 120, device=device) * 4 + 1.5

        def batches(index):
            ids = order[index] if order is not None else rng.integers(len(data), size=n)
            images = [data[i] for i in ids] + [
                prior[j] for j in rng.integers(len(prior), size=batch - n)
            ]
            return pool.map(
                wide_sample if wide else sample,
                zip(images, rng.integers(2**31, size=batch), strict=True),
            )

        queue = batches(0)
        t = time.monotonic()
        for i in range(steps):
            ims, points = zip(*queue, strict=True)
            if i + 1 < steps:
                queue = batches(i + 1)
            x = torch.as_tensor(np.stack(ims), device=device).float() / 127.5 - 1
            tint = (torch.rand(batch, 1, 1, 3, device=device) - 0.5) * 0.26
            lum = tint.mean(-1, keepdim=True)
            gain = torch.rand(batch, 1, 1, 1, device=device) * 0.5 + 0.75
            exposure = torch.rand(batch, 1, 1, 1, device=device) * 0.65 + 0.62
            x = ((x * gain + torch.cat([tint, lum, lum], -1) + 1) * exposure - 1).clamp(
                -1, 1
            )
            xy = torch.as_tensor(np.array(points, np.float32), device=device)
            d = (gx - xy[:, :, 0, None, None]) ** 2 + (
                gy - xy[:, :, 1, None, None]
            ) ** 2
            targets = torch.exp(-d / 12).sum(1).flatten(1)
            targets = targets / targets.sum(1, keepdim=True).clamp_min(0.001)
            target = torch.cat(
                [targets, (xy[:, :, 0].amax(1, keepdim=True) < 0).float()], 1
            )
            logits = model(x.permute(0, 3, 1, 2)).flatten(1)
            scores = torch.cat([logits, torch.full((batch, 1), 9.0, device=device)], 1)
            loss = -(scores.log_softmax(1) * target).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if i % 100 == 0:
                print(
                    i, round(loss.item(), 3), round(time.monotonic() - t, 1), flush=True
                )
    if order is not None:
        counts = np.bincount(order.ravel(), minlength=len(records))
        assert counts.min() >= epochs
        (ROOT / (name + ".coverage.json")).write_text(
            json.dumps(
                {r["filepath"]: int(k) for r, k in zip(records, counts, strict=True)},
                indent=1,
            )
        )
    model = model.eval().cpu()
    torch.save(model.state_dict(), ROOT / (name + ".pt"))
    torch.onnx.export(
        model,
        torch.zeros(1, 5, H, W),
        str(ROOT / (name + ".onnx")),
        input_names=["clip"],
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--views", type=int, default=14)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--resume")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--mobile", action="store_true")
    p.add_argument("--wide", action="store_true")
    p.add_argument("--extra", type=int, default=0)
    a = p.parse_args()
    train(a.name, a.steps, a.views, a.resume, a.extra, a.mobile, a.wide, a.epochs)
