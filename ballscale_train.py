"""Rerank candidate centers with multiscale context, training on true positions and mined confusers."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

from ballfinal_data import path_of
from ballscale_patches import COUNT, MEAN, ROOT, SIZE, STD, crop


def model():
    net = mobilenet_v3_small(weights=None)
    weights = torch.load(
        "results/ballnext/mobilenet_v3_small-047dcff4.pth",
        map_location="cpu",
        weights_only=True,
    )
    net.load_state_dict(weights)
    features = net.features[:9]
    original = features[0][0]
    stem = nn.Conv2d(6, 16, 3, stride=2, padding=1, bias=False)
    with torch.no_grad():
        bgr = original.weight.flip(1)
        stem.weight.copy_(torch.cat((0.75 * bgr, 0.25 * bgr), 1))
    features[0][0] = stem
    head = nn.Sequential(
        nn.Conv2d(48, 64, 5, bias=False),
        nn.BatchNorm2d(64),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Conv2d(64, 3, 1),
        nn.Flatten(1),
    )
    return nn.Sequential(features, head)


def data(row):
    frame = cv.resize(cv.imread(str(path_of(row["path"]))), (1280, 720))
    xy = np.array(row["targets"], np.float32).reshape(-1, 4)
    candidates = np.array(row["proposals"], np.float32)
    if len(xy):
        distances = np.linalg.norm(candidates[:, None, :] - xy[None, :, :2], axis=2)
        candidates = candidates[(distances > np.maximum(32.0, xy[:, 2] * 0.8)).all(1)]
    assert len(candidates)
    return frame, xy, candidates


def augment(args):
    sample, positive, seed = args
    image, centers, negative = sample
    rng = np.random.default_rng(seed)
    zoom = rng.uniform(0.72, 1.45) if rng.random() < 0.8 else 1.0
    offset = np.zeros(2)
    if positive:
        target = centers[rng.integers(len(centers))]
        offset = np.clip(rng.normal(0, 3.5, 2), -10, 10)
        center = target[:2] - offset
    else:
        n = min(len(negative), 4) if rng.random() < 0.6 else len(negative)
        center = negative[rng.integers(n)] + rng.normal(0, 1.8, 2)
    view = crop(image, center, zoom)
    if rng.random() < 0.5:
        view = cv.flip(view, 1)
        offset[0] *= -1
    if rng.random() < 0.08:
        view = cv.blur(view, (3, 1))
    return view, (float(positive), *(offset / (zoom * 12)))


def train(steps=2500):
    torch.manual_seed(300)
    cv.setNumThreads(1)
    rng = np.random.default_rng(300)
    device = "mps"
    net = model().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        [{"params": net[0].parameters()}, {"params": net[1].parameters()}]
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[0.00045, 0.0025], total_steps=steps, pct_start=0.10
    )
    with ThreadPoolExecutor(4) as pool:
        records = json.loads((ROOT / "proposals.json").read_text())
        bank = list(pool.map(data, records))
        positives = [b for b in bank if len(b[1])]
        print("training views", len(bank), "with positives", len(positives), flush=True)
        batch = 64
        n = 24
        means = torch.as_tensor(MEAN, device=device)
        std = torch.as_tensor(STD, device=device)

        def batches():
            args = [
                (positives[i], True, rng.integers(2**32))
                for i in rng.integers(len(positives), size=n)
            ]
            args += [
                (bank[j], False, rng.integers(2**32))
                for j in rng.integers(len(bank), size=batch - n)
            ]
            rng.shuffle(args)
            return pool.map(augment, args)

        q = batches()
        start = time.monotonic()
        for i in range(steps):
            x, y = zip(*q, strict=True)
            q = batches()
            x = torch.as_tensor(np.stack(x), device=device).float() / 255.0
            y = torch.as_tensor(np.array(y, dtype=np.float32), device=device)
            gain = torch.rand(batch, 1, 1, 1, device=device) * 0.55 + 0.72
            color = (torch.rand(batch, 1, 1, 3, device=device) - 0.5) * 0.18
            x = (
                ((x * gain + color.repeat(1, 1, 1, 2)).clamp(0, 1) - means) / std
            ).permute(0, 3, 1, 2)
            pred = net(x)
            loss = nn.functional.binary_cross_entropy_with_logits(pred[:, 0], y[:, 0])
            correction = nn.functional.smooth_l1_loss(
                pred[:, 1:], y[:, 1:], reduction="none"
            )
            loss = loss + (correction * y[:, :1]).sum() / n
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if i % 100 == 0:
                print(
                    i,
                    round(loss.item(), 4),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    net = net.eval().cpu()
    torch.save(net.state_dict(), ROOT / "ranker.pt")
    torch.onnx.export(
        net,
        torch.zeros(COUNT, 6, SIZE, SIZE),
        str(ROOT / "ranker.onnx"),
        input_names=["patches"],
        opset_version=13,
        dynamo=False,
    )


if __name__ == "__main__":
    train()
