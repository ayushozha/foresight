"""Compress spatial context into the small causal three-frame CNN on game 4 training only."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from ballhd_train import ROOT, TRAIN, H, W, load, net, sample
from ballnext_mobile import ROOT as TRANSFER
from ballnext_mobile import MobileContext

OUT = Path("results/balltime")
SEED = 2027
BATCH = 10
STEPS = 900
TEMPERATURE = 1.5


def train():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    cv.setNumThreads(1)
    device = "mps"
    assert (TRANSFER / "mobilenet_v3_small-047dcff4.pth").is_file()
    teacher = MobileContext()
    student = net()
    for model, path in (
        (teacher, TRANSFER / "complete.pt"),
        (student, ROOT / "regular.pt"),
    ):
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.to(device, memory_format=torch.channels_last)
    teacher.eval().requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters())
    lr = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.0004, total_steps=STEPS, pct_start=0.12
    )
    with ThreadPoolExecutor(3) as pool:
        data = [item for clip in pool.map(load, TRAIN) for item in clip]
        print("training", len(data), TRAIN, flush=True)

        def batch():
            return pool.map(
                sample,
                [
                    (data[rng.integers(len(data))], rng.integers(2**31))
                    for _ in range(BATCH)
                ],
            )

        missing = torch.full((BATCH, 1), 9.0, device=device)
        queued = batch()
        t = time.monotonic()
        for i in range(STEPS):
            images, labels = zip(*queued, strict=True)
            queued = batch()
            x = torch.as_tensor(np.stack(images), device=device).float() / 127.5 - 1
            gain = torch.rand(BATCH, 1, 1, 1, device=device) * 0.5 + 0.75
            offset = (torch.rand(BATCH, 1, 1, 1, device=device) - 0.5) * 0.30
            image = (x * gain + offset).clamp(-1, 1).permute(0, 3, 1, 2)
            truth = torch.as_tensor(
                np.asarray(labels, dtype=np.float32), device=device
            ).float()
            y_grid = torch.arange(image.shape[2] // 4, device=device)[:, None] * 4 + 1.5
            x_grid = torch.arange(image.shape[3] // 4, device=device) * 4 + 1.5
            d2 = (x_grid - truth[:, :, 0, None, None]).square() + (
                y_grid - truth[:, :, 1, None, None]
            ).square()
            heat = torch.exp(-d2 / 12).sum(1).flatten(1)
            heat = heat / heat.sum(1, keepdim=True).clamp_min(1e-3)
            target = torch.cat(
                (heat, (truth[:, :, 0].amax(1, keepdim=True) < 0).float()), 1
            )
            score = torch.cat((student(image).flatten(1), missing), 1)
            logits = torch.cat((teacher(image).flatten(1), missing), 1)
            distill = (
                F.kl_div(
                    (score / TEMPERATURE).log_softmax(1),
                    (logits / TEMPERATURE).softmax(1),
                    reduction="batchmean",
                )
                * TEMPERATURE**2
            )
            loss = 0.8 * F.cross_entropy(score, target) + 0.2 * distill
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            lr.step()
            if i % 100 == 0:
                print(i, loss.item(), time.monotonic() - t, flush=True)
    student.eval().cpu()
    torch.save(student.state_dict(), OUT / "distilled.pt")
    torch.onnx.export(
        student,
        torch.zeros(1, 5, H, W),
        str(OUT / "distilled.onnx"),
        input_names=["clip"],
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    train()
