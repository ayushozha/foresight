"""Two-frame heatmap network. Train on the Mac GPU, serve the exported model locally."""

import sys

import numpy as np
import torch
from torch import nn

from sprint_data import ROOT, D, sequence


def network():
    layers = []
    inp = 6
    for out, stride in [(16, 2), (24, 1), (32, 2), (48, 1), (48, 1), (48, 1), (32, 1)]:
        layers.extend(
            [
                nn.Conv2d(inp, out, 3, stride, padding=1, bias=False),
                nn.BatchNorm2d(out),
                nn.SiLU(),
            ]
        )
        inp = out
    layers.append(nn.Conv2d(inp, 1, 1))
    return nn.Sequential(*layers)


def data(extra):
    features = []
    targets = []

    def add(frame, old, xy):
        features.append(np.concatenate((frame, old), axis=2))
        targets.append(xy)

    files = sorted(D.glob("train*.npz"))
    files += sorted((ROOT / "extra").glob("train*.npz"))[: None if extra else 11]
    for p in files:
        frames, pts = sequence(p)
        for i, xy in enumerate(pts):
            add(frames[i], frames[max(0, i - 1)], xy)
    demo = np.load(ROOT / "demo.npz")["negative"]
    fast = np.load(ROOT / "fast.npz")
    assert len(demo) > 0 and len(fast["coords"]) > 0
    for im, old in demo:
        add(im, old, [-1, -1])
    for (im, old), xy in zip(fast["pairs"], fast["coords"], strict=True):
        add(im, old, xy)
    return torch.tensor(np.stack(features), device="mps").permute(
        0, 3, 1, 2
    ), torch.tensor(np.array(targets, dtype="float32"), device="mps")


def train(extra, steps):
    torch.manual_seed(42 if not extra else 101)
    m = network()
    if extra:
        m.load_state_dict(
            torch.load(ROOT / "stage.pt", map_location="cpu", weights_only=True)
        )
    m = m.to("mps", memory_format=torch.channels_last)
    inputs, labels = data(extra)
    optimizer = torch.optim.AdamW(m.parameters(), lr=0.002 if not extra else 0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00012
    )
    print("samples", len(labels), "steps", steps, flush=True)
    batch = 8
    gridx = torch.arange(128, device="mps") * 4 + 1.5
    gridy = torch.arange(72, device="mps")[:, None] * 4 + 1.5
    for i in range(steps):
        ids = torch.randint(len(labels), (batch,), device="mps")
        x = inputs[ids].float() / 127.5 - 1
        xy = labels[ids]
        dx = gridx - xy[:, 0, None, None]
        dy = gridy - xy[:, 1, None, None]
        target = torch.exp(-(dx * dx + dy * dy) / 14) * (xy[:, 0, None, None] >= 0)
        if i % 2:
            x = x.flip(-1)
            target = target.flip(-1)
        color = torch.rand(batch, 3, 1, 1, device="mps") * 0.22 - 0.11
        x = x * (torch.rand(batch, 1, 1, 1, device="mps") * 0.4 + 0.8) + color.repeat(
            1, 2, 1, 1
        )
        if i % 4 == 0:
            sx, sy = np.random.default_rng(i).integers(-6, 7, size=2).tolist()
            x = x.roll((sy * 4, sx * 4), dims=(-2, -1))
            target = target.roll((sy, sx), dims=(-2, -1))
        logits = m(x.contiguous(memory_format=torch.channels_last))[:, 0]
        # Spatial cross-entropy with a separate no-ball logit.
        target = target.flatten(1)
        target = target / target.sum(1, keepdim=True).clamp_min(0.001)
        y = torch.cat([target, (xy[:, 0:1] < 0).float()], dim=1)
        scores = torch.cat(
            [logits.flatten(1), torch.full((batch, 1), 10.0, device="mps")], dim=1
        )
        loss = -(scores.log_softmax(1) * y).sum(1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if i % 100 == 0:
            print(i, loss.item(), flush=True)
    m = m.eval().cpu()
    name = "heat" if extra else "stage"
    torch.save(m.state_dict(), ROOT / (name + ".pt"))
    torch.onnx.export(
        m,
        torch.zeros(1, 6, 288, 512),
        str(ROOT / (name + ".onnx")),
        input_names=["pair"],
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    train(sys.argv[1] == "extra", int(sys.argv[2]))
