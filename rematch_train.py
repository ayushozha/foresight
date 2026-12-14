"""Balanced post-training on the original training folds plus simulated ball placements."""

import numpy as np
import torch

from sprint_data import ROOT, D, cv, sequence
from sprint_train import network

OUT = ROOT.parent / "rematch"


def patches():
    rng = np.random.default_rng(200)
    files = [
        *sorted(D.glob("train*.npz")),
        *sorted((ROOT / "extra").glob("train*.npz")),
    ]
    xs = []
    ys = []
    groups = []

    def add(f, b, p, group):
        xs.append(np.concatenate([f, b], axis=-1))
        ys.append(p)
        groups.append(group)

    for file in files:
        frames, pts = sequence(file)
        sport = file.name.split("-")[1]
        for i, p in enumerate(pts):
            f, b = frames[i], frames[max(0, i - 1)]
            add(f, b, p, sport)
        if sport == "soccer":
            continue
        # Remove annotated ball before inserting varied moving ball pairs on training backgrounds.
        for _ in range(65):
            i = int(rng.integers(1, len(frames)))
            pair = []
            x, y = rng.integers([35, 40], [477, 245])
            dx, dy = rng.integers(-24, 25, size=2)
            if sport == "basket":
                r = rng.uniform(2.0, 6.5)
                color = np.array([38, 90, 175]) * rng.uniform(0.55, 1.45)
            else:
                r = rng.uniform(0.75, 2.4)
                color = np.array([95, 245, 230]) * rng.uniform(0.68, 1.12)
            for j in range(2):
                img = frames[i - j].copy()
                if min(pts[i - j]) >= 0:
                    mask = np.zeros(img.shape[:2], np.uint8)
                    cv.circle(mask, tuple(pts[i - j].astype(int)), 8, 255, -1)
                    img = cv.inpaint(img, mask, 4, cv.INPAINT_TELEA)
                cx, cy = x - j * dx, y - j * dy
                a = np.zeros((24, 24), np.uint8)
                cv.circle(a, (192, 192), round(16 * r), 255, -1, cv.LINE_AA, 4)
                a = cv.GaussianBlur(a, (5, 5), rng.uniform(0.4, 1.1))[:, :, None] / 255
                roi = img[cy - 12 : cy + 12, cx - 12 : cx + 12]
                roi[:] = np.clip(roi * (1 - a) + color * a, 0, 255)
                pair.append(img)
            add(*pair, [x, y], sport + "-aug")
    fast = np.load(ROOT / "fast.npz")
    for (f, b), p in zip(fast["pairs"], fast["coords"], strict=True):
        add(f, b, p, "FastPAN2")
    for f, b in np.load(ROOT / "demo.npz")["negative"]:
        add(f, b, [-1, -1], "PAN2-demo")
    weights = {
        "basket": 0.13,
        "tennis": 0.13,
        "soccer": 0.3,
        "basket-aug": 0.13,
        "tennis-aug": 0.13,
        "FastPAN2": 0.12,
        "PAN2-demo": 0.06,
    }
    probs = np.array([weights[k] / groups.count(k) for k in groups])
    print({k: groups.count(k) for k in weights}, flush=True)
    return (
        torch.tensor(np.stack(xs), device="mps").permute(0, 3, 1, 2),
        torch.tensor(np.array(ys, dtype=np.float32), device="mps"),
        probs,
    )


def train(extra, steps):
    torch.manual_seed(42 if not extra else 101)
    m = network()
    if extra:
        m.load_state_dict(
            torch.load(ROOT / "heat.pt", map_location="cpu", weights_only=True)
        )
    m = m.to("mps", memory_format=torch.channels_last)
    inputs, labels, probs = patches()
    rng = np.random.default_rng(9)
    optimizer = torch.optim.AdamW(m.parameters(), lr=0.002 if not extra else 0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00012
    )
    print("samples", len(labels), "steps", steps, flush=True)
    batch = 8
    gridx = torch.arange(128, device="mps") * 4 + 1.5
    gridy = torch.arange(72, device="mps")[:, None] * 4 + 1.5
    for i in range(steps):
        ids = torch.tensor(rng.choice(len(labels), batch, p=probs), device="mps")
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
    name = "balanced"
    torch.save(m.state_dict(), OUT / (name + ".pt"))
    torch.onnx.export(
        m,
        torch.zeros(1, 6, 288, 512),
        str(OUT / (name + ".onnx")),
        input_names=["pair"],
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    train(True, 2200)
