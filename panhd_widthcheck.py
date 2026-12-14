"""One-block, full-width generated-weight MPS smoke test. Does not create a movie.

No tensors are read from the incomplete download. The file header supplies array
shapes. Local placeholder tensors cover one transformer block and four caption
refiners. The real preflight prompt embeddings drive one Euler step. The result
is discarded after checking shape and finiteness.
"""

import json
import time

from panhd_local import (
    FRAMES,
    HEIGHT,
    MODEL,
    ROOT,
    WEIGHTS,
    WIDTH,
    available,
    inputs,
    stream_sample,
)


def shapes():
    path = WEIGHTS / MODEL
    if not path.exists():
        path = path.with_suffix(".part")
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size < 1024**2:
            raise ValueError("Unexpected header size")
        info = json.loads(f.read(size))
    keys = {k.split(".")[1] for k in info if k.startswith("transformer_blocks.")}
    if keys != set(map(str, range(44))) or info["x_embedder.weight"]["shape"] != [
        4096,
        97,
        1,
        2,
        2,
    ]:
        raise ValueError("Unexpected architecture")
    return {
        k: v
        for k, v in info.items()
        if k != "__metadata__"
        and not k.endswith("comfy_attention.config")
        and (
            not k.startswith("transformer_blocks.")
            or k.startswith("transformer_blocks.0.")
        )
    }


def run(repeats=1):
    import math

    import torch
    from comfy import sd
    from comfy_extras.nodes_wan import Wan22ImageToVideoLatent

    available(16)
    torch.set_num_threads(3)
    shape = shapes()
    if sum(math.prod(v["shape"]) for v in shape.values()) > 2_500_000_000:
        raise ValueError("Allocation too large")
    data = {}
    print("Synthetic block, not PAN2 inference", flush=True)
    with torch.inference_mode():
        for k, v in shape.items():
            if k.endswith(".comfy_quant"):
                info = dict(
                    format="int8_tensorwise", convrot=True, convrot_groupsize=256
                )
                data[k] = torch.tensor(
                    list(json.dumps(info).encode()), dtype=torch.uint8
                )
            else:
                dtype = {
                    "BF16": torch.bfloat16,
                    "F32": torch.float32,
                    "I8": torch.int8,
                }[v["dtype"]]
                data[k] = torch.full(
                    v["shape"],
                    0.01 if k.endswith("weight_scale") else 0,
                    dtype=dtype,
                    device="cpu",
                )
        model = sd.load_diffusion_model_state_dict(
            data, model_options={"dtype": torch.bfloat16}
        )
        net = model.model.diffusion_model
        assert len(net.transformer_blocks) == 1 and len(net.context_refiner) == 4
        if not 1 <= repeats <= 8:
            raise ValueError("Expected 1–8 calls to the same synthetic block")
        print("shared synthetic block repeats per guidance pass", repeats)
        if repeats > 1:
            net.transformer_blocks = torch.nn.ModuleList(
                [net.transformer_blocks[0]] * repeats
            )
        latent = Wan22ImageToVideoLatent.execute(None, WIDTH, HEIGHT, FRAMES, 1)[0]
        pos, neg = torch.load(
            ROOT / "preflight" / "conditioning.pt",
            map_location="cpu",
            weights_only=True,
        )
        params = inputs(123)
        params["steps"] = 1
        began = []

        def before(*_):
            torch.mps.synchronize()
            began.append(time.monotonic())

        def after(*_):
            torch.mps.synchronize()
            available(8)
            print(
                "block seconds",
                round(time.monotonic() - began[-1], 3),
                "driver GiB",
                round(torch.mps.driver_allocated_memory() / 2**30, 3),
                flush=True,
            )

        net.transformer_blocks[0].register_forward_pre_hook(before)
        net.transformer_blocks[0].register_forward_hook(after)
        start = time.monotonic()
        out = stream_sample(model.model, pos, neg, latent, params)["samples"]
        assert (
            len(began) == 2 * repeats
            and torch.isfinite(out).all()
            and out.shape == latent["samples"].shape
        )
        print(
            "finite one step paired diagnostic",
            tuple(out.shape),
            "total seconds",
            round(time.monotonic() - start, 3),
        )


if __name__ == "__main__":
    run()
