"""Smoke test a small PAN2 graph and ConvRot quantized projection on this device.

Requires the Comfy-Org ComfyUI environment. Uses generated test weights.
No model weights are downloaded, and no resulting data is used for training.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent / "results/panhd/ComfyUI"))
import comfy.model_management as mm
import comfy.ops as ops
from comfy.ldm.pan2.model import PAN2


@torch.inference_mode()
def probe():
    device = mm.get_torch_device()
    dtype = torch.bfloat16
    disabled = ops.get_disabled_quant_formats(device)
    op = ops.mixed_precision_ops(compute_dtype=dtype, disabled=disabled)
    linear = op.Linear(256, 256, bias=False, device="cpu")
    info = dict(format="int8_tensorwise", convrot=True, convrot_groupsize=256)
    linear.load_state_dict(
        dict(
            weight=torch.randint(-32, 33, (256, 256), dtype=torch.int8),
            weight_scale=torch.full((256, 1), 0.01),
            comfy_quant=torch.tensor(
                list(json.dumps(info).encode()), dtype=torch.uint8
            ),
        )
    )
    x = torch.randn((1, 32, 256), dtype=dtype)
    ref = linear(x).float()
    y = linear.to(device)(x.to(device)).cpu().float()
    err = (ref - y).norm() / ref.norm()
    print(
        "backend",
        device,
        "INT8 dequantization",
        linear._full_precision_mm,
        "relative CPU difference",
        float(err),
        flush=True,
    )
    if not err < 0.05:
        raise ValueError("projection mismatch")
    net = PAN2(
        dim=256,
        num_heads=2,
        num_layers=1,
        num_refiner_layers=1,
        text_dim=256,
        adaln_curve_grid=4097,
        adaln_curve_dim=192,
        device="cpu",
        dtype=dtype,
        operations=ops.manual_cast,
    )
    for p in net.parameters():
        p.uniform_(-0.01, 0.01)
    net.context_type_embedding.zero_()
    net.adaln_t_table.zero_()
    net.to(device)
    v = torch.randn((1, 97, 3, 8, 8), device=device, dtype=dtype)
    out = net(v, torch.tensor([0.5], device=device), x.to(device))
    if not out.isfinite().all():
        raise ValueError("PAN2 layer returned non-finite values")
    print("reduced graph finite", list(out.shape))
    # Validate streaming sampler against the official common_ksampler on the
    # same miniature network, same classifier-free guidance, same seed.
    import nodes
    from comfy import model_patcher, supported_models

    from panhd_local import inputs, stream_sample

    config = supported_models.PAN2(
        dict(
            dim=256,
            num_heads=2,
            num_layers=1,
            num_refiner_layers=1,
            text_dim=256,
            adaln_curve_grid=4097,
            adaln_curve_dim=192,
        )
    )
    config.set_inference_dtype(dtype, dtype)
    config.custom_operations = ops.manual_cast
    small = config.get_model({}, device="cpu")
    small.diffusion_model = net.to("cpu")
    patch = model_patcher.ModelPatcher(
        small, load_device=device, offload_device=torch.device("cpu")
    )
    latent = {"samples": torch.zeros((1, 48, 3, 8, 8))}
    params = inputs(123)
    params["steps"] = 3
    positive, negative = [[x, {}]], [[x[:, :16], {}]]
    streamed = stream_sample(small, positive, negative, latent, params)["samples"]
    official = nodes.common_ksampler(
        patch, 123, 3, params["cfg"], "euler", "simple", positive, negative, latent
    )[0]["samples"]
    torch.testing.assert_close(streamed.cpu(), official.cpu(), atol=0.01, rtol=0.01)
    print(
        "max reduced sampler difference",
        float((streamed.cpu() - official.cpu()).abs().max()),
    )


if __name__ == "__main__":
    probe()
