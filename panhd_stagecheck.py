"""Offline isolated PAN2 component diagnostics. No video or training data is created."""

import argparse
import time

from panhd_local import (
    FRAMES,
    HEIGHT,
    ROOT,
    VAE,
    WEIGHTS,
    WIDTH,
    available,
    inputs,
    stage,
    valid,
)

DEST = ROOT / "preflight"


def check(step):
    import torch

    available(20)
    run = inputs(123)
    DEST.mkdir(exist_ok=True)
    start = time.monotonic()
    conditioning = DEST / "conditioning.pt"
    if step == "encode":
        if not conditioning.exists():
            stage(step, DEST, run)
        for tokens in torch.load(conditioning, map_location="cpu", weights_only=True):
            data = tokens[0][0]
            assert data.shape[-1] == 4096 and data.isfinite().all()
            print("finite conditioning", tuple(data.shape))
    elif step == "vae":
        import nodes
        from comfy import sd, utils
        from comfy_extras.nodes_wan import Wan22ImageToVideoLatent

        path = WEIGHTS / VAE
        if not valid(path, run["model"]["weights"][VAE]):
            raise ValueError("VAE weight hash mismatch")
        with torch.inference_mode():
            weights, metadata = utils.load_torch_file(str(path), return_metadata=True)
            vae = sd.VAE(sd=weights, metadata=metadata)
            latent = Wan22ImageToVideoLatent.execute(None, WIDTH, HEIGHT, FRAMES, 1)[0]
            if torch.count_nonzero(latent["samples"]):
                raise ValueError("Expect empty test latent")
            print("empty shape-only input", tuple(latent["samples"].shape), flush=True)
            pixels = nodes.VAEDecode().decode(vae, latent)[0]
            if (
                tuple(pixels.shape) != (FRAMES, HEIGHT, WIDTH, 3)
                or not pixels.isfinite().all()
            ):
                raise ValueError("Invalid decoded shape")
            print("finite VAE shape", tuple(pixels.shape))
    print("wall seconds", round(time.monotonic() - start, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["encode", "vae"])
    check(parser.parse_args().step)
