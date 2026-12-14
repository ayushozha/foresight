"""Offline PAN2 INT8 sampler. Keep each large component in a separate process."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time

from panhd import FPS, ROOT, caption
from panhd_download import GIB, MODEL, REPO, REVISION, TEXT, VAE, room, valid
from panhd_download import ROOT as WEIGHTS

sys.path.insert(0, str(WEIGHTS.parent.resolve()))
STAGES = ("encode", "sample", "decode")
WIDTH, HEIGHT, FRAMES, STEPS, CFG = 576, 320, 73, 50, 2.5


def inputs(seed):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    template = (ROOT / "template.json").read_bytes()
    if (
        manifest["revision"] != REVISION
        or manifest["model"] != REPO
        or hashlib.sha256(template).hexdigest() != manifest["template_sha256"]
    ):
        raise ValueError("Unexpected checkpoint or prompt template")
    workflow = json.loads(template)
    graphs = [workflow, *workflow.get("definitions", {}).get("subgraphs", [])]
    fixed = next(
        n["widgets_values"][0]
        for g in graphs
        for n in g["nodes"]
        if n["type"] == "StringFormat" and "video_style" in n["widgets_values"][0]
    )
    negative = json.loads(fixed.format(a=(FRAMES - 1) / FPS))
    return dict(
        seed=seed,
        model=manifest,
        checkpoint=MODEL,
        prompt=caption(),
        negative=negative,
        width=WIDTH,
        height=HEIGHT,
        frames=FRAMES,
        steps=STEPS,
        cfg=CFG,
        fps=FPS,
        sampler="euler",
        scheduler="simple",
    )


def available(required):
    import psutil

    ram = psutil.virtual_memory()
    usable = ram.available / GIB
    if usable < required:
        raise MemoryError(f"Available {usable:.1f} GiB, requires {required} GiB free")
    room(ROOT, 256 * 1024**2)


def stream_sample(model, pos, neg, latent, run):
    """Comfy Euler with CPU-resident weights and layer-by-layer MPS casts."""
    import torch
    from comfy import model_management, sample, samplers
    from comfy.k_diffusion.sampling import sample_euler

    if run["sampler"] != "euler" or run["scheduler"] != "simple":
        raise ValueError("Only simple Euler supported")
    device = model_management.get_torch_device()
    sigmas = samplers.calculate_sigmas(
        model.model_sampling, run["scheduler"], run["steps"]
    ).to(device)
    noise = sample.prepare_noise(latent["samples"], run["seed"]).to(device)
    cond = model.concat_cond(noise=noise)
    if len(pos) != 1 or len(neg) != 1:
        raise ValueError("Expected exactly two unweighted captions")

    def guided(x, t):
        positive = model.apply_model(x, t, c_concat=cond, c_crossattn=pos[0][0])
        negative = model.apply_model(x, t, c_concat=cond, c_crossattn=neg[0][0])
        return negative + (positive - negative) * run["cfg"]

    def guard(state):
        if device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        available(3)
        print(f"Euler step {state['i'] + 1}/{run['steps']}", flush=True)

    if sigmas[0].item() != 1 or sigmas[-1].item() != 0:
        raise ValueError("Expected full flow schedule")
    out = sample_euler(guided, noise, sigmas, callback=guard, disable=True)
    return {"samples": model.process_latent_out(out).cpu()}


def stage(name, folder, run):
    import nodes
    import torch
    from comfy import sd, utils
    from comfy_extras.nodes_wan import Wan22ImageToVideoLatent

    ckpt = dict(encode=TEXT, sample=MODEL, decode=VAE)[name]
    path = WEIGHTS / ckpt
    if not valid(path, run["model"]["weights"][ckpt]):
        raise RuntimeError("Missing or corrupt " + ckpt)
    available(dict(encode=14, sample=13, decode=8)[name])
    print("Running", name, flush=True)
    enc = folder / "conditioning.pt"
    latent = folder / "latent.pt"
    with torch.inference_mode():
        if name == "encode":
            clip = sd.load_clip(
                ckpt_paths=[str(path)],
                clip_type=sd.CLIPType.PAN2,
                model_options={"dtype": torch.bfloat16},
            )
            outputs = []
            for key in ["prompt", "negative"]:
                text = json.dumps(run[key], separators=(",", ":"))
                encoded = nodes.CLIPTextEncode().encode(clip, text)[0]
                if not torch.isfinite(encoded[0][0]).all():
                    raise RuntimeError("Nonfinite text encoding")
                outputs.append(encoded)
            torch.save(outputs, enc.with_suffix(".tmp"))
            enc.with_suffix(".tmp").replace(enc)
        elif name == "sample":
            pos, neg = torch.load(enc, map_location="cpu", weights_only=True)
            model = sd.load_diffusion_model(
                str(path), model_options={"dtype": torch.bfloat16}
            )
            backbone = model.model.diffusion_model
            if (
                type(backbone).__name__ != "PAN2"
                or backbone.pdd_sigmas is not None
                or len(backbone.transformer_blocks) != 44
            ):
                raise ValueError(
                    "Expected the 44-block PAN2 backbone without distilled heads"
                )
            empty = Wan22ImageToVideoLatent.execute(None, WIDTH, HEIGHT, FRAMES, 1)[0]
            print(
                "Verified PAN2 config",
                len(backbone.transformer_blocks),
                "blocks",
                flush=True,
            )
            generated = stream_sample(model.model, pos, neg, empty, run)
            if not generated["samples"].isfinite().all():
                raise RuntimeError("Nonfinite latent")
            torch.save(generated, latent.with_suffix(".tmp"))
            latent.with_suffix(".tmp").replace(latent)
        elif name == "decode":
            generated = torch.load(latent, map_location="cpu", weights_only=True)
            weights, metadata = utils.load_torch_file(str(path), return_metadata=True)
            vae = sd.VAE(sd=weights, metadata=metadata)
            images = nodes.VAEDecode().decode(vae, generated)[0]
            if (
                tuple(images.shape) != (FRAMES, HEIGHT, WIDTH, 3)
                or not images.isfinite().all()
            ):
                raise ValueError("Unexpected decoded movie")
            frames = (images.clamp(0, 1) * 255).round().byte().cpu().numpy()
            tmp = folder / "decoded.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{WIDTH}x{HEIGHT}",
                    "-r",
                    str(FPS),
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "15",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(tmp),
                ],
                input=frames.tobytes(),
                check=True,
            )
            digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
            tmp.replace(folder / "output.mp4")
            (folder / "receipt.json").write_text(
                json.dumps(dict(sha256=digest, completed=time.time()), indent=2)
            )


def await_weights():
    # Acquire the same lock as the downloader, then inspect all final sizes.
    with (ROOT / "download.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        for key, meta in inputs(123)["model"]["weights"].items():
            path = WEIGHTS / key
            if not path.exists() or path.stat().st_size != meta["size"]:
                raise RuntimeError(
                    "Download incomplete. Resume panhd_download.py before inference."
                )


def main(seed, step):
    run = inputs(seed)
    folder = ROOT / f"local-bounce-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "request.json"
    if config.exists() and json.loads(config.read_text()) != run:
        raise ValueError("Run directory contains different inputs")
    config.write_text(json.dumps(run, indent=2))
    if step:
        stage(step, folder, run)
        return
    for name, artifact in zip(STAGES, ("conditioning.pt", "latent.pt", "receipt.json")):
        if not (folder / artifact).exists():
            subprocess.run(
                [sys.executable, __file__, "--seed", str(seed), "--step", name],
                check=True,
            )
    from panhd_export import local_tracks

    print(local_tracks(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--step", choices=STAGES)
    parser.add_argument(
        "--wait", action="store_true", help="wait for a running guarded download"
    )
    args = parser.parse_args()
    if args.step:
        main(args.seed, args.step)
    else:
        with (ROOT / "inference.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock.seek(0)
            lock.truncate()
            print(os.getpid(), file=lock, flush=True)
            if args.wait:
                print("Waiting for the PAN2 download", flush=True)
                await_weights()
            main(args.seed, None)
