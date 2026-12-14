# PAN 2 access and training data

## What counts as evidence

- The authenticated Reactor catalog returned 49 models, including only `reactor/fast-pan2` in the PAN family. [Reactor documentation](https://docs.reactor.inc/preview/fast-pan2-8q4x2m/overview) describes this eight-step distillation. The 11 cached image-conditioned training clips in [the local audit](results/panhd/fast_audit.json) each had 121 readable frames at 24 fps. All used seed 1000. Their existence establishes successful generation. Their tracks still need checking for drift.
- The [full model](https://huggingface.co/IFM/PAN2) had no Hugging Face inference provider in the [catalog snapshot](results/panhd/access.json). The [public Space](https://huggingface.co/spaces/akhaliq/PAN2/blob/main/app.py) loads that model and requested an xlarge GPU. The anonymous [API request](results/panhd/bounce-123/request.json) returned [quota exceeded](results/panhd/bounce-123/error.json). The signed-in browser session reported the same limit. Neither response provided a reset time. [Hugging Face](https://huggingface.co/docs/hub/spaces-zerogpu) documents daily allowances and 2× xlarge usage.
- [Published PAN 2 NVFP4 example](https://huggingface.co/BennyDaBall/PAN2-NVFP4-ComfyUI/blob/main/assets/PROMPTS.md) is a 50-step, third-party quantized sample of a dog catching a ball. We [verified its SHA-256](results/panhd/public/source.json). Two visible spans of the same sample, frames 0–64 and 92–120, produced [94 color-based ball estimates](results/panhd/published.json) in 512 × 288 screen coordinates at 24 fps. These include camera motion and the dog carrying the ball. Frames 65–91 are omitted from this training source because visibility was uncertain. These estimates have no role in evaluation or as proof of fresh inference.
- The local sampler uses [Comfy-Org/PAN2](https://huggingface.co/Comfy-Org/PAN2/tree/318dce05ad26deaf6c5f44cb1c4cd63c93f30597) under Apache 2.0, with its non-distilled INT8 ConvRot checkpoint, Qwen3.5 9B text encoder and Wan 2.2 VAE. This is quantized PAN 2. Full-precision equivalence is untested. The [pinned ComfyUI source](https://github.com/Comfy-Org/ComfyUI/tree/e9046258e6b3b08f4b22e7b1cd6c99dca31b6d69) supplies PAN2, common_ksampler and Euler. [Comfy's workflow](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_fastpan2.json) supplies its length-matched negative caption. The runner checks all three checkpoint hashes and verifies 44 blocks with no distilled heads. The [device test](results/panhd/probe.log) compares reduced, randomly initialized samplers on Metal. This hardware check cannot verify successful inference using trained weights.

## Runtime and recovery

Run from the project directory. The isolated `results/panhd/.local` environment is pinned by [versions.txt](results/panhd/versions.txt). The [manifest](results/panhd/manifest.json) records 37,838,497,376 bytes of weights. Four requests can be in flight. Each range is checked, then appended in order. A 20 GiB free-space guard runs before the download and each append. The downloader does not store credentials.

Check both processes and log progress. PID files alone are insufficient.

```sh
ps -p "$(cat results/panhd/download.lock),$(cat results/panhd/inference.lock)" -o pid,etime,rss,command
tail -4 results/panhd/download.log
tail -4 results/panhd/inference.log
df -h .
```

If the process is confirmed stopped, run the matching command to resume. The downloader uses an exclusive lock. Launch the waiter once the downloader holds its lock, or after all weights are present.

```sh
.runtime/bin/python -u panhd_download.py >>results/panhd/download.log 2>&1
results/panhd/.local/bin/python -u panhd_local.py --wait >>results/panhd/inference.log 2>&1
```

The encoder, sampler and decoder run in separate processes and require 14, 13 and 8 GiB available memory respectively. The sampler keeps weights on CPU and casts one layer at a time for Metal, checking for at least 3 GiB available after each step. If a guard trips, recover resources before resuming. A completed stage is reusable for unchanged inputs.

The first local generation is an original orange practice ball bouncing across a blue court, at seed 123, 576 × 320, 73 frames at 24 fps, 50 Euler steps with guidance 2.5. Verify `results/panhd/local-bounce-123/{request.json,receipt.json,output.mp4,detections.json,tracks.json}` together before using the output. The color tracker keeps ambiguous frames missing and breaks trajectories at gaps. Inspect the video for realism and detection quality before training. Keep fresh synthetic training separate from any prior frozen benchmark. No fresh inference should be claimed from a pending download or smoke test.

## Verification commands

```sh
.runtime/bin/python -m pytest -q panhd_test.py
.runtime/bin/ruff check --select E4,E7,E9,F,I panhd*.py
results/panhd/.local/bin/python panhd_probe.py
```
