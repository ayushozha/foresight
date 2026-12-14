# PAN 2 Mac readiness checks

The active downloader owns a file lock and appends four parallel 8 MiB requests in exact order. A second downloader would repeat work. It cannot insert bytes safely into this process's pending queue. The running download and its waiting sampler remain unchanged.

| Component | Result | Scope |
| --- | --- | --- |
| Qwen text encoder | [50.62 s](results/panhd/preflight/encode.log) | Verified checkpoint. Exact positive and negative prompts gave finite 271 × 4096 and 1477 × 4096 embeddings. |
| Wan 2.2 VAE | [44.62 s](results/panhd/preflight/vae.log) | Verified checkpoint. Decoded a zero latent of shape 1 × 48 × 19 × 20 × 36 into a finite 73 × 320 × 576 × 3 tensor. No video exported. |
| PAN 2 sampler | [10.83 s](results/panhd/preflight/widthcheck8.log) | Diagnostic only. One full-width synthetic INT8 block repeated eight times per prompt with four synthetic text refiners. One Euler update, exact prompt lengths and target latent shape. Driver allocations leveled at 7.001 GiB. |
| Training inputs | 18 real, 9 FastPAN2 | All ten FastPAN2 training receipts checked. The tenth, sport38, fails the existing minimum-length rule after a jump. No new fit. |

The partial backbone header describes 44 blocks, 97 input channels and no distilled timestep grid. The width test reads only the header. It allocates placeholder tensors without reading any incomplete checkpoint payload. It does not verify downloaded weights, model quality, visual output, final memory usage or the runtime of all 44 distinct blocks. A linear timing estimate from warm Metal block timings is roughly 46 minutes for 50 paired Euler updates. Thermal throttling, memory pressure, loaded quantization metadata and device contention can change this materially.

## Reproduce

The isolated environment is `results/panhd/.local`. Keep at least 20 GiB of memory available for the component checks. Run each in a separate process. Avoid running these while the real sampler is active. Outputs from diagnostics cannot substitute for the real run.

```sh
results/panhd/.local/bin/python panhd_stagecheck.py encode
results/panhd/.local/bin/python panhd_stagecheck.py vae
results/panhd/.local/bin/python -c 'import panhd_widthcheck as w; w.run(8)'
.runtime/bin/python -m pytest -q panhd_test.py panhd_refit_test.py
```

The encoder diagnostic reuses the separate preflight conditioning file if it exists. Keep the production run directory independent. The shared video framework emitted duplicate AVFoundation receiver warnings during imports. Neither tensor diagnostic failed. Actual rendering and extraction remain unverified.

The [existing refit](panhd_refit.md) retains its predeclared 53-frame continuous minimum and review requirement. The real and FastPAN2 source windows at 100, 250, 500, 1000 and 2000 ms are respectively 10,442 / 10,317 / 10,153 / 9,870 / 9,354 and 675 / 648 / 594 / 486 / 270. A 73-frame PAN 2 clip can add at most 21 distinct start indices at 2 seconds, and these overlapping examples are correlated. Even a valid locally generated trajectory needs independent out-of-match validation.
