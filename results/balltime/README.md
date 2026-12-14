# Football detector development benchmark

**distilled** won on the game 4 development split. These 240 HD images come from 15 sequential windows of 16 frames, spanning three clips from the same game used to train on separate clips. This does not measure new-match generalization.

| Method | Hits / 192 | Wrong | Missing | Unverified / 48 | Adjacent correct / 180 | Mean ms | p95 ms | Under 33.33ms / 240 | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 147 | 45 | 0 | 42 | 135 | 16.44 | 18.30 | 240 | 60.83 |
| joint-expanded | 153 | 39 | 0 | 48 | 141 | 29.23 | 32.27 | 238 | 34.21 |
| guarded | 141 | 29 | 22 | 34 | 128 | 32.85 | 40.75 | 149 | 30.44 |
| adaptive | 159 | 33 | 0 | 44 | 145 | 16.07 | 34.91 | 167 | 62.24 |
| adaptive-guarded | 156 | 10 | 26 | 19 | 144 | 22.12 | 44.32 | 131 | 45.20 |
| stagger | 154 | 38 | 0 | 47 | 143 | 13.67 | 25.26 | 239 | 73.18 |
| stagger-guarded | 159 | 29 | 4 | 35 | 145 | 15.61 | 31.23 | 231 | 64.07 |
| distilled | 159 | 31 | 2 | 46 | 147 | 15.14 | 28.23 | 240 | 66.06 |
| distilled-guarded | 158 | 26 | 8 | 34 | 146 | 17.82 | 40.03 | 208 | 56.13 |

A hit requires a center within 32 pixels at 1280×720 normalization. Every miss is counted. Adjacent correct requires two consecutive labeled frames in the same window and both predictions correct. Unverified denotes an output on a frame without a ball label. Timing covers all detector updates including misses and cold frames. Model loading, JPEG decoding, players, forecasting, transport and display are excluded.

The adaptive method scans with a small three-frame CNN at every frame, adding the full detector periodically or after uncertainty. Staggered versions alternate box verification and wide context scans on separate frames. Guarded uses two scales around candidate positions on uncertain box frames. Distilled versions replace the small CNN with one fine-tuned for 900 updates on 2,460 training images with 80% label loss and 20% supervision from the broader visual context teacher. Training and development used the existing local assets only. None of these detector timings measure PAN model inference.

Run .export/bin/python balltime_distill.py then .export/bin/python balltime_bench.py base joint:expanded guarded adaptive adaptive-guarded stagger stagger-guarded distilled distilled-guarded in a separate output copy. Hardware and concurrent workloads can change latency.
