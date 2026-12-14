# Independent PAN 2 refit

Run from the project root with the existing `.runtime` environment. [The fixed plan](panhd_refit_plan.json) predates the first locally generated video. It pins one request (seed 123), the inference implementation, the archive manifest and the source files. The script never reads benchmark or selection reports. It never deploys a predictor.

## Review first

1. Run `.runtime/bin/python panhd_refit.py` after the local generation completes. This verifies all checkpoint hashes, the exact request, a fresh receipt, expected artifacts, video shape and timing, and the orange-ball extraction on every decoded frame. It prints the SHA-256 map for the review and exits without training.
2. Watch the full [local clip](results/panhd/local-bounce-123/output.mp4) and inspect [detections](results/panhd/local-bounce-123/detections.json). Confirm the orange foreground is the same ball throughout the trace. Check the path against the actual video for occlusions, swaps, camera motion and physically implausible behavior. If rejected, record the reason and do not fit. Keep that failed attempt in the record.
3. After inspection, create `results/panhd/refit/review.json` with the exact map in `sha256`, the reviewer's identity in `reviewer`, concrete findings in `observations`, and accurate booleans for `full_video_viewed`, `ball_identity_verified`, and `motion_plausible`. Every attestation must be affirmative. Hash checks bind the declared review to the exact files. Human inspection remains necessary.
4. Run `.runtime/bin/python panhd_refit.py --fit`. Output is write-once at `results/panhd/refit/model.json`. Verification tests run with `.runtime/bin/python -m pytest -q panhd_refit_test.py`.

## Scoring boundaries

The fit uses 18 real tracks from 15 SoccerNet training sequences in game 4, the cached FastPAN2 training subset, and one fresh local PAN 2 INT8 ball trajectory. It excludes all published demonstration tracks. Each teacher adds weight 0.2 to a real-data objective of weight 1.0. All four robust regressions use the same design, deterministic noise, mirrored augmentation and five horizons (100, 250, 500, 1,000 and 2,000 ms). The model accepts `motionhd.Predictor(model=...)` and keeps linear and physical baselines separate.

A trajectory must have at least 53 consecutive samples at 24 fps to cover 160 ms history plus 2 seconds ahead. Coordinates are converted to 1280 × 720. The training filter rejects out-of-bounds or nonfinite coordinates, motion spanning under 16 pixels, fewer than one in four steps of at least half a pixel and any step above the historical 40-pixel identity threshold. Cached FastPAN2 tracks stop before the first identity jump. All ten historical training records are verified. One (sport38) has only two usable samples, and its exclusion is logged in the output. A missing or rejected local PAN 2 track prevents the entire fit. These quality checks concern training inputs only. Keep all failures in any later independent evaluation.

Load the resulting JSON explicitly in a separate experiment. A single generated clip cannot establish a general PAN 2 advantage. Freeze the new weights and test on a separate untouched set before making performance claims.
