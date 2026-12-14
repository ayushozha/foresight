# Current position warnings

Instantiate one `TrackTrust` per stream. Use `trust.update(original_bgr, row)` after `row = stream.step(original_bgr)`. A result contains `status` (ok, review or unavailable), `warning`, `reasons` and `probability`. Call `trust.reset()` when restarting playback. The advisory does not modify the frame, ball estimate, trajectory, detector score or model state. The score estimates whether an emitted point is within 32 px of a single labeled current ball center at 1280 × 720. It does not estimate forecast correctness. Prefer displaying a review warning to replacing the detector score.

## Evidence

[Cross-validation report](results/tracktrust/report.json) from 320 ImpactStream development observations at 25 FPS. 48 frames had no reference point. 15 of 272 labeled frames had no detection. Of 257 scorable positions, 223 were correct and 34 wrong. Frames from a given clip were left out together when fitting and blending. Windows contain correlated frames and are too small to establish performance on new matches.

| Warning rule | Wrong positions flagged | Correct positions flagged | No warning | Correct when unflagged |
| --- | ---: | ---: | ---: | ---: |
| Raw detector score below 0.70 | 25/34 | 25/223 | 207/257 | 198/207 |
| Advisory | 29/34 | 30/223 | 198/257 | 193/198 |

The advisory caught four more wrong positions at a cost of five more false alarms. Its Brier score (mean squared probability error, lower is better) was 0.07668 versus 0.07637 for the raw score and 0.11998 for a constant trained on the remaining sources. Probability accuracy did not improve overall. Leaving a whole sport out of the calibration stage gave 0.07851. Basketball improved, football tied and tennis and cricket worsened. The underlying detectors already knew those sports. No unknown-sport detection claim is supported.

## Data and method

The only sources are training archive development clips SNMOT 075–077, TrackNet tennis training games 8 and 10 clip 1, basketball training shard 5 and cricket development sources 12 and 18. Each cricket still starts a new track. Neither ground truth nor sport labels are supplied to the stream. The football samples account for 184 of 257 scored detections.

Frozen scene confidence and class margin, image contrast near the detected point, temporal patch similarity, motion discontinuity, camera shift and raw detector score feed a regularized logistic model. Inner source splits determine how much to mix this estimate with the raw score. Low estimated reliability, weak object evidence, uncertain sport or abrupt motion can produce a review warning. A stationary ball can be correct. The [first attempt](results/tracktrust/initial/report.json) flagged 77 correct positions solely or partly because they were stationary and no wrong ones for that reason. Stationarity now adds context only to low reliability. This change used the development results, so the scores are exploratory.

[Latency measurements](results/tracktrust/timing.json) cover only the advisory call, using 272 labeled development centers as patch probes. Median 0.266 ms and p95 0.723 ms exclude the existing scene classifier and stream.

Run `.runtime/bin/python -m pytest -q tracktrust_test.py` to check source exclusion, evidence integrity and side effects. Rebuilding local advisory artifacts replaces them. Run `tracktrust_collect.py`, `tracktrust_fit.py`, then `tracktrust_timing.py` with the project runtime. No downloads are required.
