# Contact, flight and curvature forecasts

Use `from motionimpact import Predictor` with the existing motionfinal constructor and `update(point, players, shift, confidence)`. Unchanged motionfinal weights passed explicitly bypass the branch correction. Without players this is the original predictor. The new weights include the complete original model. No new world-model inference or additional training images were used.

## Training-only comparison

The 15 SoccerNet training clips 060–074 come from a single football game. Each of five validation folds held out three adjacent clips. For each fold the original students were fitted without those three clips. Branch fitting used the same exclusion, including predictions made on the training clips by that fold’s students. The [selection rule](results/motionimpact/plan.md) uses these folds to choose horizons. This is development evidence. It cannot establish generalization to another game.

Inputs are continuous labeled ball and player histories within available training camera windows, with camera shifts estimated from images. All eligible start and end labels count toward the 32 px hit rate, including startup misses. Mean error is Euclidean distance in 1280 × 720 pixels on emitted forecasts. Fractional-frame endpoints are linearly interpolated. The table compares the combined FastPAN2 and PAN 2 student before and after correction.

| Horizon | Eligible | Emitted | Mean px before → after | Hits before → after | Folds with lower mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 ms | 2313 | 1768 | 5.52 → 5.46 | 1736 → 1738 | 4/5 |
| 250 ms | 2304 | 1765 | 15.21 → 15.01 | 1544 → 1550 | 5/5 |
| 500 ms | 2303 | 1763 | 38.24 → 37.91 | 1119 → 1123 | 2/5 |
| 1 s | 2246 | 1711 | 81.35 → 80.21 | 622 → 634 | 5/5 |
| 2 s | 2110 | 1613 | 154.43 → 148.88 | 289 → 302 | 5/5 |

The real-only student still had 649 and 306 hits at 1 and 2 s. Its own counts fell by 9 and 14 after correction. At 500 ms, real-only, FastPAN2 and PAN 2 students lost 6, 3 and 5 hits. PAN 2 lost 8 hits at 2 s. FastPAN2 lost 1 at 100 ms. All six variants and per-fold gains and losses are in [cv.json](results/motionimpact/cv.json). The linear and damped physics controls are unchanged.

## How it works

The approach models a possible encounter with a moving player near foot level. It computes time to the projected player boundary using relative velocity. One branch follows the player's motion after capture. Another reflects the approaching normal velocity using a restitution coefficient of 0.45. Other paths represent free travel under drag, settling with the camera, projected flight with bounce, and a curved flight from short-term lateral acceleration. The curve interpolates between hypothetical ±0.32 rad/s turn rates. `spin_half_span_px` measures half the separation of these two paths at each horizon. `moving_contact_support` represents a geometric proximity weight. Neither measures physical spin, depth, actual contact or calibrated event probability. A foot-level approximation can be inappropriate for hands and rackets.

For each student and horizon, robust nonnegative least squares learns how far to move toward each branch. Total branch weight is capped at 60%. Position changes are bounded by horizon. The model never selects the closest future after seeing the outcome. The radius is the 80th percentile of emitted fold errors in low or high moving-player proximity groups. It excludes detector errors. Cached FastPAN2 and published PAN 2 examples remain the original training sources.

[Update timing](results/motionimpact/timing.json) on 1,779 emitted training forecasts had median 0.95 → 1.16 ms and p95 1.95 → 2.57 ms. These exclude video decoding, detection, constructor time, network requests and rendering.

Run `.runtime/bin/python -m pytest -q motionimpact_test.py motionfinal_test.py motionhd_test.py` to check the model. Running `.runtime/bin/python motionimpact_fit.py` replaces only the local branch model and cross-validation report.
