# HD basketball detection

This is an isolated single-frame experiment. The sport is supplied. Each detector starts with no ball location and no memory. Timestamps are not used because these are sampled frames with irregular gaps. Do not replace a continuous stream tracker with this research detector without a separate test on continuous video.

## Sources and protocol

The [Roboflow basketball-player-detection-3 project](https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo) supplies the [2026 COCO snapshot](https://huggingface.co/datasets/koppolusameer/basketball-coco-20260416). The [Roboflow Basketball Players project](https://universe.roboflow.com/roboflow-universe-projects/basketball-players-fy4c2) supplies the [2025 COCO snapshot](https://huggingface.co/datasets/koppolusameer/basketball-coco-2025-04-02). Both dataset manifests specify CC BY 4.0. Local processing converts annotation boxes to centres. The plan records pinned revisions, ordered names and the primary rule.

* Training uses all 159 Boston–New York Game 1 images from the 2026 training partition. Development uses all 237 Game 4 images from the same partition. These are different games involving the same teams.
* External evaluation uses every Boston–Orlando frame in the 2026 validation and test partitions and the entire 2025 test partition. Neither set was used for training or selection. The first source shares Boston and its annotation provider with training. Neither source establishes absence from the original third-party networks' pretraining.
* A hit means any ball or ball-in-basket centre within 32 px at 1280 × 720. A stricter secondary check uses only the ball class and 16 px. An unlabeled frame contributes to the unverified output count and never counts as a hit. A frame can contain multiple boxes, sometimes tiny markings or a larger basket region. This score is not identity tracking or precise contact localization.
* Baseline is hoopsfast.AcceleratedBasketballDetector at cold track start. Two overlapping square crops supply higher-resolution proposals using the same frozen ONNX weights. A logistic model scores their geometry and colour. The second classifier adds radial edge and local colour contrast, learning 64 shallow boosted trees from the same 2,299 candidate boxes (289 positives). Both classifiers were supervised exclusively by Game 1. Confidence is a score, not a calibrated probability.

## Selection

| Method | Game 4 hits / 220 | Wrong | Missing | Outputs on 17 unlabeled |
|---|---:|---:|---:|---:|
| Existing | 55 | 99 | 66 | 11 |
| Logistic rank only | 61 | 68 | 91 | 8 |
| HD crops only | 67 | 152 | 1 | 17 |
| HD + logistic | 79 | 83 | 58 | 9 |
| HD + boosted patch classifier | 104 | 39 | 77 | 12 |

The first four were compared in dev.json and locked in freeze.json. A fifth development variant was added after that comparison, selected on development hits and separately locked in final_freeze.json before fetching external images. All predictions were committed in commit.json before fetching the external annotation files. Inputs, counts and predictions are local, with no changes to the application.

## Reproduction

From the repository root run the following in a clean results/basketflow directory with .runtime/bin/python. No output overwrites are allowed. Runtime timings differ across reruns.

```
basketflow_data.py dev
basketflow_fit.py extract
basketflow_fit.py fit
basketflow_patch_fit.py fit
basketflow_data.py eval
basketflow_patch_fit.py eval
basketflow_data.py labels
basketflow_fit.py score
basketflow_review.py
```

Use basketflow_patch.PatchDetector().update(original_bgr) to get x, y, score in source pixels or None. CoreML was used for evaluation. Tests in basketflow_test.py cover tile geometry, split names, scoring and equivalence of serialized tree probabilities with scikit-learn.

## Held-out images

| Source and method | Hits | Wrong | Missing | Unverified | Median / p95 ms |
|---|---:|---:|---:|---:|---:|
| Orlando existing | 12/63 | 50 | 1 | 1/1 | 9.32 / 13.34 |
| Orlando HD + logistic | 17/63 | 46 | 0 | 1/1 | 18.30 / 24.39 |
| Orlando HD + patch | 23/63 | 31 | 9 | 1/1 | 21.47 / 30.98 |
| 2025 existing | 7/19 | 9 | 3 | 5/5 | 14.42 / 16.26 |
| 2025 HD + logistic | 8/19 | 11 | 0 | 4/5 | 27.26 / 30.43 |
| 2025 HD + patch | 9/19 | 4 | 6 | 3/5 | 33.49 / 43.46 |

Across the two sets, 82 images were 1080p and 6 were 720p. Of 88 frames, 82 had labels. The selected patch model improved 19/82 to 32/82, or 23.2% to 39.0%. The stricter 16 px test gave identical hits. Fourteen misses became hits and one hit became a miss. The patch model returned no location 15 times versus four for the existing detector. Aggregate p50/p95 warm detector times were 23.08/38.50 ms versus 10.44/15.27 ms, excluding construction, decoding, sport recognition, forecasts and rendering. Inputs are correlated within the same game. This result does not establish performance across all basketball games.

The duplicate screen in review.json found no 64-bit perceptual hashes within six bits of training, development, the opposite external set or 39,227 previously archived fingerprints from hoopsnext/previous.npy. That cache covers prior sprint and livehd basketball, rematch clips and four LaSOT sequences, not every previous frame in the project. The first review reports gains/losses for the logistic challenger. Run basketflow_paired.py to verify both freezes and commit, and regenerate paired.json with every outcome and the selected patch model's gains/losses.
