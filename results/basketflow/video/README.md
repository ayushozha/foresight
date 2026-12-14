# Basketball broadcast replay

## What changed

The existing accelerated detector compares two full-frame scales plus a generic sports ball head. The patch classifier adds two overlapping crops, then scores local appearance using trained trees. The causal variant blends patch and original scores, boosts proposals near previous-frame candidates after removing camera translation, and applies the existing velocity and optical-flow checks. Only previous and current frames supply evidence. There is no initialization point, player input or future image. The sport is supplied.

The patch weights were trained on Boston–New York Game 1. The mix weight 0.90 won among 0.35, 0.65 and 0.90 by mean detection rate across development sources. Development improved 51 to 107 hits on 220 labeled Game 4 sampled frames and 10 to 12 on the 12-frame TrackNet train shard 5 development sample. See choice.json for all choices. No tuning followed the freeze.

## Evaluation boundaries

* **Fresh local holdout.** The first 90 frames of [TrackNetBasketball](https://huggingface.co/datasets/scoutaitpf/TrackNetBasketball/tree/53e0b980a5710aa0be51386b5393ad7c8ed24a96/processed_data/train) shard 6 come from the manifest's validation game 94 NBA broadcast (see start.jpg). The publisher calls this a training shard. It was reserved locally and had never been used here. Every third tensor row supplies three consecutive RGB frames. The first two adjacent triplets were checked against an overlapping tensor window. The BGR-converted frames are 512 × 288. Heatmaps are reduced to centres above half maximum. No new provider, match-level independence from pretraining, or verified native frame rate is claimed.
* **Repeat evaluation.** All five previously scored TrackNet test windows, 100 consecutive frames each, use the same stored BGR inputs and reference coordinates. Separate Orlando repeat scores cover all 64 previously evaluated HD images, organized by play and numbered order. These sampled images have irregular gaps. A gap larger than five frames clears the tracker. No time-based forecast is scored for Orlando.
* **Metrics.** A detection requires ≤32 pixels at 1280 × 720. A forecast needs both a correct current location and a correct endpoint on the same labeled ball. The frozen motionfinal.Predictor runs independently for each variant with identical camera shifts, no players, nominal 30 fps and five horizons. No world-model video is generated live. Latency covers just the detector and its own association, excluding model construction, shared camera estimation, decoding, forecasts and UI. The three detector orders rotate each frame.
* **Integrity.** selection.json precedes image staging. freeze.json hashes the development choice, code, motion weights and prior frozen patch chain before replay. inputs.json records source frames. commit.json covers all prediction files before game 94 reference retrieval. The previous regression labels already existed locally. No examples were removed.

Use basketflow_temporal.TemporalDetector().update(bgr, shift) on each frame. Pass camera translation in source pixels and keep a separate instance for each stream. Reset on cuts. Return is x, y and a ranking score in source coordinates, or None. The detector is research-only. No live files were edited.

Reproduction from the project root with .runtime/bin/python and a clean results/basketflow/video directory requires the existing frozen basketflow patch, training and dev inputs, and livehd regression frames and references. Run basketflow_video_data.py, then basketflow_video.py with dev, freeze, replay and score in order, then basketflow_video_verify.py and basketflow_video_pairs.py.

## Detection and timing

| Sample | Detector | Hits | Wrong | Missing | Outputs without labels | p50 / p95 ms |
|---|---|---:|---:|---:|---:|---:|
| Game 94 | Existing | 76/90 | 13 | 1 | 0/0 | 9.31 / 10.37 |
| Game 94 | Patch | 84/90 | 3 | 3 | 0/0 | 20.08 / 22.87 |
| Game 94 | Temporal | 88/90 | 2 | 0 | 0/0 | 20.07 / 22.53 |
| Five repeats | Existing | 117/481 | 288 | 76 | 14/19 | 9.61 / 11.48 |
| Five repeats | Patch | 165/481 | 128 | 188 | 6/19 | 21.62 / 25.35 |
| Five repeats | Temporal | 177/481 | 245 | 59 | 12/19 | 21.96 / 26.47 |
| Orlando repeat | Existing | 13/63 | 49 | 1 | 1/1 | 11.23 / 12.79 |
| Orlando repeat | Patch | 23/63 | 31 | 9 | 1/1 | 25.56 / 29.06 |
| Orlando repeat | Temporal | 24/63 | 38 | 1 | 1/1 | 25.88 / 29.63 |

The locally unseen NBA clip gained 12 hits with no losses against the existing stream. All 88 hits were also within 16 px. The 90 frames are correlated and span about three seconds. No near-duplicate fingerprint appeared among 39,227 cached prior frames at the six-bit Hamming threshold, with minimum distance 12. This single short window cannot establish 85% generalization.

The five repeat windows had 95 gains and 35 losses. Per-window existing to temporal hit counts were 1 to 28 of 100, 33 to 15 of 87, 19 to 37 of 100, 24 to 48 of 100 and 40 to 49 of 94. Window 2 regressed substantially. The temporal model more often reported a location than the patch model but also made many more wrong calls. Orlando gained 11 with no losses against the existing stream. See paired.json for each comparison.

## Combined predictor with both world-model training sources

| Sample | Detector | 100 ms | 250 ms | 500 ms | 1 s | 2 s |
|---|---|---:|---:|---:|---:|---:|
| Game 94 | Existing | 53/87 | 22/82 | 11/75 | 5/60 | 5/30 |
| Game 94 | Patch | 59/87 | 28/82 | 10/75 | 6/60 | 4/30 |
| Game 94 | Temporal | 64/87 | 26/82 | 10/75 | 7/60 | 5/30 |
| Five repeats | Existing | 72/457 | 23/427 | 10/388 | 6/315 | 4/189 |
| Five repeats | Patch | 100/457 | 29/427 | 12/388 | 3/315 | 2/189 |
| Five repeats | Temporal | 114/457 | 39/427 | 22/388 | 10/315 | 3/189 |

Better detection did not consistently translate into longer forecasts. Half-second hits dropped by one on the unseen window, and two-second hits fell by one on the five repeats. Full six-variant counts are in summary.json and the intermediate forecasts are in each source log.
