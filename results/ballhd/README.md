# HD football ball localization

The CNN receives the current BGR image plus the two preceding grayscale frames resized to 960×540. It estimates a heatmap and a separate no-ball probability. Tracking adds a spatial prior based on measured camera translation and recent velocity. A missing observation can retain internal state for two frames, while the detector returns no ball. The score is an uncalibrated model confidence. There is no use of future frames or labels in inference.

## Data

- [SoccerNet SN-Tracking-2023](https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/tree/main) train.zip only. Training uses 2,460 1080p images from SNMOT-060 through SNMOT-074 in game 4. Each clip contributes five 16-frame windows and fourteen six-frame windows, including frames where the ball lacks a label. Development uses 240 frames from SNMOT-075 through SNMOT-077 in the same game. These are distinct time windows, unsuitable as evidence of cross-match generalization. IDs 6 and 9 are reserved for evaluation. Their metadata was read to split games. Their imagery and trajectory labels were excluded from all training and detector selection.
- [Totorotibo84, box2boxcam](https://huggingface.co/datasets/Totorotibo84/box2boxcam-football-ball-detection-dataset/tree/c05935cde371b2aa19f078c70852cfcca1d3764f) [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The compact model also uses 201 human-reviewed amateur training images shot from the sideline with a phone. See amateur/manifest.json for exact paths. Samples were resized, cropped, and augmented, with static images duplicated for prior frames. The author describes independent amateur footage. Match-identifying provenance cannot be independently verified.
- Augmentation includes partial ball obstruction, horizontal flip, spatial scale, brightness, color and blur. These are training techniques, not proof of invariance.
- The 944-frame initial experiment was trained from a partial download and is excluded from final model selection. The regular and compact candidates use the complete predetermined sampling grids. Both are trained from scratch. Neither uses PAN-simulated data for detection.

## Reproduce

Run from the project root on a Mac with MPS available.

```sh
.runtime/bin/python ballhd_data.py
.runtime/bin/python ballhd_extra.py
.export/bin/python ballhd_train.py --name regular --steps 3000
.export/bin/python ballhd_train.py --name tiny --steps 4200 --compact --extra
.export/bin/python ballhd_eval.py regular
.export/bin/python ballhd_eval.py tiny
```

Each development file has 240 rows ordered by clip, window and frame. Columns are frame number, detection milliseconds excluding JPEG decode, confidence (zero for no detection), and distance in 1280×720 coordinates. The missing prediction sentinel 100000 counts as a failure. Null means no label. The 32-pixel radius matches the previous audit. Lower radii are also reported. The check includes every cold start. Timing varies under load.

On a clean directory run `.runtime/bin/python ballhd_select.py` once after both evaluations. It selects the model with more hits at 32 pixels and breaks ties by detector latency. It refuses to overwrite an existing model. The selected regular model scored 155/192 compared with 140/192 for the smaller network. Of the remaining 37 labeled positions, 35 were wrong and two had no output. There were 47 unverified outputs on 48 unlabeled frames. These outputs must not be counted as successes. Confidence is uncalibrated and may be high on an incorrect location.

`.export/bin/python ballhd_stress.py` repeats the development windows with fixed camera offsets, dimmer lighting, horizontal blur and moving occluders. It never changes the network or modifies original frames. All 192 labeled opportunities count in each variant, including covered balls. The occluders travel independently of the labels. These stress tests measure sensitivity to specific synthetic changes, without establishing field performance.

## Development follow-up before external freeze

After the synthetic dim-light check exposed failures, a new luminance calibration was fit on 285 evenly scoped training-only samples (one frame for each planned window of game 4 training clips), using three luminance percentiles and an exposure correction limited to 2.5×. This calibration does not use the labeled position or the future. The regular model had 155/192 clean hits and 1/192 at 55% exposure. With calibration it scored 155/192 under both conditions. These are development diagnostics, not independent accuracy claims. Reproduce using `.runtime/bin/python ballhd_light.py`, `.export/bin/python ballhd_eval.py regular calibrated` and `.export/bin/python ballhd_stress.py regular`.

The compact training-set expansion was also evaluated on the full-width model with `.export/bin/python ballhd_train.py --steps 4800 --name diverse --extra` and `.export/bin/python ballhd_eval.py diverse calibrated`. A dual-scale probe with the regular weights was tested but had only 145/192 clean hits, so it was rejected.

## Deployed detector

The final detector is `ballhd_light.EnsembleDetector`. The network trained with the extra amateur frames reached 156/192. Averaging its heatmaps with the regular model before the spatial prior reached 158/192 (82.3%) with 34 errors. Of the 192, 153 ended within 8 pixels. An additional 46/48 unlabeled frames received an unverified detection. Median inference time excluding decoding was 7.18 ms, p95 8.39 ms. These development results do not establish the 85% target on new games. Runtime uses ONNX Runtime CoreML when available with CPU fallback.

`deployment.json` records operating hashes and metrics for both components and the ensemble. Reproduce with `.export/bin/python ballhd_eval.py ensemble` and `.export/bin/python ballhd_stress.py ensemble`. The perturbed development suite had 164 hits with translation, 161 with blur, 157 with dimming and 107 with moving occluders. All use the same 192 labeled opportunities. Occlusion remains a material weakness.
