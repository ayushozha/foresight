# Fast causal football detector

Use `from ballrush import Rush` and instantiate `Rush("native-student8")`. The explicit variant is required for the results below. Each frame calls `update(bgr_frame, shift=None)`, where an optional camera translation is measured in input pixels. A missed frame returns None. Call reset on discontinuities. A shallow copy followed by reset shares compiled sessions and starts a separate stream.

The three-frame CNN reads current color and two prior grayscale frames. One template match verifies local movement in two neighborhoods. Cold starts and ambiguous detections use a second model on eight candidate patches. That model was exported at a smaller batch size and uses CoreML where available. Conditional ranking preserves the prior evidence for a missing ball. Scores are uncalibrated.

## Alternating-order paired benchmark

| Development set | Detector | 32px hits | Wrong | Missing | Unverified | Mean ms | p95 ms | Under 20ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Game 4 | Paths | 169/192 | 22 | 1 | 40/48 | 11.69 | 22.54 | 208/240 |
| Game 4 | Rush | 169/192 | 22 | 1 | 43/48 | 5.92 | 8.98 | 240/240 |
| V3 stills | Paths | 39/56 | 17 | 0 | 12/16 | 21.25 | 26.17 | 29/72 |
| V3 stills | Rush | 37/56 | 19 | 0 | 16/16 | 7.42 | 8.11 | 72/72 |

On game 4 both models localized both frames of 156/180 eligible consecutive pairs. Rush improved hits within 8 pixels from 164 to 165 on game 4 and lost one on V3. Unverified outputs are on images with no labeled ball center. All missing and wrong outputs on labeled frames counted as failures. Coordinates are normalized to 1280×720.

These are development measurements. No external test or GSR validation data was read. Rush was selected for preserving sequential accuracy and lowering detector latency. It lost two hits on the static cohort. The 16-candidate alternative achieved 39/56 on stills but fell to 164/192 on game 4. Workloads vary. An earlier, separate run under contention measured 15.49ms and 12.06ms p95 for the eight-candidate version on game 4 and V3, respectively. The paired comparison alternated invocation order on identical frames, with OpenCV limited to one thread. Timings include all update calls and exclude model loading, decoding, other objects, forecasting, transport and display.

Reproduce with `.export/bin/python ballrush_paired.py native-student8` in a separate copy. Tests use `.runtime/bin/python -m pytest -q ballrush_test.py`.

[Runtime hashes](deployment.json) · [Game 4 rows](paired-native-student8-sequential.json) · [V3 rows](paired-native-student8-stills.json)
