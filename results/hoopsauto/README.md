# Automatic basketball replay

This is a repeat on 1,920 previously evaluated LaSOT frames. It does not establish fresh generalization. The same [pinned LaSOT archive](https://huggingface.co/datasets/l-lt/LaSOT/tree/a97464600e8c1ab91eb91a47332a20732830585e) and [prior window definitions](../hoopsnext/README.md) apply. The 16-sequence group supplies 90 consecutive frames per clip, and the four original sequences supply 120 each. Clips include drills with multiple balls. LaSOT designates one target, and a different real ball counts as wrong. Neither engine receives a sport, an initial target or a sequence identifier.

Both engines come from the live application factory. **multi** uses the automatic MultiSport pipeline with CPU inference on the basketball heads. **fastmulti** changes just those two heads to ONNX Runtime CoreML sessions. The shared sport classifier, other sports' detectors and motion predictor operate identically. CPU fallback is available for unsupported operations and for general-head inputs that do not fit 512 × 288. Both session provider lists are verified. This does not prove that every operation executes on the Neural Engine.

* freeze.json binds code, model weights, the web factory and the original frozen inputs. Each method gets a fresh stream per sequence, including cold start. Each frame is decoded once, hashed and copied to each stream. The call order alternates by frame.
* pair-N.json files store one record per frame per engine, including routes, predictions, scores, state and timings. commit.json hashes all of these files before scoring. No tuning or training occurs.
* report.json contains repeat16, repeat4 and all, with per-clip metrics, routes and endpoint counts. Missing count keys mean zero. Deltas equal fastmulti minus multi. Paired drift measures Euclidean distances in 1280 × 720 pixels between outputs when both are available. It is distinct from error relative to the label. Score drift is absolute. The forecast comparisons use the combined model.
* ledger.json traces every image and all eligible combined endpoints, with entries ordered [multi, fastmulti]. Unverified detections are outputs where a visible reference was unavailable. A hit requires the same designated target within 32 pixels at both start and endpoint. An abstention or missed start fails. The nominal 30 fps offsets are 3, 8, 15, 30 and 60 frames. Exact timestamps are unavailable.
* Timing covers Stream.step including routing, tracking and predictions. Initialization, JPEG decoding, frame copies, display and network are excluded. Reciprocal mean step time is estimated processing throughput, not measured camera or UI FPS. Concurrent local jobs can affect performance.
* Reproduce with hoopsauto.py then hoopsauto_score.py in a fresh output folder. Recheck saved results with python -m pytest -q hoopsauto_test.py.

## Result

Both engines localized the same 701 of 1,827 visible targets within 32 px (38.37%). These include 478 of 1,347 on the 16-sequence repeat and 223 of 480 on the original four sequences. Both routed 1,380 frames to basketball, 330 to tennis and 210 to cricket. The accelerated path used both CoreML sessions on 990 frames and fell back to CPU for the general detector on 390. Acceleration converted three missing outputs to three wrong positions, bringing errors to 1,012 wrong and 114 missing. Each engine also emitted 86 unverified detections on 93 unlabeled frames.

| Forecast | Eligible | CPU basketball | Accelerated basketball | Median / max difference, px |
|---|---:|---:|---:|---:|
| 100 ms | 1,734 | 472 | 472 | 0.27 / 22.46 |
| 250 ms | 1,629 | 299 | 302 | 0.44 / 35.56 |
| 500 ms | 1,488 | 192 | 196 | 0.66 / 49.74 |
| 1 s | 1,204 | 54 | 59 | 0.86 / 59.89 |
| 2 s | 658 | 12 | 11 | 1.09 / 64.42 |

The 1,796 frames with two center estimates had median difference 0.138 px, p95 0.644 px and maximum 14.28 px. Forecast differences above use all 1,378 frames with two combined forecasts, including frames without a visible future label. One frame changed forecast availability and 34 changed tracking state.

Mean processing time decreased from 110.56 to 30.36 ms. Acceleration had p95 82.10 ms and finished 1,555 of 1,920 steps within 33.33 ms. Basketball-routed frames alone averaged 35.47 ms with acceleration. The host was under unusually high concurrent load during the last clips. This run does not demonstrate sustained 30 FPS camera processing.
