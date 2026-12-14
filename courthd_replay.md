# External tennis replay

The HD detector scored 82 more hits on 6,808 presented frames across ten [Tennis Backview videos](https://www.kaggle.com/datasets/gastonarielfrancois/tenis-backview). It improved seven clips and regressed on three. A large annotation ambiguity makes the denominator especially important.

| Treatment of reference rows | Original | HD | HD wrong | HD missing |
| --- | ---: | ---: | ---: | ---: |
| [All coordinates as published](results/courthd/blind/literal.json) | 1,951/6,787 (28.75%) | 2,033/6,787 (29.95%) | 4,513 | 241 |
| [Exclude inferred upper-right placeholders](results/courthd/blind/report.json) | 1,951/2,237 (87.22%) | 2,033/2,237 (90.88%) | 200 | 4 |

The publisher describes center coordinates but does not specify a missing-value marker. Of 6,787 CSV coordinates, 4,550 fall within 28.63 px of the upper-right corner at 1280 × 720. The other 2,237 are at least 334.59 px away. The separation rule uses a 32 px radius. There are 21 additional displayed frames without CSV entries. None were shifted or filled in.

[Corner review](results/courthd/blind/corner_check.png) shows the first, middle and last suspected placeholder in every video. The 30 marked locations show background or a screen graphic. No visible ball is at those points. In 543 of these 4,550 rows, both player keypoints are also in the same corner. This supports treating those references as unknown, but cannot verify every individual point. The HD detector still emitted 4,334 unverified positions, including 21 on frames with no CSV entry. The higher percentage does not establish full-video accuracy.

## Forecasts after the detector change

The following are successes under the inferred noncorner reading. A hit requires the correct current ball and a forecast within 32 pixels at the nearest presentation timestamp. Every eligible start without a forecast is a miss. The final column restores the suspected corner placeholders.

| Horizon | Noncorner pairs | Linear | Physics | Real | + FastPAN2 | + PAN 2 | Both | Both on all CSV pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 ms | 1,861 | 1,334 | 1,309 | 1,276 | 1,280 | 1,292 | 1,287 | 1,287/6,732 |
| 250 ms | 1,513 | 305 | 284 | 289 | 265 | 295 | 268 | 268/6,652 |
| 500 ms | 1,085 | 41 | 26 | 44 | 36 | 39 | 36 | 36/6,516 |
| 1 s | 385 | 0 | 6 | 6 | 7 | 8 | 8 | 8/6,246 |
| 2 s | 351 | 0 | 1 | 5 | 9 | 8 | 9 | 9/5,706 |

FastPAN2 and PAN 2 refer to the simulation sources used by the lightweight forecaster. The combined student trails linear extrapolation through 500 ms. The tiny number of long-horizon hits does not establish useful long-term prediction.

## Frame accounting

| Video | Presented | CSV corner | Other CSV | Original hits | HD hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 689 | 437 | 250 | 209 | 230 |
| 2 | 802 | 528 | 272 | 260 | 241 |
| 3 | 867 | 662 | 202 | 179 | 147 |
| 4 | 998 | 602 | 394 | 358 | 366 |
| 5 | 357 | 191 | 164 | 104 | 144 |
| 6 | 956 | 681 | 273 | 265 | 267 |
| 7 | 773 | 502 | 269 | 231 | 267 |
| 8 | 513 | 332 | 179 | 153 | 179 |
| 9 | 627 | 455 | 170 | 160 | 158 |
| 10 | 226 | 160 | 64 | 32 | 34 |

Both streams routed 6,552 frames to tennis, 196 to cricket, 45 to basketball and 15 to football. Processing rate rose from 19.47 to 26.35 FPS with alternating model order on shared hardware. HD median latency was 18.88 ms, p95 126.79 ms, with 4,591/6,808 steps inside 33.33 ms. This excludes decoding and rendering. Player tables give two keypoints without bounding boxes, so the prior player-box benchmark cannot be reported here.

## Reproduction

See the [protocol](results/courthd/blind/replay_notes.md), [timestamp commitment](results/courthd/blind/display_commit.json), [annotation policy](results/courthd/blind/label_policy.json), [reference checksums](results/courthd/blind/references.json) and [scores commitment](results/courthd/blind/report_commit.json). Video10's final discard packet was at the stream end. Both engines received all 226 displayed frames. Every OpenCV timestamp agreed with FFmpeg to within one microsecond. The [pixel comparison](results/courthd/blind/visual_overlap.json) found no exact match against 3,185 cached training and development frames. Match identity and pretraining overlap remain uncertain.

Run `.runtime/bin/python courthd_labels.py` to verify and score the original committed rows offline. Run `.runtime/bin/python -m pytest -q test_courthd.py test_courthd_display.py test_tennis_tracknet.py` to check timing, strict frame indices, miss accounting, both CSV interpretations and the separate TrackNet baseline implementation.

## Comparison with a standard motion filter

The [OpenCV Kalman filter](https://docs.opencv.org/4.x/dd/d6a/classcv_1_1KalmanFilter.html) takes the same HD detections. Its state contains two coordinates and two velocities. The filter uses actual elapsed time and restarts after 160 ms without a measurement. It waits for two measurements before extrapolating. We chose the initial noise assumptions without fitting them on these videos. This is a retrospective reference after the Foresight runs were sealed.

| Horizon | Kalman hits | All labeled pairs | Pairs excluding the corner | Foresight combined hits | Straight-line hits |
|---|---:|---:|---:|---:|---:|
| 100 ms | 1,065 | 6,732 | 1,861 | 1,287 | 1,334 |
| 250 ms | 151 | 6,652 | 1,513 | 268 | 305 |
| 500 ms | 29 | 6,516 | 1,085 | 36 | 41 |
| 1 s | 0 | 6,246 | 385 | 8 | 1 all / 0 outside |
| 2 s | 0 | 5,706 | 351 | 9 | 0 |

Only one hit changes under the two label interpretations. The straight-line model scores one additional hit at one second when the corner is included. The denominators change at every horizon. [Kalman output](results/tennis_kalman/scores.json) records the counts and abstentions. To reproduce, run `.runtime/bin/python tennis_kalman.py`, then `.runtime/bin/python tennis_compare.py tennis_kalman`.

[Resampling the ten clips in pairs](results/tennis_kalman/sensitivity.json) gives a 95% interval for the HD detection change of −2.54 to +10.19 percentage points outside the corner, and −0.79 to +3.61 points using every coordinate. Both intervals include zero. This is descriptive because the clips may share participants. We cannot establish that the detector change improves every new match. Run `.runtime/bin/python tennis_uncertainty.py` for all 10,000 draws per comparison.
