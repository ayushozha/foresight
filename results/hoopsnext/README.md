# Dedicated basketball transfer

The deployed path takes a BGR source image and camera shift in source pixels. Import BasketballDetector from hoopsnext, instantiate once per stream, call update(image, shift) for each frame and reset() at cuts. Output is (x, y, confidence) in original image coordinates or None. Confidence is the selected detector score or a decayed flow score. It is not calibrated probability.

## How it works

Two views at 640 and 448 pixels wide share one inference pass through the existing MTerryJack/Element-Detect-Basketball model. A separate YOLO11n pass supplies generic sports ball proposals at 512 pixels wide. The native pixel conversion reverses the scaling and padding in each view. The association score favors candidates close to the camera-compensated trajectory. When proposals disappear, forward-backward optical flow bridges up to two frames.

Only prior TrackNetBasketball training shards 1–4 supplied supervised examples for the lightweight logistic ranker. Training shard 5 was the development check. The networks themselves retain their pretrained weights. The ranker saw 120 proposals including 37 positives. An initial clipped score without an intercept tied plain transfer on development at 10/12. A corrected centered score with the fitted intercept fell to 0/12. The final selection in final.json disables the fitted adjustment and retains plain transfer, which beat the original detector's 9/12 on development. The sample is far too small for conclusions about training efficacy. selector.json preserves the initial development trial.

## Evaluation

* The fixed windows in selection.json were written before fetching additional frames. All 16 unused LaSOT basketball sequence IDs, 90 consecutive frames each, provide the held-out group. The four earlier LaSOT sequences, 120 frames each, are regression only. Source [LaSOT paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Fan_LaSOT_A_High-Quality_Benchmark_for_Large-Scale_Single_Object_Tracking_CVPR_2019_paper.pdf) and [pinned archive](https://huggingface.co/datasets/l-lt/LaSOT/tree/a97464600e8c1ab91eb91a47332a20732830585e).
* The additional sequences are from LaSOT's official training partition. The local training pipeline never saw these frames. Source distribution is shared with regression. Unknown third-party pretraining, similar scenes and shared subjects remain possible. preview.jpg shows all held-out starting frames. Many clips contain multiple basketballs, with a single designated target. The detector receives no starting location or target description. Choosing another real ball counts as wrong.
* Both methods are told the sport. This measures the dedicated path separately from automatic routing. Legacy uses rematch_specialist.hoop. Both run through the original livehd.Stream, same motionhd forecast and livehd_audit.measure. All frames count, including cold starts and missing forecasts. Scoring requires a visible nonzero reference box and 32 px radius at 1280 × 720. Future hits require the same target at both endpoints. Frame offsets 3, 8, 15, 30 and 60 assume nominal 30 fps. Frame timestamps are unavailable.
* freeze.json hashes all inputs before inference. commit.json hashes both pipelines' outputs before scoring. Zero counts may be absent from report.json. The paired 95% intervals in summary.json resample sequences with replacement 10,000 times, preserving each sequence's denominator. Interpret cautiously with only 16 sequences and four regression sequences. Timings cover Stream.step with simultaneous local jobs, excluding decoding, UI and display.
* overlap.json screens against all available prior sprint basketball, livehd basketball and rematch footage plus prior LaSOT regression frames. Distance is the Hamming distance between two 64-bit perceptual hashes. A threshold of six bits flags potential duplicate frames. The between-sequence screen also compares each held-out clip with the other 15 new clips. No clips are dropped.
* Reproduction uses hoopsnext_data.py, hoopsnext_fit.py, hoopsnext_overlap.py, hoopsnext_audit.py and hoopsnext_summary.py in a clean output directory with existing dependencies and the frozen hoopsfresh inputs. Run python -m pytest -q hoopsnext_test.py to verify the existing evidence.

## Frozen results

On the 16 new sequences, 93 of 1,440 frames had no visible reference target. The new method emitted 75 unverified positions on these frames compared with 52 from the original method. Of 1,347 visible targets, the dedicated detector improved from 583 to 788 hits (43.3% to 58.5%). It improved on 12 sequences, tied on one and declined on clips 8, 16 and 18. Missing predictions fell from 285 to 48. Wrong positions rose from 479 to 511. On clip 16 the new method had zero hits. The paired clip bootstrap interval for the change was +2.1 to +29.6 percentage points.

| Frame offset | Eligible | Legacy combined | Transfer combined | Transfer linear |
| --- | ---: | ---: | ---: | ---: |
| 3 | 1,266 | 275 | 417 | 402 |
| 8 | 1,181 | 127 | 211 | 192 |
| 15 | 1,068 | 51 | 124 | 100 |
| 30 | 844 | 9 | 42 | 25 |
| 60 | 418 | 3 | 5 | 6 |

The 480-frame regression improved from 130 to 223 detections, with no hits on clip 1. No near-duplicate frames were flagged against the 39,227 prior frames or between the 16 new sequences. Mean processing time on the new set rose from 54.6 to 77.2 ms per stream step under concurrent load. This run missed the 30 FPS target.
