# Football test on an external source

## Results

The prior and newly trained detectors processed all 1,237 labeled 1920×1080 images from 14 source clip IDs. They ran in alternating order and reset at each clip boundary or missing ordinal. This produced 41 uninterrupted runs. The underlying fixtures and frame rate are unknown.

| Detector | Hits within 32px | 8px hits | 16px hits | Wrong | Missing | Unverified | Correct adjacent pairs | Mean ms | p95 ms | Within 33.33ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stagger-guarded | 458/1237 (37.03%) | 434 | 438 | 773 | 6 | — | 345/1196 | 25.86 | 60.89 | 812/1237 |
| joint | 585/1237 (47.29%) | 549 | 562 | 651 | 1 | — | 471/1196 | 72.08 | 104.29 | 0/1237 |

Paired difference +10.27 percentage points. The 95% interval from resampling source clips is +4.88 to +15.61 points. The new detector recovered 199 prior failures and lost 72 prior hits. It improved 12 clip IDs, regressed on 2 and tied on 0. Several clips may be from the same match.

Correct localization requires a center within 32 pixels of an annotated ball center at 1280×720 normalization. Missing and wrong detections both count as failures. Every image has at least one annotated ball. The test cannot estimate how often the detector hallucinates a ball in an empty scene. Timing covers all detector calls including misses. The machine ran other workloads concurrently. Timings exclude decoding, player tracking, prediction and display.

| Source clip ID | Frames | Labeled | Previous hits | New hits | New wrong | New missing |
|---|---:|---:|---:|---:|---:|---:|
| 08fd33_0 | 89 | 89 | 21 | 41 | 48 | 0 |
| 0a2d9b_0 | 79 | 79 | 8 | 7 | 72 | 0 |
| 0bfacc_0 | 91 | 91 | 40 | 42 | 49 | 0 |
| 121364_0 | 89 | 89 | 21 | 43 | 46 | 0 |
| 2e57b9_0 | 89 | 89 | 30 | 25 | 64 | 0 |
| 40cd38_0 | 127 | 127 | 43 | 57 | 70 | 0 |
| 42ba34_0 | 78 | 78 | 3 | 21 | 57 | 0 |
| 4b770a_0 | 84 | 84 | 26 | 48 | 35 | 1 |
| 538438_0 | 86 | 86 | 43 | 44 | 42 | 0 |
| 54745b_0 | 86 | 86 | 64 | 74 | 12 | 0 |
| 573e61_0 | 91 | 91 | 10 | 11 | 80 | 0 |
| 798b45_0 | 89 | 89 | 62 | 79 | 10 | 0 |
| a9f16c_0 | 73 | 73 | 26 | 28 | 45 | 0 |
| c01561_0 | 86 | 86 | 61 | 65 | 21 | 0 |

Both training data and the inference architecture changed. This test measures their combined effect. The new model missed the 85% accuracy target and the 30 FPS detector budget. No deployment switch was made. The benchmark does not isolate the contributions of PAN 2 or FastPAN2.

## Development selection

The YOLO11n detector was fine-tuned on 2,839 images for seven epochs, including 607 additional HD training examples from an amateur sideline camera. The checkpoint selected on 72 broadcast validation stills came from epoch six. Its box mAP50 of 0.506 is distinct from the localization metric. We then ranked new temporal methods by equally weighting the two development groups.

| Candidate | Same-match sequential frames | Other broadcast stills | Combined development rate |
|---|---:|---:|---:|
| stagger-guarded | 159/192 | 39/56 | 76.23% |
| joint | 153/192 | 42/56 | 77.34% |
| compact | 167/192 | 31/56 | 71.17% |
| staggered | 159/192 | 40/56 | 77.12% |

## Integrity checks

The [protocol and source attribution](PROTOCOL.md) list the published data and selection rule. The holdout check compared decoded pixels and perceptual hashes with 5,972 known views, including all detector training and development images and previously used sprint training sources. No exact matches were found. The closest perceptual distance was ten bits against a six-bit flag threshold. This does not rule out separate frames from the same underlying fixture or all pretraining overlap. No GSR data was used.

Freeze SHA-256 `aa5ef740f7a65f28bb84e3e250d3656b5f8694f04c94ecaa49e4b12bce95c052`
Prediction SHA-256 `854f3dfb7cede2c718b2a129c06410edb54392e3f67eda50621703b5f19a0862`

[All scored images](score.json) · [Raw predictions](predictions.json) · [Overlap scan](overlap.json) · [Model lock](freeze.json)


## Reproduction

Use the existing export environment and a separate output copy, preserving all prior locked assets. Source metadata and the split are pinned in plan.json. The training commands are ballleague_train.py train and ballleague_train.py export. PyTorch warned that certain MPS operations can vary between runs. For the exact detector tested, preserve the hash-locked ONNX model.

The development commands are ballleague_dev.py baseline and ballleague_dev.py compare. The audit commands are ballleague_audit.py freeze and ballleague_audit.py predict. Fetch and score labels only after prediction with ballleague_score.py fetch and ballleague_score.py score. To use this detector from the existing stream, import detector from ballleague and pass detector("joint") as the detector argument.
