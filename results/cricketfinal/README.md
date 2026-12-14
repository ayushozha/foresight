# Cricket specialist v2

## Evidence and scope

- Training and the development decision use the earlier source-disjoint split only. See [cricketnext methodology](../cricketnext/README.md). The prior held-out files did not enter training or development.
- The detector fuses local image detail at quarter resolution with a larger receptive field at one-eighth resolution. Training starts from random weights and uses 1,636 training images with brightness variation, blur, horizontal reflection and random scale. Checkpoints at 1,200, 2,400 and 3,600 steps compete with the prior specialist on the same 44 development samples. The winner scored 23/44 against the original 19/44.
- On sequences only, the detector boosts regions where motion exceeds the surrounding average, with optional camera translation compensation. It uses the previous measured position and a smoothed velocity for a short-range prior. No extrapolated point is emitted for a missing measurement. The automatic gate remains the frozen v1 model trained on cricket, basketball, tennis and football examples. Its 0.5 threshold stays fixed.
- Every still is evaluated independently. The automatic comparison computes the gate once per image. Both arms share exactly the same fallback when it rejects cricket. On synthetic video, each arm executes the full AdaptiveStream with its own causal state using the source FPS. Standalone specialists run separately. Every 32-pixel success uses a 1280 × 720 reference plane. Misses and wrong locations both count. Paired rows give both correct, both misses, new-only gains and old-only losses. Call timing on stills excludes decoding, gating, trajectory forecasts and display.
- Model selection, the input manifests, the original freeze, the evaluation code and the model were frozen before any scored predictions. Predictions for the complete sets were committed before reference joins. Model provenance and test images were checked against upstream hashes.

## Evaluation sources

[Roboflow Cricket Dataset v4](https://universe.roboflow.com/cricket-ball-tracking-dataset/cricket-dataset-z2wkt/dataset/4) by cricket-ball-tracking-dataset, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via this [pinned repository](https://github.com/redhammer000/Ball_Tracking/tree/1bfb59251b9a35e71ed3b2b5c101210644531d81). All 1,139 distinct numeric IDs in the youtube filename family are retained, taking the first lexical augmentation per ID. No exact image bytes match any files in the earlier training, development and evaluation plan. The content is from the same archive, so match-level independence, overlap after reencoding and pretraining exposure remain unknown. One original ID, 1006, had been previewed during initial dataset discovery. Its result stays included. Unknown or missing class-0 labels are counted separately. YOLO centers are mapped to the evaluation reference plane. These are still detections. The file ordering and mirrored augmentation prevent treating them as a temporal benchmark.

[Cricket-synth](https://huggingface.co/datasets/Ranvin36/cricket-synth/tree/80780e5c33367435d964db294537dcc20f7c7383) by Ranvin36, MIT. The pinned snapshot includes 410 label files but only three clips have matching rendered frame files. We use all 110 published frames across those clips, including partial footage. Synthetic labels give projected ball centers and visibility, with invisible frames outside the localization denominator. Output counts on invisible frames can be read as false alerts. Synthetic scenes do not establish real-world performance.

## Verification

Run `.runtime/bin/python -m pytest -q cricketfinal_test.py` for a read-only check of source hashes, commit, reset behavior and coverage. Never retrain in a frozen evaluation workspace. The build order in a fresh copy is cricketfinal_data.py with the existing verified source trees and metadata, cricketfinal_train.py in the export environment, then cricketfinal_eval.py in the runtime environment.

## Frozen result

| Source | Method | Before | After | Gains | Losses |
| --- | --- | ---: | ---: | ---: | ---: |
| Real stills | Automatic | 415/861 | 441/861 | 53 | 27 |
| Real stills | Cricket specialist | 415/861 | 444/861 | 58 | 29 |
| Synthetic delivery footage | Automatic | 2/89 | 9/89 | 8 | 1 |
| Synthetic delivery footage | Cricket specialist | 2/89 | 9/89 | 8 | 1 |

The new automatic path placed 376 balls in the wrong location and missed 44 labeled opportunities. On the other 278 stills lacking ball annotations, it produced 252 unverified detections, up from 243. The routing model chose cricket on 1,017 of the 1,139 stills. Both versions located the discovery preview image correctly. In the synthetic test all 110 frames routed to cricket. On 21 invisible-ball frames, the number of false alerts rose from 1 to 2. The automatic hit-rate improvement applies to these sources only. In particular, the 51.22% rate on labeled real stills cannot be attributed to temporal tracking since each still starts with no history.
