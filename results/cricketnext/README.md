# Cricket detector transfer test

## Data and attribution

[Cricket Dataset v4 by cricket-ball-tracking-dataset](https://universe.roboflow.com/cricket-ball-tracking-dataset/cricket-dataset-z2wkt/dataset/4) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [pinned public mirror](https://github.com/redhammer000/Ball_Tracking/tree/1bfb59251b9a35e71ed3b2b5c101210644531d81) contains images and YOLO labels. Each local pair is verified against its source Git blob IDs. The frozen plan records exact file paths. Source images use stretched 640 × 640 coordinates. The detector maps the ball class (0) to centers on a 1280 × 720 screen for comparison.

The split groups filenames before training. Numbered practice sources 1, 4, 5, 9, 10, 11, sidearm3 and the ball_img family supplied 1,636 training frames. Practice 12 and 18 supplied 44 development frames. Practice 19, 20, 23, 28 and the separate img family supplied 286 evaluation frames. An original frame can have several augmented exports. The loader takes one lexical path per source and frame ID and rejects identical image bytes across splits. Match identity, overlap in upstream pretraining and the dataset's original label authoring process remain unknown. The previous MAGNUS collection and the 15 cricket CSVs do not enter training, development or evaluation.

## Protocol

The single-frame CNN trains from scratch on color images, with spatial cross-entropy, a separate no-ball class, and random scale, crop, brightness, color, blur and reflection. A first pass compared steps 800, 1,600 and 2,400. Development difficulties on tiny balls led to a further 2,400 steps with a smaller apparent ball scale and a lower learning rate. The rule selects the most development hits and uses the earliest checkpoint to break ties.

The visual router estimates cricket likelihood from the frame alone. It uses the 1,636 cricket training images and 495 SoccerNet training game 4 images, 60 training basketball frames and 84 training tennis frames. An ensemble of extremely randomized trees and logistic regression uses the same 0.5 threshold on every frame. That score is uncalibrated. All test frames here are cricket, so these results cannot measure false cricket routing on other sports.

Frozen standalone and automatic baselines use the same images. The new automatic path calls AdaptiveStream.locate. The separate specialist is a sport-informed diagnostic. Unlike the gate, the specialist receives a cricket-only input set by design. Each example starts cold because frame IDs are discontinuous and some source images were horizontally flipped. This benchmark is independent still detection, without motion history. A hit requires a point within 32 pixels of a labeled center. All wrong estimates and missing outputs on labeled frames are misses. Frames without class 0 are counted separately with unverified output counts. Detection-call latency excludes decoding, players, trajectory processing and display.

## Evidence

`plan.json` defines the file groups. `selection.json` records development counts. `freeze.json` locks the chosen detector, router, input manifest, training code and evaluation code. `predictions.json` and `commit.json` precede the scoring pass. `scores.json` contains every source and aggregate result. Run `.runtime/bin/python -m pytest -q cricketnext_test.py` to check frozen inputs and coverage without retraining. Training and evaluation scripts should run only in a fresh copy.
