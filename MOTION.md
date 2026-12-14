# Motion study

Open the [local demo](http://127.0.0.1:7841/?motion=3#auto). Upload or play a clip. Try the 125 ms and 500 ms horizons. A pale fan around the orange path shows how the prediction changes if the measured displacement is one pixel off along either axis. These four paths are sensitivity tests, not probabilities. Each later detection checks earlier predictions. This live check can drift with the tracker.

## Training

* [IFM PAN 2 published video](https://huggingface.co/IFM/PAN2/blob/main/assets/video.mp4) supplied moving visual features, an estimate of shared camera motion, and negative detection frames. We used 17 excerpts, removed median translation from feature motion and fit camera persistence separately. Feature points can include backgrounds. We did not run the full PAN 2 generator on the matches.
* Eleven cached FastPAN2 generations in results/horizon supplied ball-like tracks from template matching. Check the templates for drift. They are noisy training targets and never evaluation labels.
* The numerical simulator samples 125,000 pairs in 3D, with gravity, drag, surface impacts, occasional impulses and a 0.05 m/s horizontal velocity difference. It projects the paths into 2D, keeping 165,386 trajectories in view. These assumptions do not reconstruct the true camera geometry, spin or real depth. A sensitivity test cannot prove the system understands causality.
* Both detector versions feed the same robust regression. It weights recorded sports windows at 40%, FastPAN2 at 20%, PAN 2 demo motion at 15% and projected simulations at 25%. These were engineering choices. No generative model weights changed. The extra detector training uses different real samples, so the comparison measures the entire detector upgrade.
* The live student uses the last two displacements after subtracting the camera shift. It rescales timestamps to nominal 24 Hz. The first linked pair reuses its single displacement as an initial estimate. The offline score waits for three consecutive detections. Live timing, JPEG compression and frame skipping affect the results. Player trajectories use the same motion coefficients and have no independent player evaluation in this trial.

## Data and scoring

The [soccer frames](https://huggingface.co/datasets/infactory-ai/ball-tracking) use labeled and absent frames grouped by video ID. The first four of ten sorted metadata sources train the initial detector. The additional sources alternate train and test in ID order. The download completed 42 additional sources before rate limiting. Only complete sources entered this run. [Basketball](https://huggingface.co/datasets/scoutaitpf/TrackNetBasketball) and [tennis](https://huggingface.co/datasets/alekcode/tracknet) use separate train and test shards. Overlapping triples were deduplicated into 12 ordered frames per excerpt. Source file splits do not guarantee independent matches or unknown foundation-model training data. The original 23 held-out sequences informed detector development. The extra soccer split is the independent check. Local research only. Check dataset rights before distribution.

Distance uses centers in a 1280 × 720 screen with a 32 px hit radius. Wrong locations include false alarms on absent frames. Forecast success requires both a correct start and endpoint. After two warm-up frames, all labeled start and end pairs enter the denominator even if tracking fails. Conditional distance only covers forecasts with a correct start. The knownHistory field is a separate diagnostic using labeled history. The production predictor never reads those labels. Horizons are reported in source frames because the tensors do not provide reliable frame rates. Longer horizons are soccer-only.

## Replay from cached data

Use the project directory. The generated files, datasets and Python environments are local and git-ignored. The .runtime environment includes scikit-learn for the original tree detector, OpenCV and ONNX Runtime for inference. The .export environment contains PyTorch and ONNX for Apple GPU training. No Reactor calls are required for replay.

```sh
.runtime/bin/python sprint_teacher.py
.runtime/bin/python sprint_ball.py
.runtime/bin/python sprint_fit.py
.runtime/bin/python sprint_native.py
.export/bin/python sprint_train.py base 1800
.export/bin/python sprint_train.py extra 1450
.runtime/bin/python sprint_compare.py
.runtime/bin/python -m pytest -q
.runtime/bin/python server.py
```

These commands regenerate the local models and reports. Preserve a copy of results/sprint before retraining if you need the original run. To check an existing run, run only the test command. The native benchmark measures a single projection call with preallocated buffers. It excludes feature preparation, detection and video transport.

## Automatic selection follow-up

The screen shows automatic routing and a two-frame-only comparison separately. After reviewing the detector results we added a view classifier, then a check for symmetric court lines because the classifier selected the soccer detector on tennis clips. This is a retrospective diagnostic on the same footage. The new soccer comparison between the two original detectors is independent of that choice. The live router does not receive a sport label. It cannot certify ball identity.

After the replay commands, use `.runtime/bin/python sprint_route.py` to generate the view model and combined report before starting the server. Per-frame positions and per-source scores are stored under `results/sprint/`. Camera motion is approximated by median feature translation, so large zooms and moving foregrounds can cause errors.

## December 13 specialist test

Run `.runtime/bin/python rematch_score.py` for both scored sets from the saved predictions. Use `.runtime/bin/python rematch_regression.py` to replay the earlier 44 clips. The dashboard separates three comparisons. The first retrain and specialist replay use the same 14 development clips. The fresh comparison uses 11 additional source files. A file-level split cannot prove event independence in anonymous footage or exclude overlap in third-party training.

The paired-frame network trained for 2,200 additional steps, batch 8, using 2,179 examples. These include 198 FastPAN2 pairs, 51 PAN 2 demo negatives and 780 synthetic placements. The motion fit used 331,439 in-view simulations, FastPAN2 tracks, IFM video motion and real training clips with simulated measurement error. The specialists add [YOLOv8n for basketball](https://huggingface.co/MTerryJack/Element-Detect-Basketball) and moving bright spots on tennis courts. These combined changes do not isolate the causal effect of either world model.

For reproduction use a copy of the workspace. Training writes new weights. Run `.export/bin/python rematch_train.py` and `.runtime/bin/python -c 'from rematch import fit; fit()'`. The first candidate source is archived in results/rematch/original.py. The new inference code refuses to overwrite the saved predictions. Use a new output filename with rematch.run for a new experiment. Files m<ID>.url identify the inputs. The clip starts at two seconds or the midpoint for shorter clips, following five warm-up frames. Predictions were saved before annotation. Clip 189 showed tracking graphics and clip 259 was NBA 2K footage. Both are excluded from sports scores. Frame labels use a 384 × 216 reference. Null indicates unknown, including occlusions. Ignore the inherited absentFalse field in individual clips for these sets. The aggregate wrong count uses only labeled frames. Ten consecutive frames from one play are highly correlated. 3 frames span 50–120 ms across these clips. Processing time can exceed this lead time. Live upload uses elapsed time and linked tracks, so offline frame scores do not measure live deadline success.
